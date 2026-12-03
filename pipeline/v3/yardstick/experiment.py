"""Bounded per-site replay. Only the scorer and sheet renderer receive truth."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ..remover.rowfit import fit_row, warp_stalls
from . import fakehole as f
from .metrics import fake_score

# Native intercept seeds and x ranges from visible row traces; these identify
# the intended stripe family, not the position of hidden line pixels.
SITES = {
    'site1': ('input/fraser/original.jpg', 2700, 2530, 80, 48, 235, -1, 40,
              (2555, 2774), (2428, 2462, 2498, 2537, 2579, 2624, 2670), -.22, (2420, 2677)),
    'site1_2x': ('input/fraser/original.jpg', 2700, 2530, 113, 68, 235, -1, 40,
                 (2555, 2774), (2428, 2462, 2498, 2537, 2579, 2624, 2670), -.22, (2420, 2677)),
    'far_v1': ('review/RE-002/V1.png', 2120, 2260, 39, 22, 140, None, None,
               (2050, 2186), (2194, 2215, 2238, 2260, 2282, 2308), -.145, (2168, 2324)),
    'near_v1': ('review/RE-002/V1.png', 4960, 2588, 42, 23, -160, None, None,
                (4900, 5035), (2521, 2590, 2658), -.28, (2502, 2682)),
}


def prepare(site):
    src, cx, cy, hw, hh, ddx, dx, dy, xr, intercepts, slope, yr = SITES[site]
    whole = cv2.imread(src)
    if whole is None:
        raise FileNotFoundError(src)
    pad = 170
    x0, y0 = cx-hw-pad, cy-hh-pad
    img = whole[y0:cy+hh+pad, x0:cx+hw+pad].copy()
    hole = np.zeros(img.shape[:2], np.uint8)
    center = (cx-x0, cy-y0)
    cv2.ellipse(hole, center, (hw, hh), -8, 0, 360, 1, -1)
    cv2.ellipse(hole, (center[0]-hw//3, center[1]+hh//2), (hw*2//3, hh*2//3), -8, 0, 360, 1, -1)
    hole = hole.astype(bool)
    erased = img.copy()
    erased[hole] = 0
    return img, erased, hole, (x0, y0, center, ddx, dx, dy, xr, intercepts, slope, yr)


def run(site, out):
    start = time.perf_counter()
    img, erased, hole, meta = prepare(site)
    x0, y0, (cx, cy), ddx, dx, dy, xr, intercepts, slope, yr = meta
    row = fit_row(erased, hole, cx, [b-y0 for b in intercepts], slope, (xr[0]-x0, xr[1]-x0))
    tracks = row.tracks()
    guess = f.row_period(f.lab_l(erased), (0, 0, img.shape[1], img.shape[0]), hole)
    texture = np.roll(erased, -ddx, axis=1)
    assert not np.any(np.roll(hole, -ddx, axis=1) & hole)
    fills = {'telea': cv2.inpaint(erased, hole.astype(np.uint8)*255, 6, cv2.INPAINT_TELEA),
             'asphalt_only': f.paste_with_tone(erased, texture, hole)}
    for label, period in [('guessed', guess[:2])] + ([('audit_measured', (dx, dy))] if dx is not None else []):
        donor, unfilled = f.stall_copy(erased, hole, period)
        if unfilled:
            donor[hole & ~donor.any(axis=2)] = texture[hole & ~donor.any(axis=2)]
        fills[label] = f.paste_with_tone(erased, donor, hole)
    donor, mapped = warp_stalls(erased, hole, hole, row, y_range=(yr[0]-y0, yr[1]-y0))
    guide = np.zeros(hole.shape, np.uint8)
    for _, points, _ in tracks:
        cv2.polylines(guide, [np.rint(points).astype(np.int32)], False, 1, 7)
    # Keep a neighboring stripe and its local asphalt together in its
    # corridor. Outside it, omit unrelated donor structure (cracks/wires).
    lo, hi = {'site1': (2840, 2900), 'site1_2x': (2840, 2900),
              'far_v1': (2232, 2295), 'near_v1': (4780, 4835)}[site]
    phase = np.arange(hole.shape[1]) % (2*(hi-lo))
    donor_x = lo-x0 + np.minimum(phase, 2*(hi-lo)-phase)
    plain = erased[:, donor_x].astype(np.float32)
    assert not np.any(hole[:, donor_x] & hole)
    plain_detail = np.clip(plain - cv2.GaussianBlur(plain, (0, 0), 6), -5, 4)
    base = f.tone_from_surroundings(erased, hole | f.dil(f.paint(f.lab_l(erased)) & ~hole, 3))
    stripe = f.paste_with_tone(erased, donor, hole).astype(np.float32)
    blend = (cv2.GaussianBlur(guide.astype(np.float32), (0, 0), 1.0)*mapped)[..., None]
    fills['row_fit'] = np.clip(np.rint((base+plain_detail)*(1-blend) + stripe*blend), 0, 255).astype(np.uint8)
    safe_view = erased.copy()
    safe_view[hole] = (180, 0, 180)
    result = {'source': SITES[site][0], 'center_xy': [x0+cx, y0+cy], 'hole_px': int(hole.sum()),
              'guess_dx_dy_score': guess, 'fitted_at_center': [[float(b+y0), float(m)] for b, m in row.lines],
              'spacing_px': np.diff(row.lines[:, 0]).tolist(), 'fit_evidence': row.evidence,
              'warp_px': int(mapped.sum()), 'scores': {}}
    for key, fill in fills.items():
        # Some OpenCV conversions round outside the mask. Contain even +/-1.
        fill[~hole] = erased[~hole]
        result['scores'][key] = fake_score(img, fill, hole, tracks)
    tiles = []
    for label, tile in [('truth', img), ('hole', safe_view), *fills.items()]:
        tile = tile[cy-105:cy+122, cx-130:cx+130].copy()
        cv2.rectangle(tile, (0, 0), (259, 22), (25,25,25), -1)
        cv2.putText(tile, f'{site} / {label}', (5, 16), 0, .45, (255,255,255), 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) < 7:
        tiles.append(np.zeros_like(tiles[0]))
    result['seconds'] = round(time.perf_counter()-start, 3)
    cv2.imwrite(str(out / f'{site}.png'), np.hstack(tiles))
    (out / f'{site}.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('site', choices=SITES)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    cv2.setNumThreads(2)
    run(args.site, args.out)
