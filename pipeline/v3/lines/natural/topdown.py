"""The drone photo flipped top-down on the ground plane, with masks and a paint detector.

Command: python -m pipeline.v3.lines.natural topdown --photo original.jpg --camera loop.json --lot lot.png
         [--map slab_map.png] --out DIR [--res 0.1]
Writes DIR/td.png (photo on the ground), td_boost.png (colour-boosted), td_lot.png, td_blocked.png
(cars, shadows, fixtures, wires from the slab map), td_ppf.npy (photo px per ft per cell), td.json (frame),
det.png (paint detector: 0 none, 1 white, 2 yellow, 3 blue) and det_photo.png (detected paint back on the photo).
"""
import argparse
import gc
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .ground import Frame, Ground, boost

BLOCKED = (2, 3, 4, 10, 11)       # slab map classes that hide the ground: vehicle, shadow, temporary, fixture, wire


def build(photo, ground, lot, cls_map=None, res=.1):
    frame = Frame.around(ground, lot > 0, res, oriented=True)
    td = frame.from_photo_img(photo, ground, cv.INTER_CUBIC)
    tl = frame.from_photo_img((lot > 0).astype(np.uint8) * 255, ground, cv.INTER_NEAREST) > 0
    tb = np.zeros_like(tl)
    if cls_map is not None:
        tb = frame.from_photo_img(np.isin(cls_map, BLOCKED).astype(np.uint8) * 255, ground, cv.INTER_NEAREST) > 0
    inside = frame.from_photo_img(np.full(photo.shape[:2], 255, np.uint8), ground, cv.INTER_NEAREST) > 0
    yy, xx = np.mgrid[0:frame.h:20, 0:frame.w:20]
    lo, hi = ground.ppf(ground.to_photo(frame.to_ground(np.c_[xx.ravel(), yy.ravel()])))
    ppf = cv.resize(np.sqrt(lo * hi).reshape(yy.shape).astype(np.float32), (frame.w, frame.h))
    return frame, td, tl, tb, inside, ppf


def _ridge(c, s):
    g = cv.GaussianBlur(c, (0, 0), s)
    xx = cv.Sobel(g, cv.CV_32F, 2, 0, ksize=3); yy = cv.Sobel(g, cv.CV_32F, 0, 2, ksize=3); xy = cv.Sobel(g, cv.CV_32F, 1, 1, ksize=3)
    return np.maximum(-((xx + yy) / 2 - np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)), 0) * s * s


def detect(td, tl, tb, ppf, tile=1500, overlap=60):
    """Paint on the top-down view: ridge filter on brightness / yellow / blue residuals, threshold calibrated per
    tile (robust z-score), stricter where the photo has few pixels per foot. Returns class per cell (uint8)."""
    hh, ww = tl.shape; col = np.zeros((hh, ww), np.uint8)
    for ty in range(0, hh, tile):
        for tx in range(0, ww, tile):
            a0, b0 = max(0, ty - overlap), max(0, tx - overlap); a1, b1 = min(hh, ty + tile + overlap), min(ww, tx + tile + overlap)
            lot = tl[a0:a1, b0:b1]
            if lot.sum() < 500: continue
            f = td[a0:a1, b0:b1].astype(np.float32); B, G, R = f[..., 0], f[..., 1], f[..., 2]
            L = .299 * R + .587 * G + .114 * B; yel = (R + G) / 2 - B; blu = B - (R + G) / 2
            valid = (lot & ~tb[a0:a1, b0:b1]).astype(np.float32); vb = cv.blur(valid, (31, 31)) + 1e-3
            bg = lambda c: cv.blur(c * valid, (31, 31)) / vb
            Lr = L - bg(L); Yr = yel - bg(yel); Br = blu - bg(blu)
            p = np.maximum(Lr, 0) + 1.5 * np.maximum(Yr, 0) + 2. * np.maximum(Br, 0)
            rd = np.maximum(_ridge(p, 1.6), _ridge(p, 3.) * .8)
            v = valid > 0
            if v.sum() < 500: continue
            med = np.median(rd[v]); mad = np.median(np.abs(rd[v] - med)) + 1e-3
            z = (rd - med) / (1.4826 * mad)
            thr = np.clip(6 - (4.5 - ppf[a0:a1, b0:b1].astype(np.float32)).clip(0), 3, 6)
            m = (z > thr) & v & (Lr > -2)
            c = np.zeros(m.shape, np.uint8); c[m] = 1
            c[m & (cv.GaussianBlur(Yr, (0, 0), 1.5) > 5)] = 2
            c[m & (cv.GaussianBlur(Br, (0, 0), 1.5) > 4)] = 3
            ia, ib = ty - a0, tx - b0
            col[ty:min(hh, ty + tile), tx:min(ww, tx + tile)] = c[ia:ia + tile, ib:ib + tile]
            del f, B, G, R, L, yel, blu, Lr, Yr, Br, p, rd, z; gc.collect()
    mask = cv.morphologyEx((col > 0).astype(np.uint8), cv.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv.connectedComponentsWithStats(mask, 8)
    x, y, wd, ht, a = st.T
    keep = (a >= 12) & ((np.maximum(wd, ht) / np.maximum(1, np.minimum(wd, ht)) > 2.5) | (a / (wd * ht) < .35)); keep[0] = False
    col[~keep[lab]] = 0
    return col


def load(folder):
    """(frame, td, td_boost, lot, blocked, ppf, det) from a topdown folder."""
    d = Path(folder); frame = Frame.from_meta(json.loads((d / 'td.json').read_text()))
    rd = lambda n: cv.imread(str(d / n), cv.IMREAD_UNCHANGED)
    det = rd('det.png') if (d / 'det.png').exists() else None
    return frame, rd('td.png'), rd('td_boost.png'), rd('td_lot.png') > 0, rd('td_blocked.png') > 0, np.load(d / 'td_ppf.npy'), det


def main(argv=None):
    p = argparse.ArgumentParser(prog='natural topdown', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--photo', type=Path, required=True); p.add_argument('--camera', type=Path, required=True)
    p.add_argument('--lot', type=Path, required=True); p.add_argument('--map', type=Path)
    p.add_argument('--res', type=float, default=.1); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    from .render import read_map, read_mask
    photo = cv.imread(str(a.photo)); g = Ground.load(a.camera); lot = read_mask(a.lot, photo.shape)
    cm = read_map(a.map) if a.map else None
    frame, td, tl, tb, inside, ppf = build(photo, g, lot, cm, a.res)
    a.out.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(a.out / 'td.png'), td); cv.imwrite(str(a.out / 'td_boost.png'), boost(td))
    cv.imwrite(str(a.out / 'td_lot.png'), tl.astype(np.uint8) * 255); cv.imwrite(str(a.out / 'td_blocked.png'), tb.astype(np.uint8) * 255)
    cv.imwrite(str(a.out / 'td_inside.png'), inside.astype(np.uint8) * 255)
    np.save(a.out / 'td_ppf.npy', ppf.astype(np.float16))
    (a.out / 'td.json').write_text(json.dumps(dict(frame.meta(), photo=str(a.photo), camera=str(a.camera)), indent=1))
    # detector on the whole frame (lot plus a margin: visible paint outside the outline still counts)
    near = cv.dilate(tl.astype(np.uint8), np.ones((int(6 / a.res) | 1,) * 2, np.uint8)) > 0
    det = detect(td, near & inside, tb, ppf)
    cv.imwrite(str(a.out / 'det.png'), det)
    vis = (td * .55).astype(np.uint8); vis[~tl] = (vis[~tl] * .4).astype(np.uint8)
    for k, c in {1: (255, 255, 255), 2: (0, 220, 255), 3: (255, 120, 0)}.items(): vis[det == k] = c
    cv.imwrite(str(a.out / 'det_view.jpg'), cv.resize(vis, None, fx=.35, fy=.35, interpolation=cv.INTER_AREA), [cv.IMWRITE_JPEG_QUALITY, 88])
    dp = frame.to_photo_img(det, g, photo.shape, cv.INTER_NEAREST)
    cv.imwrite(str(a.out / 'det_photo.png'), dp)
    sel = det > 0
    print(json.dumps(dict(frame=frame.meta(), paint_cells=int(sel.sum()),
                          share={n: round(float((det == k).sum() / max(1, sel.sum())), 3) for k, n in ((1, 'white'), (2, 'yellow'), (3, 'blue'))})))


if __name__ == '__main__':
    main()
