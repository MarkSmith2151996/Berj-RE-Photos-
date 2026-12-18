"""Ground the paint may go on (RE-090 switch `pavement_ground`).

Today's renderer paints only inside the lot outline (`render.pavement_mask`). With the switch on, the ground is:

1. the base: the lot outline united with the slab class map's ground classes (open pavement and everything that lies
   on it: vehicles, shadows, temporary objects, old paint, cracks, patches, stains, ground fixtures, wire hints).
   Kept standing fixtures and pixels outside the map are not base ground;
2. plus open pavement beyond the base, under the placed marks only: a pixel the overlay paints that lies outside the
   base is ground when the raw photo's ground there (the mean Lab colour of the pixels around it that the new paint
   does not cover, over the audit's `window_px` window, so old paint under the line does not count) lies within
   `mad_scale` robust spreads of the open pavement right beside the piece, and it is connected to the base through
   such pixels (or through pixels a standing object covers). This is the RE-080 audit's pavement-appearance test
   (`grade.evidence.pavement`) with the reference taken locally (classified open pavement within `reference_ft` of
   the piece) and each channel's spread measured from that reference (at least one Lab level). Buildings, walls,
   roofs, grass, curbs and sidewalks differ from the pavement beside them, and a building's roof is only reached
   through its wall or the sidewalk at its foot, so they stay off the ground. The drone paint detector is not asked:
   the overlay already decided the mark is real.

Standing objects and wires keep going on top exactly as before. `refused` lists every mark piece of at least
`piece_ft` that is not painted, with its reason: off-map, standing object, wire, grass, curb or sidewalk, building or
roof, open pavement not connected to the ground, or not tested (no open pavement nearby to compare with). Off-map
is outside the photo or outside the paint sheet (the renderer draws nothing there). No site name, coordinate or
count is in the code.
"""
from dataclasses import asdict, dataclass

import cv2 as cv
import numpy as np

from ...slab.common import CODE

NOT_GROUND = ('outside', 'fixture')
REASONS = ('off-map', 'standing object', 'wire', 'grass', 'curb or sidewalk', 'building or roof', 'not connected',
           'not tested')


@dataclass(frozen=True)
class Settings:
    window_px: int = 15          # the audit's pavement window (grade.geometry.Settings.pavement_window_px)
    mad_scale: float = 3.5       # the audit's pavement tolerance in robust spreads (pavement_mad_scale)
    min_spread: float = 1.       # a channel's spread is at least one 8-bit Lab level
    reference_ft: float = 10.    # reference pavement within this ground distance of a piece
    min_reference: int = 50      # reference pixels needed to test a piece
    footprint_px: int = 2        # the paint footprint grown by this many px (soft edges)
    cut: float = .5              # a standing object or wire hides a piece where its alpha is at least this
    green: float = 6.            # grass: a* this many levels below the reference and below neutral
    piece_ft: float = 1.         # refused pieces at least this long go in the ledger
    sample_ft: float = .25


def base_ground(lot, cls=None):
    """Lot outline united with the class map's ground classes."""
    base = lot > 0
    if cls is not None:
        base = base | ~np.isin(cls, [CODE[c] for c in NOT_GROUND])
    return base


def ground_look(photo, paint, window):
    """Lab colour of the ground around each pixel without the paint: the mean over a `window` box of the pixels
    `paint` (bool) does not cover; where fewer than `window` such pixels are in the box, the box's median."""
    lab = cv.cvtColor(photo, cv.COLOR_BGR2Lab).astype(np.float32)
    w = (~paint).astype(np.float32)
    num = cv.boxFilter(lab * w[..., None], -1, (window, window), normalize=False, borderType=cv.BORDER_REFLECT)
    den = cv.boxFilter(w, -1, (window, window), normalize=False, borderType=cv.BORDER_REFLECT)
    look = num / np.maximum(den, 1.)[..., None]
    few = den < window
    if few.any():
        look[few] = cv.medianBlur(cv.cvtColor(photo, cv.COLOR_BGR2Lab), window | 1).astype(np.float32)[few]
    return look


def extend(footprint, base, photo, cls, ppf, objects=None, wires=None, settings=None):
    """Ground beyond the base under the paint `footprint` (bool, photo px). Returns (ground mask, info), info holding
    the candidate pixels, which passed the appearance test, and per-pixel failure kind for the ledger."""
    s = settings or Settings()
    fp = cv.dilate(footprint.astype(np.uint8), np.ones((2 * s.footprint_px + 1,) * 2, np.uint8)) > 0
    cand = fp & ~base
    info = dict(candidates=int(cand.sum()), components=0, tested=0, passed=0, kept=0, untested=0)
    kind = np.zeros(base.shape, np.uint8)  # 0 not drawn, 1 grass, 2 lighter (curb/sidewalk), 3 other, 4 pass, 5 untested
    if not cand.any():
        return base.copy(), info, kind
    open_pav = cls == CODE['pavement']
    if objects is not None: open_pav &= objects < .1
    if wires is not None: open_pav &= wires < .1
    hidden = objects >= s.cut if objects is not None else np.zeros(base.shape, bool)
    n, lab_cc, stats, _ = cv.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    info['components'] = n - 1
    passed = np.zeros(base.shape, bool)
    H, W = base.shape
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        comp = lab_cc[y:y + h, x:x + w] == k
        r = int(np.ceil(s.reference_ft * float(np.median(ppf[y:y + h, x:x + w][comp]))))
        x0, y0, x1, y1 = max(0, x - r), max(0, y - r), min(W, x + w + r), min(H, y + h + r)
        sub = (lab_cc[y0:y1, x0:x1] == k).astype(np.uint8)
        near = cv.dilate(sub, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        ref = near & open_pav[y0:y1, x0:x1] & ~fp[y0:y1, x0:x1]
        if ref.sum() < s.min_reference:
            kind[y0:y1, x0:x1][sub > 0] = 5
            info['untested'] += int(area); continue
        lab = ground_look(photo[y0:y1, x0:x1], fp[y0:y1, x0:x1], s.window_px)
        rv = lab[ref]; centre = np.median(rv, 0)
        spread = np.maximum(1.4826 * np.median(np.abs(rv - centre), 0), s.min_spread)
        tol = s.mad_scale * spread
        c = sub > 0; v = lab[c]
        ok = np.all(np.abs(v - centre) <= tol, -1)
        green = (v[:, 1] < centre[1] - max(tol[1], s.green)) & (v[:, 1] < 128 - s.green)
        lighter = ~green & (v[:, 0] > centre[0] + tol[0])
        kk = np.where(ok, 4, np.where(green, 1, np.where(lighter, 2, 3))).astype(np.uint8)
        kind[y0:y1, x0:x1][c] = kk
        passed[y0:y1, x0:x1][c] = ok
        info['tested'] += int(area); info['passed'] += int(ok.sum())
    bridge = passed | (cand & hidden)               # under a standing object: hidden either way, so it links
    touch = bridge & cv.dilate(base.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    m, lab2 = cv.connectedComponents(bridge.astype(np.uint8), connectivity=8)
    good = np.zeros(m, bool); good[np.unique(lab2[touch])] = True; good[0] = False
    kept = good[lab2]
    info['kept'] = int(kept.sum())
    return base | kept, info, kind


def refused(marks, ground, mask, shape, objects=None, wires=None, kind=None, settings=None):
    """Every mark piece of at least `piece_ft` that is not painted, with its reason. Marks are renderer marks in
    ground feet; `mask` is the ground the paint may go on (photo px). Returns a list of dicts."""
    from .visibility import width_ft
    s = settings or Settings()
    H, W = shape[:2]
    names = {0: 'off-map', 1: 'grass', 2: 'curb or sidewalk', 3: 'building or roof', 4: 'not connected', 5: 'not tested'}
    out = []
    for e in marks:
        if e['kind'] == 'symbol':
            continue                                    # a glyph, not a run; its pixels follow the ground mask
        pts = np.asarray(e['pts'], float)
        if e['kind'] in ('outline', 'fill') and len(pts) > 2:
            pts = np.vstack([pts, pts[:1]])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        if not len(seg) or seg.sum() <= 0:
            continue
        t = np.r_[0, np.cumsum(seg)]
        d = np.arange(0, t[-1] + 1e-9, s.sample_ft)
        g = np.c_[np.interp(d, t, pts[:, 0]), np.interp(d, t, pts[:, 1])]
        p = ground.to_photo(g)
        xi, yi = np.round(p[:, 0]).astype(int), np.round(p[:, 1]).astype(int)
        inside = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        why = np.array(['off-map'] * len(d), dtype=object)
        xs, ys = xi[inside], yi[inside]
        r = np.full(inside.sum(), '', dtype=object)
        if kind is not None:
            kk = kind[ys, xs]
            r[~mask[ys, xs]] = [names[int(k)] for k in kk[~mask[ys, xs]]]
        else:
            r[~mask[ys, xs]] = 'building or roof'
        if wires is not None:
            r[(r == '') & (wires[ys, xs] >= s.cut)] = 'wire'
        if objects is not None:
            r[objects[ys, xs] >= s.cut] = 'standing object'      # hidden whatever is under it
        why[inside] = r
        k = 0
        while k < len(why):
            if why[k] == '':
                k += 1; continue
            j = k
            while j + 1 < len(why) and why[j + 1] == why[k]:
                j += 1
            length = (j - k + 1) * s.sample_ft
            if length >= s.piece_ft:
                out.append(dict(id=e['id'], kind=e['kind'], type=e.get('type'), color=e.get('color'), reason=why[k],
                                length_ft=round(float(length), 2), from_ft=round(float(d[k]), 2), to_ft=round(float(d[j]), 2),
                                photo_px=np.round(p[k:j + 1:max(1, (j - k) // 8)], 1).tolist() + [np.round(p[j], 1).tolist()]))
            k = j + 1
    return out


def summary(rows, info=None, settings=None):
    from collections import Counter
    c = Counter(r['reason'] for r in rows)
    ft = Counter()
    for r in rows: ft[r['reason']] += r['length_ft']
    return dict(pieces=len(rows), by_reason={k: dict(pieces=c[k], length_ft=round(ft[k], 1)) for k in REASONS if c[k]},
                extension=info or {}, settings=asdict(settings or Settings()))
