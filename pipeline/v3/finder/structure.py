"""Thin structures and compact objects: lost, cut or invented.

Edges: straight segments (OpenCV LSD) of one image are sampled every pixel. At each sample the
log-luminance step across the segment is compared with the best step the other image shows
within a few pixels along the normal, after scaling by the median step ratio of the region (so
a darker or flatter relighting alone does not count). Unmatched runs are gaps: in the original's
segments a gap is a lost or cut structure (pole, post, rail, wire, sign post, lamp arm, curb,
the end of any of them); in the final's segments it is an invented edge (brick courses, a
curb, an island edge, a doorway, a patch seam).

Compact objects: difference-of-Gaussian blobs (lamp heads, drains, manholes, roof vents,
bollards, posts seen end-on) that stand out from their surroundings and have sharp edges; soft
blobs (stains, glows, shadows) are not objects.

Flat ground paint (white, yellow or blue strokes on grey pavement) is outside this check: the
pipeline wipes and redraws it on purpose, so a vanished or new paint stroke is listed as a paint
change, not as damage.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np

from .common import erode, blur, dilate, hsv, upx
from .scene import Pair


# ------------------------------------------------------------------ segments
def segments(pair: Pair, which: str) -> np.ndarray:
    """LSD segments (x0, y0, x1, y1) of one image, at least ``edge_min_len`` units long."""
    key = f'segments:{which}'
    if key in pair.cache:
        return pair.cache[key]
    L = pair.LO if which == 'O' else pair.LF
    ok = pair.valid
    lo, hi = np.percentile(L[ok], [0.5, 99.5])
    g = np.clip((L - lo) / max(hi - lo, 1e-3) * 255, 0, 255).astype(np.uint8)
    lsd = cv.createLineSegmentDetector(cv.LSD_REFINE_STD)
    lines = lsd.detect(g)[0]
    if lines is None:
        segs = np.zeros((0, 4), np.float32)
    else:
        segs = lines.reshape(-1, 4).astype(np.float32)
        length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
        segs = segs[length >= pair.s['edge_min_len'] * pair.u]
    pair.cache[key] = segs
    return segs


def samples(segs: np.ndarray) -> dict:
    """One sample per pixel along every segment, with the unit normal."""
    if not len(segs):
        z = np.zeros(0, np.float32)
        return dict(x=z, y=z, nx=z, ny=z, seg=np.zeros(0, int), t=z)
    d = segs[:, 2:] - segs[:, :2]
    length = np.hypot(d[:, 0], d[:, 1])
    n = np.maximum(1, np.floor(length).astype(int))
    seg = np.repeat(np.arange(len(segs)), n)
    start = np.repeat(np.cumsum(n) - n, n)
    k = np.arange(seg.size) - start
    t = (k + 0.5) / n[seg]
    x = segs[seg, 0] + t * d[seg, 0]
    y = segs[seg, 1] + t * d[seg, 1]
    ux, uy = d[:, 0] / length, d[:, 1] / length
    return dict(x=x.astype(np.float32), y=y.astype(np.float32), nx=-uy[seg].astype(np.float32),
                ny=ux[seg].astype(np.float32), seg=seg, t=t.astype(np.float32), length=length)


def best_step(pair: Pair, which: str, sm: dict, search: float, side: float) -> np.ndarray:
    """Strongest absolute step the image shows near each sample, along the normal."""
    r = int(np.ceil(search))
    best = np.zeros(sm['x'].size, np.float32)
    for off in range(-r, r + 1):
        st = np.abs(pair.step(which, sm['x'] + off * sm['nx'], sm['y'] + off * sm['ny'], sm['nx'], sm['ny'], side))
        np.maximum(best, st, out=best)
    return best


def along(v: np.ndarray, seg: np.ndarray, half: int) -> np.ndarray:
    """Running mean of ``v`` along each segment (samples are stored segment by segment)."""
    n = v.size
    if not n:
        return v
    idx = np.arange(n)
    change = np.r_[True, seg[1:] != seg[:-1]]
    start = np.maximum.accumulate(np.where(change, idx, 0))
    end_rev = np.where(np.r_[seg[1:] != seg[:-1], True], idx, n)
    end = np.minimum.accumulate(end_rev[::-1])[::-1]
    lo = np.maximum(start, idx - half)
    hi = np.minimum(end, idx + half)
    c = np.r_[0.0, np.cumsum(v, dtype=np.float64)]
    return ((c[hi + 1] - c[lo]) / (hi - lo + 1)).astype(np.float32)


def consistent_support(pair: Pair, which: str, sm: dict, search: float, side: float, sign: np.ndarray, half: int,
                       either_way: bool = False) -> np.ndarray:
    """Support that holds along the line: the signed step averaged over a stretch of the
    segment, at the best offset. Texture gives steps both ways and averages out; a real edge
    does not. ``either_way`` counts an edge whose direction flipped (relighting can turn a
    ground edge around; a pole stays darker or lighter than what is behind it)."""
    r = int(np.ceil(search))
    best = np.zeros(sm['x'].size, np.float32)
    for off in range(-r, r + 1):
        st = pair.step(which, sm['x'] + off * sm['nx'], sm['y'] + off * sm['ny'], sm['nx'], sm['ny'], side) * sign
        m = along(st, sm['seg'], half)
        np.maximum(best, np.abs(m) if either_way else m, out=best)
    return best


def regional_ratio(x, y, num, den, shape, cells: int = 6) -> np.ndarray:
    """Median num/den in a coarse grid (falls back to the global median): the relighting's
    effect on edge contrast in that part of the frame."""
    h, w = shape
    ok = den > 1e-6
    glob = float(np.median(num[ok] / den[ok])) if ok.sum() > 20 else 1.0
    cx = np.clip((x / w * cells).astype(int), 0, cells - 1)
    cy = np.clip((y / h * cells).astype(int), 0, cells - 1)
    grid = np.full((cells, cells), glob, np.float32)
    ratio = np.where(ok, num / np.maximum(den, 1e-6), np.nan)
    for i in range(cells):
        for j in range(cells):
            sel = (cy == i) & (cx == j) & ok
            if sel.sum() >= 200:
                grid[i, j] = float(np.nanmedian(ratio[sel]))
    grid = np.clip(grid, glob / 2, glob * 2)
    return grid[cy, cx]


def paint_like(pair: Pair, which: str, sm: dict, step: np.ndarray) -> np.ndarray:
    """Per sample: the edge of a flat paint stroke (bright paint colour beside grey pavement,
    the stroke narrower than 10 units)."""
    im = pair.O if which == 'O' else pair.F
    L = pair.LO if which == 'O' else pair.LF
    h, w = L.shape
    u = pair.u
    sgn = np.sign(step)
    bx = np.clip(np.rint(sm['x'] + sgn * 2.5 * u * sm['nx']).astype(int), 0, w - 1)
    by = np.clip(np.rint(sm['y'] + sgn * 2.5 * u * sm['ny']).astype(int), 0, h - 1)
    dx = np.clip(np.rint(sm['x'] - sgn * 3 * u * sm['nx']).astype(int), 0, w - 1)
    dy = np.clip(np.rint(sm['y'] - sgn * 3 * u * sm['ny']).astype(int), 0, h - 1)
    fx = np.clip(np.rint(sm['x'] + sgn * 10 * u * sm['nx']).astype(int), 0, w - 1)
    fy = np.clip(np.rint(sm['y'] + sgn * 10 * u * sm['ny']).astype(int), 0, h - 1)
    key = f'hsv:{which}'
    if key not in pair.cache:
        pair.cache[key] = hsv(im)
    hh, ss, vv = pair.cache[key]
    hb, sb = hh[by, bx], ss[by, bx]
    yellow = (hb >= 25) & (hb <= 75) & (sb >= 0.22)
    blue = (hb >= 180) & (hb <= 255) & (sb >= 0.22)
    white = (sb < 0.22) & (L[by, bx] - L[dy, dx] > 0.15)
    grey = ss[dy, dx] < 0.22
    narrow = L[fy, fx] < (L[by, bx] + L[dy, dx]) / 2
    return (yellow | blue | white) & grey & narrow & (step != 0)


def runs(flag: np.ndarray, seg: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index runs of True that stay within one segment."""
    if not flag.size:
        return []
    brk = np.r_[True, seg[1:] != seg[:-1]]
    brk_next = np.r_[seg[1:] != seg[:-1], True]
    prev = np.r_[False, flag[:-1]]
    nxt = np.r_[flag[1:], False]
    start = np.flatnonzero(flag & (~prev | brk))
    end = np.flatnonzero(flag & (~nxt | brk_next)) + 1
    return list(zip(start.tolist(), end.tolist()))


def thin(pair: Pair, which: str, sm: dict, d_max: float) -> np.ndarray:
    """Per sample: one side of the edge returns to the other side's level within ``d_max``
    (a pole, post, wire or rail), unlike a cloud or shadow boundary."""
    u = pair.u
    L = pair.LO if which == 'O' else pair.LF
    h, w = L.shape

    def at(k):
        x = np.clip(np.rint(sm['x'] + k * sm['nx']).astype(int), 0, w - 1)
        y = np.clip(np.rint(sm['y'] + k * sm['ny']).astype(int), 0, h - 1)
        return L[y, x]

    out = np.zeros(sm['x'].size, bool)
    for sgn in (1, -1):
        other = at(-sgn * 2 * u)
        this = at(sgn * 1.0 * u)
        step = np.abs(this - other)
        for d in (2.5, 4, 6, 8):
            if d * u > d_max:
                break
            back = np.abs(at(sgn * d * u) - other) < 0.35 * step
            out |= back & (step > 0.05)
    return out


def per_segment(flag: np.ndarray, seg: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(seg, weights=flag.astype(float), minlength=n) / np.maximum(1, np.bincount(seg, minlength=n))


def edge_gaps(pair: Pair, src: str, zone: np.ndarray, exclude: np.ndarray, soft: np.ndarray | None = None) -> dict:
    """Unmatched runs of ``src``'s segments in the other image.

    ``zone`` is the removal zone; ``exclude`` masks samples that cannot count (sky and the
    original's blind spots for invented edges, glare and lit glass for lost ones). Lost edges
    against the sky count only for thin structures (poles, wires, lamp arms); lost edges on open
    ground count only for uprights or long strong edges (curbs), because the pipeline cleans
    stains, skid marks and paint there on purpose. ``soft`` masks samples excluded only for
    segments that are not thin (around lamps: a pole or lamp arm is checked, a glow edge is not).
    Low-contrast straight edges of the final (seam candidates) count inside removal zones too,
    because that is where patch seams are left."""
    s, u = pair.s, pair.u
    other = 'F' if src == 'O' else 'O'
    segs = segments(pair, src)
    sm = samples(segs)
    if not sm['x'].size:
        return dict(gaps=[], samples=0, segments=0, paint_segments=0, seg_lines=segs,
                    seg_usable=np.zeros(0, bool), seg_paint=np.zeros(0, bool), seg_thin=np.zeros(0, bool))
    nseg = len(segs)
    side = s['edge_side'] * u
    st_src = pair.step(src, sm['x'], sm['y'], sm['nx'], sm['ny'], side)
    a_src = np.abs(st_src)
    order = np.argsort(sm['seg'], kind='stable')
    bounds = np.r_[0, np.cumsum(np.bincount(sm['seg'], minlength=nseg))]
    med = np.array([np.median(a_src[order[bounds[i]:bounds[i + 1]]]) if bounds[i + 1] > bounds[i] else 0
                    for i in range(nseg)], np.float32)
    strong = med[sm['seg']] >= s['edge_min_contrast']
    h, w = pair.LO.shape
    xi = np.clip(np.rint(sm['x']).astype(int), 0, w - 1)
    yi = np.clip(np.rint(sm['y']).astype(int), 0, h - 1)
    in_zone = zone[yi, xi]
    excl = exclude[yi, xi]
    pmask = dilate(pair.paint(src), upx(2, u))
    paint = paint_like(pair, src, sm, st_src) | pmask[yi, xi]
    sky = pair.sky()[yi, xi]
    thin_s = thin(pair, src, sm, 9 * u)
    zone_frac = per_segment(in_zone, sm['seg'], nseg)
    excl_frac = per_segment(excl, sm['seg'], nseg)
    paint_frac = per_segment(paint, sm['seg'], nseg)
    sky_frac = per_segment(sky, sm['seg'], nseg)
    thin_frac = per_segment(thin_s, sm['seg'], nseg)
    if soft is not None:
        excl = excl | (soft[yi, xi] & ~(thin_frac >= 0.5)[sm['seg']])
        excl_frac = per_segment(excl, sm['seg'], nseg)
    # Original structure inside a detected removal is still a candidate: permanent
    # fixtures often sit inside/against a removed car's outline. The vision judge, not
    # the pixel check, separates those losses from the intended removal.
    # Inspect a bounded belt on both sides of the removal outline. This reaches fixtures
    # at the car's own edge without treating every expected interior pixel as a separate
    # change candidate.
    if src == 'O':
        belt = dilate(zone, upx(10, u)) & ~erode(zone, upx(10, u))
        belt_frac = per_segment(belt[yi, xi], sm['seg'], nseg)
        zone_ok = (zone_frac < s['edge_in_zone']) | (belt_frac >= 0.05)
    else:
        zone_ok = zone_frac < s['edge_in_zone']
    if src == 'F':
        seam_like = (med <= s['seam_max_contrast']) & (sm['length'] >= s['seam_min_len'] * u) if 'length' in sm else np.zeros(nseg, bool)
        zone_ok = zone_ok | seam_like
    usable_seg = zone_ok & (excl_frac < 0.5) & (paint_frac < 0.5)
    if src == 'O':
        d = segs[:, 2:] - segs[:, :2]
        upright_seg = np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1]) + 1e-6)) < 30
        usable_seg &= (sky_frac < 0.5) | ((thin_frac >= 0.5) & upright_seg)
        pav = pair.pavement('F')
        def side_ok(sign):
            x = np.clip(np.rint(sm['x'] + sign * 3 * u * sm['nx']).astype(int), 0, w - 1)
            y = np.clip(np.rint(sm['y'] + sign * 3 * u * sm['ny']).astype(int), 0, h - 1)
            return pav[y, x]
        ground_frac = per_segment(side_ok(1) & side_ok(-1), sm['seg'], nseg)
    else:
        ground_frac = np.zeros(nseg)
    use = strong & usable_seg[sm['seg']] & ~excl & ~paint
    best = best_step(pair, other, sm, s['edge_search'] * u, side)
    if src == 'F':
        # an edge the final drew is vouched for only by an edge of the original that runs the same
        # way along it (the original's ground texture does not count), and not by ground paint the
        # pipeline wiped
        best = consistent_support(pair, other, sm, s['edge_search'] * u, side, np.sign(st_src), max(1, int(round(3 * u))),
                                  either_way=True)
        wiped = dilate(pair.paint('O') & ~dilate(pair.paint('F'), upx(2, u)) & pair.pavement('O'), upx(2, u))[yi, xi]
        best[wiped] = 0
    if src == 'O':
        # thin structures (poles, posts, rails, wires) must keep their direction too, along a stretch
        ts = (thin_frac >= 0.5)[sm['seg']]
        if ts.any():
            sub = {k: (v[ts] if isinstance(v, np.ndarray) and v.size == ts.size else v) for k, v in sm.items()}
            best[ts] = consistent_support(pair, other, sub, s['edge_search'] * u, side, np.sign(st_src[ts]),
                                          max(1, int(round(2 * u))))
    k = regional_ratio(sm['x'][use], sm['y'][use], best[use], a_src[use], (h, w)) if use.sum() else np.ones(0)
    kk = np.ones(sm['x'].size, np.float32)
    kk[use] = k
    expected = a_src * kk
    unsupported = use & (best < s['edge_keep'] * expected)
    pair.cache[f'edge_debug_{src}'] = dict(seg=sm['seg'], best=best, expected=expected, use=use, excl=excl, paint=paint, strong=strong)
    gaps = []
    min_run = s['edge_gap'] * u
    for a, b in runs(unsupported, sm['seg']):
        if b - a < min_run:
            continue
        i = int(sm['seg'][a])
        n_i = bounds[i + 1] - bounds[i]
        dxs, dys = segs[i, 2] - segs[i, 0], segs[i, 3] - segs[i, 1]
        angle = float(np.degrees(np.arctan2(abs(dxs), abs(dys))))  # 0 = vertical in the image
        contrast = float(np.median(a_src[a:b]))
        upright = angle < 20 and thin_frac[i] >= 0.5
        if src == 'O' and not upright and shadow_edge(pair, sm, a, b, u):
            continue      # a shadow's edge (same colour on both sides, only less light): relit away on purpose
        if ground_frac[i] >= 0.5 and not upright:
            # on open ground only a long, sharp material edge (a curb, an island) counts; soft
            # light-pool boundaries, tyre marks and stains are cleaned on purpose
            near_step = np.abs(pair.step(src, sm['x'][a:b], sm['y'][a:b], sm['nx'][a:b], sm['ny'][a:b], 1.0 * u))
            far_step = np.abs(pair.step(src, sm['x'][a:b], sm['y'][a:b], sm['nx'][a:b], sm['ny'][a:b], 4.0 * u))
            sharp = float(np.median(near_step / np.maximum(far_step, 1e-3)))
            if not (contrast >= 0.3 and sm['length'][i] >= 40 * u and sharp >= 0.7):
                continue
        gaps.append(dict(seg=i, x0=float(sm['x'][a]), y0=float(sm['y'][a]), x1=float(sm['x'][b - 1]), y1=float(sm['y'][b - 1]),
                         length=float(b - a), frac=float((b - a) / max(1, n_i)), contrast=contrast,
                         matched=float(np.median(best[a:b] / np.maximum(expected[a:b], 1e-6))),
                         seg_length=float(sm['length'][i]), from_vertical=angle,
                         at_end=bool(sm['t'][a] <= 0.06 or sm['t'][b - 1] >= 0.94), in_zone=float(in_zone[a:b].mean()),
                         thin=float(thin_frac[i]), ground=float(ground_frac[i]), sky=float(sky_frac[i])))
    return dict(gaps=gaps, samples=int(use.sum()), segments=int(usable_seg.sum()),
                paint_segments=int((paint_frac >= 0.5).sum()), median_ratio=float(np.median(kk[use])) if use.sum() else 1.0,
                seg_lines=segs, seg_usable=usable_seg, seg_paint=paint_frac >= 0.5, seg_thin=thin_frac >= 0.5,
                seg_contrast=med)


def shadow_edge(pair: Pair, sm: dict, a: int, b: int, u: float) -> bool:
    """The original's edge between the same surface in and out of shadow: the dark side is
    clearly darker but has the light side's colour (chromaticity)."""
    O = pair.O
    h, w = O.shape[:2]
    sides = []
    for sign in (1, -1):
        x = np.clip(np.rint(sm['x'][a:b] + sign * 3 * u * sm['nx'][a:b]).astype(int), 0, w - 1)
        y = np.clip(np.rint(sm['y'][a:b] + sign * 3 * u * sm['ny'][a:b]).astype(int), 0, h - 1)
        px = O[y, x].astype(np.float32) + 1.0
        sides.append((np.median(px.sum(axis=1)), np.median(px / px.sum(axis=1, keepdims=True), axis=0)))
    (s1, c1), (s2, c2) = sides
    dark, light = min(s1, s2), max(s1, s2)
    return bool(dark < 0.7 * light and np.abs(c1 - c2).max() < 0.025)


def continues(gap: dict, lines: np.ndarray, usable: np.ndarray, u: float) -> bool:
    """An invented-looking edge that only continues a straight structure the original shows
    beside it (a curb or wall line running through a removal fill)."""
    if not len(lines):
        return False
    p0 = np.array([gap['x0'], gap['y0']])
    p1 = np.array([gap['x1'], gap['y1']])
    d = p1 - p0
    if np.hypot(*d) < 1:
        return False
    ang = np.arctan2(d[1], d[0])
    a = lines[:, :2]
    b = lines[:, 2:]
    dl = b - a
    la = np.arctan2(dl[:, 1], dl[:, 0])
    diff = np.abs(((ang - la) + np.pi / 2) % np.pi - np.pi / 2)
    nrm = np.stack([-dl[:, 1], dl[:, 0]], 1) / np.maximum(np.hypot(dl[:, 0], dl[:, 1]), 1e-6)[:, None]
    dist0 = np.abs(((p0 - a) * nrm).sum(1))
    dist1 = np.abs(((p1 - a) * nrm).sum(1))
    mid = (a + b) / 2
    near = np.hypot(*(mid - (p0 + p1) / 2).T) < 3 * np.hypot(*d) + 60 * u
    ok = (diff < np.radians(8)) & (dist0 < 3 * u) & (dist1 < 3 * u) & near
    return bool(ok.any())


# ------------------------------------------------------------------ blobs
def dog_stack(pair: Pair, which: str) -> list[tuple[float, np.ndarray]]:
    key = f'dog:{which}'
    if key not in pair.cache:
        L = pair.LO if which == 'O' else pair.LF
        sig = [float(v) * pair.u for v in str(pair.s['blob_sigmas']).split(',')]
        pair.cache[key] = [(sg, blur(L, sg) - blur(L, 1.6 * sg)) for sg in sig]
    return pair.cache[key]


def blobs(pair: Pair, which: str) -> list[dict]:
    """Salient, sharp-edged compact blobs of one image."""
    key = f'blobs:{which}'
    if key in pair.cache:
        return pair.cache[key]
    s, u = pair.s, pair.u
    L = pair.LO if which == 'O' else pair.LF
    gy, gx = np.gradient(blur(L, 0.7 * u))
    grad = np.hypot(gx, gy)
    h, w = L.shape
    found = []
    for sg, D in dog_stack(pair, which):
        A = np.abs(D)
        k = max(3, int(round(2.5 * sg)) | 1)
        peak = (A == cv.dilate(A, np.ones((k, k), np.uint8))) & (A >= s['blob_min'])
        bg = cv.blur(A, (max(3, int(16 * sg)) | 1,) * 2) + 1e-4
        sal = A / bg
        # the blob and its ring must lie inside the picture: the frame edge is not an object
        inner = erode(pair.valid, int(2.5 * sg) + 2)
        inner[:int(2.5 * sg) + 2, :] = False
        inner[-int(2.5 * sg) - 2:, :] = False
        inner[:, :int(2.5 * sg) + 2] = False
        inner[:, -int(2.5 * sg) - 2:] = False
        ys, xs = np.nonzero(peak & (sal >= s['blob_salience']) & inner)
        for y, x in zip(ys, xs):
            r = 1.4 * sg
            y0, y1 = max(0, int(y - 2.5 * sg)), min(h, int(y + 2.5 * sg) + 1)
            x0, x1 = max(0, int(x - 2.5 * sg)), min(w, int(x + 2.5 * sg) + 1)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            dd = np.hypot(yy - y, xx - x)
            core = L[y0:y1, x0:x1][dd <= 0.7 * r]
            ring = L[y0:y1, x0:x1][(dd > 1.6 * r) & (dd <= 2.5 * sg)]
            if core.size < 2 or ring.size < 4:
                continue
            contrast = abs(float(np.median(core) - np.median(ring)))
            edge = grad[y0:y1, x0:x1][(dd > 0.5 * r) & (dd <= 1.6 * r)]
            sharp = float(edge.max()) / max(contrast, 1e-3) if edge.size else 0.0
            found.append(dict(x=int(x), y=int(y), sigma=float(sg), resp=float(D[y, x]), salience=float(sal[y, x]),
                              contrast=contrast, sharp=sharp))
    # one blob per place: keep the strongest response within its own radius
    found.sort(key=lambda b: -abs(b['resp']) * b['sigma'])
    kept = []
    grid: dict = {}
    for b in found:
        cell = (int(b['x'] // (8 * u)), int(b['y'] // (8 * u)))
        clash = False
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for o in grid.get((cell[0] + dx, cell[1] + dy), ()):
                    if np.hypot(o['x'] - b['x'], o['y'] - b['y']) < max(o['sigma'], b['sigma']) * 1.5:
                        clash = True
                        break
        if not clash:
            kept.append(b)
            grid.setdefault(cell, []).append(b)
    pair.cache[key] = kept
    return kept


def blob_support(pair: Pair, blist: list[dict], other: str) -> np.ndarray:
    """Strongest same-or-neighbour-scale response the other image shows near each blob."""
    stack = dog_stack(pair, other)
    sig = np.array([sg for sg, _ in stack])
    out = np.zeros(len(blist), np.float32)
    h, w = pair.LO.shape
    for i, b in enumerate(blist):
        j = int(np.argmin(np.abs(sig - b['sigma'])))
        r = max(2.0 * pair.u, 0.75 * b['sigma'])
        y0, y1 = max(0, int(b['y'] - r)), min(h, int(b['y'] + r) + 1)
        x0, x1 = max(0, int(b['x'] - r)), min(w, int(b['x'] + r) + 1)
        best = 0.0
        for jj in (j - 1, j, j + 1):
            if 0 <= jj < len(stack):
                best = max(best, float(np.abs(stack[jj][1][y0:y1, x0:x1]).max()))
        out[i] = best
    return out


def blob_changes(pair: Pair, src: str, zone: np.ndarray, exclude: np.ndarray, near_lines: np.ndarray | None = None) -> dict:
    """Blobs of ``src`` the other image does not show (lost if src is O, invented if F).

    Left out: paint marks, blobs inside removal zones (unless on a line that runs out of the
    zone), bright specks on open ground (litter the pipeline removes on purpose) and, for the
    original, lit glass (darker windows are wanted). Lamps are judged by ``lamp_changes``."""
    s, u = pair.s, pair.u
    other = 'F' if src == 'O' else 'O'
    bl = [b for b in blobs(pair, src) if b['sharp'] >= s['blob_sharp']]
    if not bl:
        return dict(changes=[], blobs=0)
    h, w = pair.LO.shape
    pm = dilate(pair.paint(src), upx(4, u))
    pav = pair.pavement('F')
    lights = dilate(pair.lights(), upx(2, u)) if src == 'O' else np.zeros((h, w), bool)
    glass = pair.lit_areas() if src == 'O' else exclude
    keep = []
    for b in bl:
        x, y = b['x'], b['y']
        if exclude[y, x] or pm[y, x] or lights[y, x]:
            continue
        # a blob at the edge of lit glass changes with the glass (darker panes, the wall between
        # them now lighter): it is judged with the glass, not as an object
        r = int(max(1, 2.0 * b['sigma'], 4 * u))
        if glass[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].mean() > 0.15:
            continue
        if zone[y, x] and not (near_lines is not None and near_lines[y, x]):
            continue
        if pav[y, x] and (b['resp'] > 0 or b['sigma'] < 3.5 * u):
            continue      # a bright speck or a small dark spot on open ground: litter, a paint chip, a stain
        keep.append(b)
    if not keep:
        return dict(changes=[], blobs=0)
    sup = blob_support(pair, keep, other)
    resp = np.array([abs(b['resp']) for b in keep], np.float32)
    k = regional_ratio(np.array([b['x'] for b in keep], np.float32), np.array([b['y'] for b in keep], np.float32),
                       sup, resp, (h, w), cells=4)
    out = []
    for b, sp, kk, r in zip(keep, sup, k, resp):
        m = float(sp / max(kk * r, 1e-6))
        if m < s['blob_keep']:
            out.append(dict(b, matched=m, ratio=float(kk)))
    return dict(changes=out, blobs=len(keep))


def lamp_changes(pair: Pair, zone: np.ndarray) -> list[dict]:
    """Lamps of the original (isolated lights) the final no longer shows as any object.

    A lamp switched off for daylight is darker but still a visible head; an erased one leaves
    plain background. Present when the final's lamp box differs from its ring or holds texture."""
    u = pair.u
    out = []
    eF = pair.band('F', 'fine') ** 2 + pair.band('F', 'medium') ** 2
    h, w = pair.LO.shape
    pav = pair.pavement('F') | pair.pavement('O')
    belt = dilate(zone, upx(10, u)) & ~erode(zone, upx(10, u))
    for lm in pair.lamps():
        x0, y0, x1, y1 = lm['box']
        if pav[(y0 + y1) // 2, (x0 + x1) // 2]:
            continue      # a bright spot on the ground is a reflection or litter, not a lamp head
        g = upx(2, u)
        bx = [max(0, x0 - g), max(0, y0 - g), min(w, x1 + g), min(h, y1 + g)]
        if zone[(y0 + y1) // 2, (x0 + x1) // 2]:
            # A lamp inside a removed vehicle outline is still eligible when the source
            # lamp lies within the same bounded outline belt used for edge candidates.
            if not belt[(y0 + y1) // 2, (x0 + x1) // 2]:
                continue
        R = upx(10, u)
        X0, Y0, X1, Y1 = max(0, x0 - R), max(0, y0 - R), min(w, x1 + R), min(h, y1 + R)
        ring = np.ones((Y1 - Y0, X1 - X0), bool)
        ring[bx[1] - Y0:bx[3] - Y0, bx[0] - X0:bx[2] - X0] = False
        LF = pair.LF[Y0:Y1, X0:X1]
        core = LF[bx[1] - Y0:bx[3] - Y0, bx[0] - X0:bx[2] - X0]
        if core.size < 4 or ring.sum() < 8:
            continue
        diff = float(abs(np.percentile(core, 20) - np.median(LF[ring])))
        diff = max(diff, float(abs(np.percentile(core, 80) - np.median(LF[ring]))))
        tex = float(np.median(eF[bx[1]:bx[3], bx[0]:bx[2]])) / max(float(np.median(eF[Y0:Y1, X0:X1][ring])), 1e-6)
        present = diff >= pair.s['lamp_present'] or tex >= 2.0
        if not present:
            out.append(dict(x=(x0 + x1) // 2, y=(y0 + y1) // 2, sigma=max(x1 - x0, y1 - y0) / 2.0, resp=1.0,
                            contrast=diff, sharp=1.0, salience=0.0, matched=round(diff / max(pair.s['lamp_present'], 1e-6), 3),
                            texture_ratio=tex, box=bx))
    return out
