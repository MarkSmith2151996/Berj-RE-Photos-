"""Hidden standing-object bases and tile seams in a cleared slab.

Command: python -m pipeline.v3.lines.natural slabfix --slab slab.png --objects objects.json --map slab_map.png
         --camera loop.json --marks marks.json --cleared cleared_layer.png[:x,y] --out DIR

1. Hidden bases. A base that a vehicle hid in the original (slab map class vehicle/shadow at its ground point,
   or GPT's `hidden_base`) was invented by the clean-up. It is replaced by a copy of a fully visible base of the
   same kind from this lot, scaled for distance with the camera map, placed where the pole meets the ground
   and pasted as one piece. The pole's ground point is checked against its row's divider.
2. Seams. Straight tile-edge cuts inside cleared areas: long straight runs where the picture steps between two
   neighbouring columns (or rows) much more than around them. A seam that cuts a standing object is fixed
   the same way (the object is replaced by a visible copy); a seam on open pavement has its step removed with a
   smooth ramp that keeps the asphalt texture.
Writes DIR/slab_v2.png, DIR/slabfix.json and before/after crops.
"""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .ground import Ground
from .standing import BASE_GAP_FT
from . import marks as mk

HIDDEN_CLASSES = (2, 3, 4)
INTEGRITY = .6                       # an invented base this balanced about its pole is kept; below it is replaced           # vehicle, shadow, temporary in the slab class map


def base_mask(obj, shape):
    m = np.zeros(shape[:2], np.uint8)
    for p in obj.get('parts', {}).get('base', []):
        if len(p) >= 3: cv.fillPoly(m, [np.round(np.asarray(p)).astype(np.int32)], 1)
    return m


def body_mask(obj, shape):
    m = np.zeros(shape[:2], np.uint8)
    for p in obj.get('parts', {}).get('body', []):
        if len(p) >= 3: cv.fillPoly(m, [np.round(np.asarray(p)).astype(np.int32)], 1)
    return m


def invented_share(obj, invented):
    """Share of an object's base outline that the clean-up synthesised (cleared and not restored as a kept fixture)."""
    m = base_mask(obj, invented.shape) > 0
    return float(invented[m].mean()) if m.any() else None


def is_hidden(obj, cls_map, invented=None, r=6):
    """Hidden in the original: the clean-up's own layers say its base was synthesised (preferred), or the class map
    has a vehicle at its foot."""
    if invented is not None and invented.any():
        sh = invented_share(obj, invented)
        if sh is not None: return sh > .5
    x, y = [int(round(v)) for v in obj['ground']]
    h, w = cls_map.shape
    win = cls_map[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)]
    return bool(np.isin(win, HIDDEN_CLASSES).mean() > .3) or bool(obj.get('hidden_base'))


def pole_axis(obj, shape):
    """(slope, intercept, y_bottom) of the pole shaft: x = slope * y + intercept, fitted on the body outline's bottom."""
    body = body_mask(obj, shape) > 0; ys, xs = np.where(body)
    if len(ys) < 20: return None
    yb = int(ys.max()); rows = [y for y in range(max(int(ys.min()), yb - 60), yb + 1) if body[y].any()]
    cx = np.array([xs[ys == y].mean() for y in rows]); k = np.polyfit(rows, cx, 1)
    return float(k[0]), float(k[1]), yb


def anchor(obj, shape):
    """Where the pole meets its base: the pole axis at the bottom of the shaft (falls back to the ground point)."""
    ax = pole_axis(obj, shape)
    if ax is None: return np.asarray(obj['ground'], float)
    return np.array([ax[0] * ax[2] + ax[1], float(ax[2])])


def base_integrity(obj, shape):
    """Left/right balance of the base about the pole axis (1 = symmetric; a base cut in half is far below 1)."""
    m = base_mask(obj, shape) > 0; ax = pole_axis(obj, shape)
    if ax is None or not m.any(): return None
    ys, xs = np.where(m); ratios = []
    for y in np.unique(ys):
        x = xs[ys == y]; c = ax[0] * y + ax[1]; L, R = c - x.min(), x.max() - c
        if max(L, R) > 2: ratios.append(max(0., min(L, R)) / max(L, R))
    return float(np.median(ratios)) if ratios else None


def fill_like_pavement(res, region, avoid):
    """Cover `region` with asphalt copied from beside it (the side with no objects), feathered: texture, not smear."""
    ys, xs = np.where(region)
    if not len(ys): return res
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1; w = x1 - x0
    best = None
    for dx in (-int(1.6 * w) - 6, int(1.6 * w) + 6, -int(2.6 * w) - 8, int(2.6 * w) + 8):
        sx0, sx1 = x0 + dx, x1 + dx
        if sx0 < 0 or sx1 > res.shape[1]: continue
        bad = avoid[y0:y1, sx0:sx1].mean()
        if best is None or bad < best[0]: best = (bad, dx)
    if best is None: return cv.inpaint(res, region.astype(np.uint8), 5, cv.INPAINT_TELEA)
    dx = best[1]; a = cv.GaussianBlur(region.astype(np.float32), (0, 0), 1.5); a = np.maximum(a, region)
    src = np.roll(res, -dx, axis=1)
    out = res.astype(np.float32) * (1 - a[..., None]) + src.astype(np.float32) * a[..., None]
    return out.round().astype(np.uint8)


def foot(obj):
    """Ground point of an object: the lowest point of its base outline near the GPT ground point."""
    pts = np.vstack([np.asarray(p, float) for p in obj.get('parts', {}).get('base', []) if len(p) >= 3] or [np.zeros((0, 2))])
    g = np.asarray(obj['ground'], float)
    if not len(pts): return g
    return np.array([np.median(pts[:, 0]), g[1]])


def extend_pole(res, src, target, base_top_mask):
    """Continue the target's pole shaft straight down to the top of its new base (the old, taller or lower base is gone)."""
    body = body_mask(target, src.shape) > 0
    ys, xs = np.where(body)
    if len(ys) < 20: return res
    yb = ys.max(); rows = [y for y in range(yb - 25, yb - 5) if body[y].any()]
    if len(rows) < 5: return res
    cx = np.array([xs[ys == y].mean() for y in rows]); wd = np.array([(ys == y).sum() for y in rows])
    k = np.polyfit(rows, cx, 1); half = max(1, int(round(np.median(wd) / 2)))
    bt = np.where(base_top_mask)
    if not len(bt[0]): return res
    y_stop = int(bt[0][np.abs(bt[1] - np.polyval(k, bt[0])) <= half + 1].min()) if (np.abs(bt[1] - np.polyval(k, bt[0])) <= half + 1).any() else int(bt[0].min())
    ref_y = rows[-1]; strip = src[ref_y, int(round(np.polyval(k, ref_y))) - half - 1:int(round(np.polyval(k, ref_y))) + half + 2].astype(np.float32)
    for y in range(yb - 4, y_stop + 2):
        x = int(round(np.polyval(k, y)))
        seg = res[y, x - half - 1:x + half + 2].astype(np.float32)
        if seg.shape != strip.shape: continue
        w = np.ones(len(seg)); w[0] = w[-1] = .5
        res[y, x - half - 1:x + half + 2] = (seg * (1 - w[:, None]) + strip * w[:, None]).round().astype(np.uint8)
    return res


def paste_base(slab, donor, target, ground, log, pavement=None, avoid_objs=()):
    """Copy donor's base (+ a little pavement and the pole's foot) onto target's ground point, scaled by distance."""
    dm = base_mask(donor, slab.shape)
    if dm.sum() < 20: return None
    df = anchor(donor, slab.shape); tf = anchor(target, slab.shape)
    s = float(np.sqrt(np.prod(ground.ppf([tf]), axis=0) / np.prod(ground.ppf([df]), axis=0))[0])
    ys, xs = np.where(dm > 0); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    m = int(max(6, .35 * max(x1 - x0, y1 - y0)))
    x0, y0, x1, y1 = max(0, x0 - m), max(0, y0 - m), min(slab.shape[1], x1 + m), min(slab.shape[0], y1 + m)
    patch = slab[y0:y1, x0:x1]; pm = dm[y0:y1, x0:x1].astype(np.float32)
    # one piece: the base, a ring of its own pavement and its contact shadow, feathered out
    ring = cv.dilate(pm, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * m // 2 + 1,) * 2))
    if pavement is not None: ring = ring * np.maximum(pavement[y0:y1, x0:x1].astype(np.float32), pm)   # never copy what is not pavement
    alpha = cv.GaussianBlur(ring, (0, 0), max(1., m / 4)) * (ring > 0); alpha = np.maximum(alpha, pm)
    # scale about the donor foot, then translate onto the target foot
    a = np.array([[s, 0, tf[0] - s * df[0]], [0, s, tf[1] - s * df[1]]])
    a[:, 2] += a[:, :2] @ [x0, y0]
    out_c = cv.warpAffine(patch, a, (slab.shape[1], slab.shape[0]), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT)
    out_a = cv.warpAffine(alpha, a, (slab.shape[1], slab.shape[0]), flags=cv.INTER_LINEAR)
    # the invented base under it must be fully covered: inpaint whatever of it the copy does not cover
    old = cv.dilate(base_mask(target, slab.shape), np.ones((5, 5), np.uint8))
    avoid = np.zeros(slab.shape[:2], np.float32)
    for o in avoid_objs: avoid = np.maximum(avoid, (base_mask(o, slab.shape) | body_mask(o, slab.shape)).astype(np.float32))
    res = fill_like_pavement(slab, (old > 0) & ~(body_mask(target, slab.shape) > 0), avoid)
    res = (res * (1 - out_a[..., None]) + out_c * out_a[..., None]).round().astype(np.uint8)
    # the pole stays on top of its base: restore the target's own body pixels above the pasted base
    body = body_mask(target, slab.shape)
    pasted_base = cv.warpAffine(pm, a, (slab.shape[1], slab.shape[0])) > .5
    keep = (body > 0) & ~pasted_base & (old == 0)
    res[keep] = slab[keep]
    res = extend_pole(res, slab, target, pasted_base)
    log(f"base of {target['id']} replaced by {donor['id']} scaled {s:.2f}")
    ys, xs = np.where(pasted_base)
    new_foot = np.array([np.median(xs), ys.max()]) if len(ys) else tf
    return res, dict(target=target['id'], donor=donor['id'], scale=round(s, 3), anchor=tf.tolist(), donor_anchor=df.tolist(),
                     foot=new_foot.tolist(), _mask=pasted_base, _old=old > 0,
                     box=[int(v) for v in cv.boundingRect((out_a > .05).astype(np.uint8))])


def divider_check(obj, ground, marks):
    g = ground.to_ground([foot(obj)])[0]; best = None
    for e in marks:
        if e.get('type') != 'divider' or e['kind'] != 'line': continue
        p = np.asarray(e['pts'], float); a, b = p[0], p[-1]; d = b - a
        t = np.clip((g - a) @ d / (d @ d), 0, 1); dist = float(np.linalg.norm(a + t * d - g))
        if best is None or dist < best[0]: best = (dist, e.get('group'))
    return None if best is None else dict(row=best[1], distance_ft=round(best[0], 2), on_divider=best[0] <= 1.5)


def seams(img, cleared, min_len=28, thr=4., band=3, max_step=30.):
    """Straight vertical/horizontal step lines inside cleared pavement: list of (axis, pos, start, end, step).

    A tile seam is a long run along one column (or row) where the side-to-side mean step keeps one sign and stands
    well above the texture's own step noise; object edges are kept out by `cleared` (pavement only).
    """
    lum = cv.cvtColor(img, cv.COLOR_BGR2GRAY).astype(np.float32)
    tex = np.sqrt(np.maximum(cv.blur(lum * lum, (5, 5)) - cv.blur(lum, (5, 5)) ** 2, 0)) * 3   # texture energy: a smoother tile is a seam too
    out = []
    for axis, chan in ((1, 'brightness'), (0, 'brightness'), (1, 'texture'), (0, 'texture')):
        src = lum if chan == 'brightness' else tex
        L = src if axis == 1 else np.ascontiguousarray(src.T); C = (cleared if axis == 1 else np.ascontiguousarray(cleared.T)) > 0
        k = np.zeros((1, 2 * band), np.float32); k[0, :band] = -1. / band; k[0, band:] = 1. / band
        S = cv.filter2D(L, -1, k, anchor=(band, 0), borderType=cv.BORDER_REPLICATE)          # right mean - left mean at x|x+1
        S = cv.blur(S, (1, 9))
        noise = cv.blur(np.abs(S), (41, 41)) + .5
        ok = C & np.roll(C, -band, axis=1) & np.roll(C, band - 1, axis=1)
        for sign in (1, -1):
            hit = ((sign * S) > np.maximum(thr, 2.2 * noise)) & ok & (np.abs(S) <= max_step)
            hc = cv.morphologyEx(hit.astype(np.uint8), cv.MORPH_CLOSE, np.ones((5, 1), np.uint8))
            n, lab, st, _ = cv.connectedComponentsWithStats(hc, 8)
            for i in range(1, n):
                x, y, w, h, a = st[i]
                if h >= min_len and w <= 3 and a >= .6 * h:
                    col = int(round(np.median(np.where(lab[y:y + h, x:x + w] == i)[1]))) + x
                    out.append(dict(axis='vertical' if axis == 1 else 'horizontal', pos=col, start=int(y), end=int(y + h),
                                    step=round(float(np.median(S[y:y + h, col])), 2), channel=chan))
    return out


def retexture(img, cleared, real=None, win=9, ref_win=151, ratio=.6, min_area=150, seed=7):
    """Patches of cleared pavement clearly smoother than the pavement around them get their missing grain back.

    Texture = local std of brightness in a `win` window, clipped at twice its median so paint and crack edges do not
    lift the reference. The reference is the mean clipped texture of the pavement within `ref_win` (cleared and real
    alike: on a fully cleared lot the cleared plate is the norm). A patch is a connected region of at least
    `min_area` px whose texture is under `ratio` of the reference; it gets fine grain (blurred noise) that makes up
    the missing variance, feathered at its edge. Brightness is unchanged, so the patch's straight tile edge goes.
    Returns (image, number of patches, share of cleared pixels touched)."""
    lum = cv.cvtColor(img, cv.COLOR_BGR2GRAY).astype(np.float32)
    var = np.maximum(cv.blur(lum * lum, (win, win)) - cv.blur(lum, (win, win)) ** 2, 0); tex = np.sqrt(var)
    pav = (cleared > 0) if real is None else ((cleared > 0) | (real > 0))
    med = float(np.median(tex[pav])) if pav.any() else 1.; tc = np.minimum(tex, 2 * med)
    r = pav.astype(np.float32); den = cv.blur(r, (ref_win, ref_win))
    ref = cv.blur(tc * r, (ref_win, ref_win)) / np.maximum(den, 1e-6); ref[den < .05] = med
    smooth = ((tex < ratio * ref) & (cleared > 0)).astype(np.uint8)
    smooth = cv.morphologyEx(smooth, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv.connectedComponentsWithStats(smooth, 8)
    keep = np.zeros_like(smooth)
    for i in range(1, n):
        if st[i, 4] >= min_area: keep[lab == i] = 1
    w = cv.GaussianBlur(cv.dilate(keep, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 2.5) * (cleared > 0)
    need = np.sqrt(np.maximum(ref ** 2 - var, 0)) * np.clip(w, 0, 1)
    rng = np.random.default_rng(seed); nz = cv.GaussianBlur(rng.standard_normal(lum.shape).astype(np.float32), (0, 0), .7)
    nz /= max(float(nz.std()), 1e-6)
    out = img.astype(np.float32) + (nz * need)[..., None]
    touched = float(((w > .05) & (cleared > 0)).sum() / max((cleared > 0).sum(), 1))
    return np.clip(out, 0, 255).round().astype(np.uint8), int((st[1:, 4] >= min_area).sum()) if n > 1 else 0, touched


def retexture_around(img, box, keep_out, grow=2.5, ratio=.65, min_area=60, seed=11):
    """The same grain restore in a box around a replaced base, against the texture of that box's own pavement
    (70th percentile outside the base): the smooth tile an earlier clear left beside a base is found even where it
    touches the base. Returns (image, touched px)."""
    x, y, w, h = box; cx, cy = x + w / 2, y + h / 2; W2, H2 = w * grow, h * grow
    x0, y0 = max(0, int(cx - W2)), max(0, int(cy - H2)); x1, y1 = min(img.shape[1], int(cx + W2)), min(img.shape[0], int(cy + H2))
    sub = img[y0:y1, x0:x1]; ko = keep_out[y0:y1, x0:x1] > 0
    lum = cv.cvtColor(sub, cv.COLOR_BGR2GRAY).astype(np.float32)
    var = np.maximum(cv.blur(lum * lum, (9, 9)) - cv.blur(lum, (9, 9)) ** 2, 0); tex = np.sqrt(var)
    free = ~cv.dilate(ko.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if free.sum() < 200: return img, 0
    ref = float(np.percentile(tex[free], 70))
    smooth = ((tex < ratio * ref) & free).astype(np.uint8)
    smooth = cv.morphologyEx(smooth, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv.connectedComponentsWithStats(smooth, 8); keep = np.zeros_like(smooth)
    for i in range(1, n):
        if st[i, 4] >= min_area: keep[lab == i] = 1
    wgt = cv.GaussianBlur(cv.dilate(keep, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 2.) * free
    need = np.sqrt(np.maximum(ref ** 2 - var, 0)) * np.clip(wgt, 0, 1)
    rng = np.random.default_rng(seed); nz = cv.GaussianBlur(rng.standard_normal(lum.shape).astype(np.float32), (0, 0), .7); nz /= max(float(nz.std()), 1e-6)
    sub2 = sub.astype(np.float32) + (nz * need)[..., None]
    # a tile is also often a little brighter: bring brighter-than-surroundings patches down to the local level
    # (darker things - shadows, tyre marks, cracks - are real and stay)
    lum2 = cv.cvtColor(np.clip(sub2, 0, 255).astype(np.uint8), cv.COLOR_BGR2GRAY)
    bg = cv.medianBlur(lum2, 41 if min(lum2.shape) > 41 else 3).astype(np.float32)
    diff = cv.GaussianBlur(lum2.astype(np.float32), (0, 0), 4) - bg
    lift = np.clip(diff - 2.5, 0, 25) * free
    lift = cv.GaussianBlur(lift, (0, 0), 3)
    sub2 -= lift[..., None]
    out = img.copy(); out[y0:y1, x0:x1] = np.clip(sub2, 0, 255).round().astype(np.uint8)
    return out, int(((wgt > .05) | (lift > .5)).sum())


def fix_seam(img, s, width=8):
    """Remove a seam's low-frequency step with a smooth ramp across it; fine texture is kept."""
    res = img.astype(np.float32)
    v = s['axis'] == 'vertical'; R = res if v else res.transpose(1, 0, 2)
    p, a, b = s['pos'], s['start'], s['end']
    lo = cv.GaussianBlur(R[a:b], (0, 0), 3)
    left = lo[:, max(0, p - width):p + 1].mean(axis=1); right = lo[:, p + 1:p + 2 + width].mean(axis=1)
    step = right - left                                           # per row along the seam
    xs = np.arange(max(0, p - 2 * width), min(R.shape[1], p + 2 * width + 2))
    t = np.clip((xs - (p + .5)) / (2 * width), -1, 1)
    corr = -np.sign(t)[None, :, None] * (1 - np.abs(t))[None, :, None] * step[:, None, :] / 2
    taper = np.minimum(np.arange(b - a), np.arange(b - a)[::-1]).clip(0, 10) / 10.
    R[a:b, xs] += corr * taper[:, None, None]
    out = R if v else R.transpose(1, 0, 2)
    return np.clip(out, 0, 255).round().astype(np.uint8)


def layer_mask(specs, shape):
    out = np.zeros(shape[:2], np.uint8)
    for spec in specs:
        path, _, off = spec.partition(':'); lay = cv.imread(path, cv.IMREAD_UNCHANGED)
        al = lay[..., 3] if lay.ndim == 3 and lay.shape[2] == 4 else (lay if lay.ndim == 2 else lay.max(axis=2))
        ox, oy = (int(v) for v in off.split(',')) if off else (0, 0)
        h, w = min(al.shape[0], shape[0] - oy), min(al.shape[1], shape[1] - ox)
        out[oy:oy + h, ox:ox + w] |= (al[:h, :w] > 128).astype(np.uint8)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog='natural slabfix', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--slab', type=Path, required=True); p.add_argument('--objects', type=Path, required=True)
    p.add_argument('--map', type=Path, required=True); p.add_argument('--camera', type=Path, required=True)
    p.add_argument('--marks', type=Path, required=True)
    p.add_argument('--cleared', action='append', default=[], help='cleared-area layer PNG, optionally :x,y offset (repeatable)')
    p.add_argument('--kept', action='append', default=[], help='kept-fixture layer PNG (real pixels restored over the clear), :x,y offset')
    p.add_argument('--lot', type=Path, help='lot mask: a copied base never brings non-pavement pixels with it')
    p.add_argument('--replace-all', action='store_true', help='replace every hidden base, even a whole-looking invented one')
    p.add_argument('--objects-alpha', type=Path, help='standing-objects alpha: written again as objects_alpha_v2.png with each replaced base')
    p.add_argument('--no-retexture', action='store_true', help='skip the grain restore of smooth cleared patches')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    from .render import read_map
    log = print
    slab = cv.imread(str(a.slab)); cm = read_map(a.map); g = Ground.load(a.camera); marks = mk.load(a.marks)
    objs = json.loads(a.objects.read_text())['objects']; a.out.mkdir(parents=True, exist_ok=True)
    report = dict(bases=[], seams=[], divider=[])
    res = slab.copy()
    cleared = layer_mask(a.cleared, slab.shape); kept = layer_mask(a.kept, slab.shape)
    invented = (cleared > 0) & ~(kept > 0)
    pav = None
    if a.lot:
        from .render import read_mask
        pav = read_mask(a.lot, slab.shape) > 0
    kinds = {}
    for o in objs: kinds.setdefault(o['type'], []).append(o)
    for o in objs:
        if o['type'] != 'lamp': continue
        o['hidden'] = is_hidden(o, cm, invented); o['invented_share'] = invented_share(o, invented)
        o['integrity'] = base_integrity(o, slab.shape)
        chk = divider_check(o, g, marks)
        if chk: report['divider'].append(dict(id=o['id'], **chk))
    for o in objs:
        if o['type'] != 'lamp' or not o.get('hidden'): continue
        if not a.replace_all and o.get('integrity') is not None and o['integrity'] >= INTEGRITY:
            report['bases'].append(dict(target=o['id'], kept='invented base is whole (left/right balance %.2f)' % o['integrity'],
                                        invented_share=round(o['invented_share'] or 0, 2))); continue
        donors = [d for d in kinds['lamp'] if not d.get('hidden') and d is not o and base_mask(d, slab.shape).sum() > 50]
        if not donors:
            report['bases'].append(dict(target=o['id'], error='no fully visible base of the same kind')); continue
        tg = g.to_ground([foot(o)])[0]
        donor = min(donors, key=lambda d: np.linalg.norm(g.to_ground([foot(d)])[0] - tg))
        r = paste_base(res, donor, o, g, log, pav, objs)
        if r is None: report['bases'].append(dict(target=o['id'], error='donor base outline empty')); continue
        res, rec = r; rec['invented_share'] = round(o['invented_share'] or 0, 2); report['bases'].append(rec)
    # seams inside cleared areas
    objm = np.zeros(slab.shape[:2], np.uint8)
    for o in objs: objm |= base_mask(o, slab.shape) | body_mask(o, slab.shape)
    cleared = cv.erode(cleared, np.ones((7, 7), np.uint8)) & (cv.dilate(objm, np.ones((15, 15), np.uint8)) == 0)
    for b in report['bases']:        # a replaced base's own outline is not a tile seam
        if 'box' in b:
            x, y, w, h = b['box']; cx, cy = x + w // 2, y + h // 2
            cv.ellipse(cleared, (cx, cy), (w // 2 + 4, h // 2 + 4), 0, 0, 360, 0, -1)
    found = seams(res, cleared)
    objmask = np.zeros(slab.shape[:2], np.uint8)
    for o in objs: objmask |= base_mask(o, slab.shape) | body_mask(o, slab.shape)
    for s in found:
        pts = [(s['pos'], y) for y in range(s['start'], s['end'])] if s['axis'] == 'vertical' else [(x, s['pos']) for x in range(s['start'], s['end'])]
        hit = [o['id'] for o in objs if any(base_mask(o, slab.shape)[y, x] for x, y in pts[::4])] if objmask[[p[1] for p in pts], [p[0] for p in pts]].any() else []
        s['cuts_objects'] = hit
        if not hit:
            res = fix_seam(res, s); s['fixed'] = 'step ramp'
        else:
            s['fixed'] = 'object replaced' if any(b.get('target') in hit for b in report['bases']) else 'object cut: listed'
    report['seams'] = found
    if not a.no_retexture:      # smooth invented tiles: the grain they lack is put back (their straight edges go with it)
        from .render import read_mask
        pavm = read_mask(a.lot) > 0 if a.lot else np.ones(slab.shape[:2], bool)
        real = pavm & (layer_mask(a.cleared, slab.shape) == 0) & (objm == 0)
        res, npatch, touched = retexture(res, cleared, real); report['retexture'] = dict(patches=npatch, share_of_cleared=round(touched, 3))
    for b in report['bases']:       # the tile beside a replaced base, against that base's own surroundings
        if '_mask' not in b: continue
        t = next(o for o in objs if o['id'] == b['target'])
        ko = (b['_mask'] | (body_mask(t, slab.shape) > 0)).astype(np.uint8)
        if a.lot:
            from .render import read_mask
            ko |= (read_mask(a.lot) == 0).astype(np.uint8)
        res, n_px = retexture_around(res, b['box'], ko); b['retextured_px'] = n_px
    if a.objects_alpha:
        al = cv.imread(str(a.objects_alpha), 0).astype(np.float32) / 255
        for b in report['bases']:
            if '_mask' not in b: continue
            t = next(o for o in objs if o['id'] == b['target']); body = body_mask(t, slab.shape) > 0
            gap = max(2, int(round(BASE_GAP_FT * float(np.max(g.ppf([b['foot']]))))))
            old_r = cv.dilate(b['_old'].astype(np.uint8), np.ones((2 * gap + 9,) * 2, np.uint8)) > 0
            al[old_r & ~body] = 0                                             # the old (invented) base is pavement now
            new = cv.dilate(b['_mask'].astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * gap + 1,) * 2)) > 0
            al[new] = 1.; al[body] = np.maximum(al[body], 1.)
        cv.imwrite(str(a.out / 'objects_alpha_v2.png'), (al * 255).round().astype(np.uint8))
    for b in report['bases']: b.pop('_mask', None); b.pop('_old', None)
    cv.imwrite(str(a.out / 'slab_v2.png'), res, [cv.IMWRITE_PNG_COMPRESSION, 3])
    for b in report['bases']:
        if 'box' not in b: continue
        x, y, w, h = b['box']; m = max(60, w)
        x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(slab.shape[1], x + w + m), min(slab.shape[0], y + h + m)
        crop = lambda im: cv.resize(im[y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv.INTER_CUBIC)
        cv.imwrite(str(a.out / f"base_{b['target']}_before_after.jpg"), np.hstack([crop(slab), crop(res)]), [cv.IMWRITE_JPEG_QUALITY, 92])
    (a.out / 'slabfix.json').write_text(json.dumps(report, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    print(json.dumps(dict(bases=report['bases'], seams=len(found), fixed=sum(1 for s in found if s.get('fixed') == 'step ramp'),
                          divider=report['divider']), indent=1))


if __name__ == '__main__':
    main()
