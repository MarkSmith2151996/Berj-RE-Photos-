"""One trace of a striped zone in a ground box (see `shape` for the rules), driven by a loop state.

The state carries what the self-grading loop changed: grid lines to re-check at the lower bar, seed segments from
unexplained paint, and spans the loop found on bare asphalt. A trace is a list of marks; each mark has ground end
points, a per-sample status along its length and its two end statuses. Kinds: edge, divider, stripe (zone marks)
and context (other paint in the box that is not part of the zone, kept so every paint pixel can be accounted for).
"""
import numpy as np
from shapely.geometry import LineString, Point

from . import shape as sh

LABEL = {2: 'paint', 1: 'weak', 0: 'bare', -1: 'hidden', -2: 'out'}


def new_state(bar=6.0, low=3.5):
    return dict(bar=bar, low=low, lower=set(), seeds=[], trim=set(), drop_ctx=set(), refit_edges=False, round=0)


def _mark(kind, a, b, L, td, st_bar, st_low, colour, part=None, lower=False, **kw):
    pts, st = sh.sample_status(L, td, a, b, st_bar, st_low, colour)
    if not lower: st = np.where(st == 1, 0, st)          # weak paint counts only where the loop looks harder
    m = dict(kind=kind, part=part, a=np.asarray(a, float), b=np.asarray(b, float), status=st, **kw)
    m['ends'] = [_end_status(st[:4]), _end_status(st[::-1][:4])]
    return m


def _end_status(st):
    if (st == -2).any() and not (st >= 1).any(): return 'hidden'      # runs out of the photo
    if (st[:2] == -1).all() or (st[:2] == -2).all(): return 'hidden'
    return 'visible'


def painted_len(m):
    return float((m['status'] >= 1).sum() * sh.STEP_FT)


def trace(L, td, colour, state, priors=(), refiner=None):
    bar, low = state['bar'], state['low']
    P = sh.paint_px(L, bar, colour)
    segs = sh.hough_lines(P, td) + [np.asarray(s, float) for s in state['seeds']]
    lines = sh.merge_segments(segs)
    pts, wts = sh.paint_points(P, L, td)
    for ln in lines:
        if refiner is not None: refiner.refine(ln)
        else: sh.refine_line(ln, pts, wts)
    for ln in lines:
        _, st = sh.sample_status(L, td, *ln.ends(), bar, low, colour); ln.painted = float((st == 2).sum() * sh.STEP_FT)
    lines = [ln for ln in lines if ln.painted >= 1.0]
    fam_ang, fam = sh.stripe_family(lines)
    fam_ids = {id(m) for m in fam}
    # outline candidates: not parallel to the stripes, enough paint; near-duplicates merged (keep the better painted)
    cand = sorted([ln for ln in lines if id(ln) not in fam_ids and ln.painted >= 3.0 and ln.painted >= .45 * ln.length()
                   and (fam_ang is None or sh.adiff(ln.angle, fam_ang) > 6)], key=lambda l: -l.painted)
    outline = []
    def same(ln, o):     # same photo line: angle and offset compared where the paint was measured (photo px)
        if refiner is None: return sh.adiff(o.angle, ln.angle) <= 6 and sh.own_offset(ln, o, pts) <= .45
        pa, pb = refiner.to_img(o.ends()); qa, qb = refiner.to_img(ln.ends())
        u = (pb - pa) / np.linalg.norm(pb - pa); nr = np.array([-u[1], u[0]]); v = (qb - qa) / np.linalg.norm(qb - qa)
        ang = np.degrees(np.arccos(min(1., abs(u @ v))))
        return ang <= 4 and max(abs((qa - pa) @ nr), abs((qb - pa) @ nr)) <= 2.0 * refiner.up
    for ln in cand:
        dup = next((o for o in outline if same(ln, o)), None)
        if dup is None: outline.append(ln)
        else:
            tt = (ln.ends() - dup.p) @ dup.d
            dup.t0 = min(dup.t0, float(tt.min())); dup.t1 = max(dup.t1, float(tt.max()))
            if refiner is not None: refiner.refine(dup)
            else: sh.refine_line(dup, pts, wts)
    for pr in priors:
        ln = sh.snap_prior(pr, lines, box=td.box)
        if ln not in outline: outline.append(ln)
    out = dict(family_angle=fam_ang, n_family=len(fam), lines=lines, outline=outline, parts=[], marks=[])
    if fam_ang is None: return out
    # family paint: base-bar paint near the family lines
    import cv2 as cv
    FPu = np.zeros(P.shape, np.uint8)
    th = max(1, int(round(2 * sh.BAND_FT / td.res)))
    for m in fam:
        for a, b in m.segs:
            pa, pb = np.rint(td.to_px([a, b])).astype(int)
            cv.line(FPu, tuple(int(v) for v in pa), tuple(int(v) for v in pb), 1, th)
    FP = (FPu > 0) & P
    parts = build_parts(outline, FP, L, td, bar, low, colour)
    if state.get('refit_edges') and refiner is not None and parts:
        # look harder along the predicted outline: each line that forms a part side is re-measured on the photo along
        # the whole side at the lower bar (faint or wire-crossed edges), then the parts are rebuilt
        for ln in outline:
            ext = []
            for poly in parts:
                for k in range(len(poly.exterior.coords) - 1):
                    a_, b_ = np.asarray(poly.exterior.coords[k]), np.asarray(poly.exterior.coords[k + 1])
                    if max(abs((a_ - ln.p) @ ln.n), abs((b_ - ln.p) @ ln.n)) < .05 and np.linalg.norm(b_ - a_) > 1.:
                        ext += [float((a_ - ln.p) @ ln.d), float((b_ - ln.p) @ ln.d)]
            if ext:
                ln.t0, ln.t1 = min(ext), max(ext); refiner.refine(ln, iters=4, z_min=low, gate=True); ln.refit = True
        parts = build_parts(outline, FP, L, td, bar, low, colour)
    out['parts'] = parts
    # outline edges of each part (sides shared by two parts are the divider: drawn once)
    marks = []; seen_div = []
    for pi, poly in enumerate(parts):
        c = np.asarray(poly.exterior.coords)[:-1]
        sides = _merge_collinear([(c[i], c[(i + 1) % len(c)]) for i in range(len(c))])
        for a, b in sides:
            mid = Point((a + b) / 2)
            other = [pj for pj, q in enumerate(parts) if pj != pi and q.boundary.distance(mid) < .05]
            on_box = sh.sbox(*td.box).exterior.distance(mid) < .05
            if other:
                key = tuple(sorted((pi, other[0])))
                if key in seen_div: continue
                seen_div.append(key)
                marks.append(_mark('divider', a, b, L, td, bar, low, colour, part=f'{key[0]}|{key[1]}'))
            else:
                marks.append(_mark('edge', a, b, L, td, bar, low, colour, part=pi, box_limit=bool(on_box)))
    # stripes per part
    out['fits'] = []
    for pi, poly in enumerate(parts):
        fit = fit_stripes(poly, FP, td, fam_ang)
        out['fits'].append(fit)
        if fit is None: continue
        ang, sp, ph, offs = fit
        d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]); n = np.array([-d[1], d[0]])
        cen = np.asarray(poly.centroid.coords[0]); big = 4 * np.sqrt(poly.area) + 20
        for k, o in enumerate(offs):
            key = (pi, k)
            base = o * n + (cen @ d) * d                      # the grid line's point nearest the part
            seg = LineString([base - big * d, base + big * d]).intersection(poly)
            for g in getattr(seg, 'geoms', [seg]):
                if g.is_empty or g.length < .3: continue
                a, b = np.asarray(g.coords)[[0, -1]]
                m = _mark('stripe', a, b, L, td, bar, low, colour, part=pi, lower=key in state['lower'],
                          grid=dict(part=pi, k=k, angle=ang, spacing=sp, offset=float(o)))
                if key in state['trim']: m = _trim(m, L, td, bar, low, colour, key in state['lower'])
                st = m['status']; vis = st >= 0
                m['decision'] = ('hidden' if not vis.any() else
                                 'drawn' if (st[vis] >= 1).mean() >= .5 and painted_len(m) >= .5 else 'dropped')
                marks.append(m)
    # context: painted lines not used as zone sides (stall lines, the divider beyond the zone)
    zone_u = None
    from shapely.ops import unary_union as uu
    zone_u = uu(parts) if parts else None
    for ci, ln in enumerate(lines):
        if ci in state['drop_ctx']: continue
        a, b = ln.ends()
        seg = LineString([a, b])
        if zone_u is not None: seg = seg.difference(zone_u.buffer(sh.BAND_FT))
        for g in getattr(seg, 'geoms', [seg]):
            if g.is_empty or g.length < .8: continue
            ga, gb = np.asarray(g.coords)[[0, -1]]
            m = _mark('context', ga, gb, L, td, bar, low, colour, line=ci)
            if painted_len(m) >= .6: marks.append(m)
    out['marks'] = marks
    out['family'] = fam; out['FP'] = FP
    return out


def build_parts(outline, FP, L, td, bar, low, colour):
    """Zone parts from the outline arrangement: faces carrying stripe paint, merged across unpainted shared sides."""
    # faces of the outline arrangement that carry stripe paint
    faces = sh.faces(outline, td)
    info = []
    for f in faces:
        r = sh.face_raster(f, td); vis = r & ~L['out'] & ~L['blocked']
        nv = int(vis.sum()); info.append(dict(poly=f, dens=(FP & r).sum() / max(nv, 1), nvis=nv))
    dmax = max([i['dens'] for i in info if i['nvis'] * td.res ** 2 > 4] or [0])
    zone = [i for i in info if dmax > 0 and i['dens'] >= .35 * dmax and i['nvis'] * td.res ** 2 > 2]
    # merge zone faces across unpainted shared sides; a painted shared side splits parts
    par = list(range(len(zone)))
    find = lambda i: i if par[i] == i else find(par[i])
    splits = []
    for i in range(len(zone)):
        for j in range(i + 1, len(zone)):
            s = zone[i]['poly'].boundary.intersection(zone[j]['poly'].boundary)
            if s.is_empty or s.length < .5: continue
            geoms = getattr(s, 'geoms', [s])
            painted = vis_n = 0
            for gm in geoms:
                if gm.length < .05: continue
                c = np.asarray(gm.coords)
                _, st = sh.sample_status(L, td, c[0], c[-1], bar, low, colour)
                painted += (st == 2).sum(); vis_n += (st >= 0).sum()
            if vis_n and painted / vis_n >= .4: splits.append((i, j, s))
            else: par[find(i)] = find(j)
    groups = {}
    for i in range(len(zone)): groups.setdefault(find(i), []).append(zone[i]['poly'])
    from shapely.ops import unary_union
    parts = []
    for k, polys in enumerate(sorted(groups.values(), key=lambda g: -unary_union(g).area)):
        u = unary_union(polys).buffer(0)
        if u.geom_type != 'Polygon': u = max(u.geoms, key=lambda g: g.area)
        parts.append(u.simplify(.02))
    if parts:   # slivers between near-parallel lines are not parts
        amax = max(p.area for p in parts); parts = [p for p in parts if p.area >= max(8., .1 * amax)]
    return parts


def _merge_collinear(sides, tol=2.5):
    out = []
    for a, b in sides:
        if out:
            pa, pb = out[-1]; d1 = pb - pa; d2 = b - a
            ang = abs(np.degrees(np.arctan2(d1[0] * d2[1] - d1[1] * d2[0], d1 @ d2)))
            if ang < tol: out[-1] = (pa, b); continue
        out.append((a, b))
    if len(out) > 2:
        pa, pb = out[-1]; a, b = out[0]; d1 = pb - pa; d2 = b - a
        if abs(np.degrees(np.arctan2(d1[0] * d2[1] - d1[1] * d2[0], d1 @ d2))) < tol: out[0] = (pa, b); out.pop()
    return [(np.asarray(a), np.asarray(b)) for a, b in out]


def _trim(m, L, td, bar, low, colour, lower):
    """Shorten a stripe whose end runs are bare asphalt (the hatch stops short of the outline)."""
    st = m['status']; good = np.where(st >= (1 if lower else 2))[0]
    if not len(good): return m
    i0, i1 = good[0], good[-1]
    # keep hidden runs next to the ends (they are flagged, not cut)
    while i0 > 0 and st[i0 - 1] < 0: i0 -= 1
    while i1 < len(st) - 1 and st[i1 + 1] < 0: i1 += 1
    n = len(st) - 1; a, b = m['a'], m['b']
    na = a + (b - a) * i0 / n; nb = a + (b - a) * i1 / n
    m2 = _mark('stripe', na, nb, L, td, bar, low, colour, part=m['part'], lower=lower, grid=m['grid'])
    m2['trimmed'] = [round(float(np.linalg.norm(na - a)), 2), round(float(np.linalg.norm(nb - b)), 2)]
    return m2


def fit_stripes(poly, FP, td, fam_ang, d_ang=2.0, sp=(2., 6.)):
    """(angle, spacing, phase, grid offsets) explaining the stripe paint inside one part."""
    inner = poly.buffer(-.35)
    if inner.is_empty: return None
    ys, xs = np.nonzero(FP)
    if not len(xs): return None
    g = td.to_ground(np.c_[xs, ys].astype(float))
    from shapely import contains_xy
    g = g[contains_xy(inner, g[:, 0], g[:, 1])]
    if len(g) < 20: return None
    best = None
    for ang in np.arange(fam_ang - d_ang, fam_ang + d_ang + 1e-9, .25):
        d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]); n = np.array([-d[1], d[0]])
        o = g @ n; lo, hi = o.min() - 1, o.max() + 1; bins = .05
        h, _ = np.histogram(o, bins=np.arange(lo, hi + bins, bins))
        h = np.convolve(h, [.25, .5, .25], 'same').astype(float)
        sharp = (h ** 2).sum() / max(h.sum(), 1) ** 2
        if best is None or sharp > best[0]: best = (sharp, ang, n, lo, h)
    _, ang, n, lo, h = best
    cs = np.r_[0, np.cumsum(h)]; N = len(h); bins = .05
    pc = np.asarray(poly.exterior.coords) @ n; plo, phi = pc.min(), pc.max()
    win = 3          # +-0.15 ft window around each grid line
    bestc = None
    for s in np.arange(sp[0], sp[1] + 1e-9, .02):
        ph = np.arange(0, s, .02)[:, None]                                   # all phases at once
        k = np.arange(int(np.floor((plo - s) / s)) - 1, int(np.ceil(phi / s)) + 2)[None, :]
        pos = ph + k * s; inside = (pos >= plo) & (pos <= phi)
        idx = np.rint((pos - lo) / bins).astype(int)
        a = np.clip(idx - win, 0, N); b = np.clip(idx + win + 1, 0, N); w = np.where(inside, cs[b] - cs[a], 0)
        cov = w.sum(axis=1); wmax = np.maximum(w.max(axis=1, keepdims=True), 1)
        nz = ((w > .08 * wmax) & inside).sum(axis=1); empty = inside.sum(axis=1) - nz
        score = cov - .3 * (cov / np.maximum(nz, 1)) * empty
        i = int(np.argmax(score))
        if bestc is None or score[i] > bestc[0]: bestc = (float(score[i]), float(s), float(ph[i, 0]), pos[i][inside[i]])
    _, s, phase, pos = bestc
    # refine each grid line onto its own paint peak (within a quarter spacing), keeping the even grid where unsure
    offs = []
    for p in pos:
        i = int(round((p - lo) / bins)); r = int(round(s / 4 / bins))
        a, b = max(0, i - r), min(N, i + r + 1)
        if b > a and h[a:b].max() > .15 * h.max():
            j = a + int(np.argmax(h[a:b])); w = h[max(0, j - 2):j + 3]; x = np.arange(max(0, j - 2), max(0, j - 2) + len(w))
            offs.append(lo + (float((w * x).sum() / max(w.sum(), 1e-9))) * bins)
        else:
            offs.append(float(p))
    return float(ang), float(s), float(phase), offs
