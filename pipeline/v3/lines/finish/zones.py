"""Wedges, striped zones, arrows and symbols, measured from the photo where it sees them.

Order for every zone: (1) corners tied to a row follow that row's measured line ends; (2) a
zone with paint of its own in view slides as a whole onto that paint (local alignment), one
with none follows the lines measured around it; (3) each straight outline edge slides onto its
own painted edge and the corners are re-cut where the edges meet; (4) where the photo shows
clear paint of the zone's colour running on past the traced outline, the outline grows to
cover it ("photo only"); (5) stripe angle, spacing and position are read from the photo in the
zone's own ground frame, every stripe at its measured place, and every piece of a zone that the
divider splits gets its own stripes. Nothing is matched to a stock wedge shape.
"""
import cv2 as cv
import numpy as np
from scipy.signal import find_peaks
from shapely.geometry import LineString, Polygon

from ..loop import rules
from ..loop.site import tf
from . import marks as mk
from .evidence import FOUND, measure, scales

ALIGN_REACH = .022        # whole-zone search radius, as a share of the photo width
EDGE_REACH_FT = 3.5       # one outline edge may slide this far onto its paint
MIN_EDGE_FT = 2.5         # shorter edges (points along an arc) are not slid one by one


def soft(sc, colour):
    """0..1 paint indicator for one paint colour, from the photo's own pavement statistics (cached).

    Also leaves `<colour>_hard` in the cache: pixels that are surely that paint. Yellow and white are
    only trusted in clear view (pale car edges sit in the band around vehicles); blue is rare enough on
    a lot to be trusted in shadow too.
    """
    key = colour if colour in ('blue', 'yellow') else 'white'
    if key not in sc.cache:
        if 'paint_z' not in sc.cache:
            k = max(7, int(round(sc.w * .0028)) | 1); el = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k)); zs = {}
            for c in ('light', 'yellow', 'blue'):
                t = cv.morphologyEx(sc.ev.ch[c], cv.MORPH_TOPHAT, el); v = t[sc.ev.open]
                med = float(np.median(v)) if len(v) else 0.; mad = max(float(np.median(np.abs(v - med))) * 1.4826, .15) if len(v) else 1.
                zs[c] = (t - med) / mad
            sc.cache['paint_z'] = zs
        zs = sc.cache['paint_z']
        if key == 'blue': zz = zs['blue']; hard = (zz > 4.) & (sc.vis > 0)
        elif key == 'yellow': zz = np.maximum(zs['yellow'], np.minimum(zs['light'], zs['yellow'] + 2.5)); hard = (zs['yellow'] > 3.5) & (zs['blue'] < 2.) & (sc.vis == 2)
        else: zz = zs['light']; hard = (zz > 4.5) & (zs['yellow'] < 3.5) & (zs['blue'] < 3.) & (sc.vis == 2)
        ind = np.clip((zz - 2.5) / 4., 0, 1).astype(np.float32); ind[sc.vis == 0] = 0
        sc.cache[key] = cv.GaussianBlur(ind, (0, 0), max(1., sc.w / 3500))
        # paint is a stroke: whatever is wider than a few stripe widths (a concrete pad, a pale patch) is not paint
        r = int(sc.w * .002) + 2; el = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        fat = cv.dilate(cv.morphologyEx(hard.astype(np.uint8), cv.MORPH_OPEN, el), el) > 0
        sc.cache[key + '_hard'] = hard & ~fat & ~sc.thin      # and the rim of a wire is not paint either
    return sc.cache[key]


def fill_indicator(sc):
    """0..1 indicator for filled paint (arrows, symbols): lighter or yellower than the pavement around, at the size of a mark."""
    if 'fill' not in sc.cache:
        f = max(1, sc.w // 1320); small = lambda a: cv.resize(a, (sc.w // f, sc.h // f), interpolation=cv.INTER_AREA)
        k = max(15, int(sc.w / f * .02) | 1); out = None
        for c in ('light', 'yellow'):
            a = small(sc.ev.ch[c]); u8 = cv.normalize(a, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
            scale_ = (a.max() - a.min()) / 255.
            d = a - cv.medianBlur(u8, k).astype(np.float32) * scale_ - a.min()
            v = d[small(sc.ev.open.astype(np.float32)) > .9]
            mad = max(float(np.median(np.abs(v - np.median(v)))) * 1.4826, .2) if len(v) else 1.
            z = (d - (float(np.median(v)) if len(v) else 0.)) / mad
            out = z if out is None else np.maximum(out, z)
        ind = np.clip((out - 2.) / 4., 0, 1).astype(np.float32)
        ind = cv.resize(ind, (sc.w, sc.h), interpolation=cv.INTER_LINEAR); ind[sc.vis == 0] = 0
        sc.cache['fill'] = ind
    return sc.cache['fill']


def displacement(sc, p, radius=None, k=8):
    """How far the measured lines around photo point p moved from where the overhead map put them."""
    if not sc.moved: return np.zeros(2)
    if sc.moved_arr is None or len(sc.moved_arr[0]) != len(sc.moved):
        sc.moved_arr = (np.array([a for a, _ in sc.moved]), np.array([b for _, b in sc.moved]))
    pos, dv = sc.moved_arr; d = np.linalg.norm(pos - p, axis=1); radius = radius or .08 * sc.w
    near = np.argsort(d)[:k]; near = near[d[near] < radius]
    return np.median(dv[near], axis=0) if len(near) >= 3 else np.zeros(2)


def _lookup(img, q):
    qi = np.rint(q).astype(int); h, w = img.shape[:2]
    ok = (qi[:, 0] >= 0) & (qi[:, 1] >= 0) & (qi[:, 0] < w) & (qi[:, 1] < h)
    out = np.zeros(len(q), np.float32); out[ok] = img[qi[ok, 1], qi[ok, 0]]
    return out, ok


def align_shift(sc, pts, indicator, reach, step=3, min_seen=24, outside_cost=.6):
    """Best whole-mark shift (dx, dy) putting sample points `pts` on the indicator; None when there is too little in view."""
    seen0, ok0 = _lookup(sc.ev.weight, pts)
    if (seen0 > .25).sum() < min_seen: return None
    def score(t):
        q = pts + t; v, ok = _lookup(indicator, q); see, _ = _lookup(sc.ev.weight, q); lot, _ = _lookup(sc.lotf, q)
        s = see > .25
        if s.sum() < min_seen: return -1.
        return float(v[s].mean()) - outside_cost * float((lot < .5).mean())
    base = score(np.zeros(2)); best = (base, np.zeros(2))
    grid = np.arange(-reach, reach + 1, step)
    for dx in grid:
        for dy in grid:
            if dx * dx + dy * dy > reach * reach: continue
            s = score(np.array([dx, dy], float)) - .04 * np.hypot(dx, dy) / reach
            if s > best[0]: best = (s, np.array([dx, dy], float))
    c = best[1].copy()
    for dx in range(-step, step + 1):
        for dy in range(-step, step + 1):
            t = c + [dx, dy]; s = score(t) - .04 * np.linalg.norm(t) / reach
            if s > best[0]: best = (s, t)
    return dict(shift=best[1], score=round(best[0], 3), base=round(base, 3))


def tie_corners(sc, z):
    """Corners tied to a row follow that row: a line end goes to the measured end, a point on the divider or a rail
    carries the row's own offset. Returns how many corners moved."""
    ties = z.get('ties'); g = z.get('row')
    if g is None or g not in sc.state.model['rows']: return 0
    m = sc.state.model['rows'][g]; hm = mk.row_matrix(sc.state, g); trend, used = sc.row_trend.get(g, (None, 0))
    ring = np.array(z['outline'], float); moved = 0
    uv_ring = rules.to_row(m, z['ft'])
    for k in range(len(ring)):
        t = ties[k] if ties else None
        if t and 'index' in t:
            i, s = t['index'], t['side']
            cand = [sc.by_id.get(f'{g}/s{i}{x}') for x in (('a', 'b') if s == '0' else (s,))]
            cand = [c for c in cand if c is not None and not c.get('dropped')]
            if cand:
                ln = max(cand, key=lambda c: bool(c.get('visible')))
                ring[k] = np.asarray(ln['ends'])[0 if s == '0' else 1]; moved += 1; continue
        if used:      # on the divider or a rail, or free: the row's own offset at that place
            i = (uv_ring[k][0] - m['u0']) / m['pitch']
            ring[k] = tf(hm, [[uv_ring[k][0] + float(trend(i)), uv_ring[k][1]]])[0]
    z['outline'] = ring
    return moved


def slide_edges(sc, z, hm):
    """Each straight edge onto its own painted edge; corners re-cut where neighbouring edges meet. Unpainted edges
    (curb, pad or building limits) are never slid onto paint."""
    ring = np.array(z['outline'], float); n = len(ring); inv = np.linalg.inv(hm)
    ft = tf(inv, ring); lines = [None] * n; found = 0; tried = 0
    flags = mk.carry_flags(mk.flag_edges(z), ring)
    for k in range(n):
        if flags is not None and not flags[k]: continue
        a, b = ring[k], ring[(k + 1) % n]; fa, fb = ft[k], ft[(k + 1) % n]
        if np.linalg.norm(fb - fa) < MIN_EDGE_FT or np.linalg.norm(b - a) < 14: continue
        al, ac = scales(hm, fa, fb)
        r = measure(sc.ev, a, b, along=al, across=ac, reach_ft=EDGE_REACH_FT, ext_ft=(0., 0.), tilt_deg=5., bias=1.2)
        tried += 1
        if r['status'] != 'found' or r['clear'] < .2: continue
        d = (b - a) / np.linalg.norm(b - a); nrm = np.array([-d[1], d[0]])
        lines[k] = (a + nrm * r['offset_px'][0], b + nrm * r['offset_px'][1]); found += 1
    if not found:
        return dict(edges=tried, slid=0)
    def cross(l1, l2):
        (p, q), (r_, s) = l1, l2; d1 = q - p; d2 = s - r_; den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-6 * (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-9): return None
        if abs(den) / (np.linalg.norm(d1) * np.linalg.norm(d2)) < .2: return None      # nearly parallel: no clean corner
        t = ((r_[0] - p[0]) * d2[1] - (r_[1] - p[1]) * d2[0]) / den
        return p + t * d1
    new = ring.copy()
    for k in range(n):
        prev, cur = lines[k - 1], lines[k]
        if prev is None and cur is None: continue
        l1 = prev or (ring[k - 1], ring[k]); l2 = cur or (ring[k], ring[(k + 1) % n])
        c = cross(l1, l2)
        if c is None:      # project the old corner onto the one found line
            p, q = cur or prev; d = (q - p) / max(np.linalg.norm(q - p), 1e-9); c = p + d * ((ring[k] - p) @ d)
        limit = .6 * min(np.linalg.norm(ring[k] - ring[k - 1]), np.linalg.norm(ring[(k + 1) % n] - ring[k])) + 6
        if np.linalg.norm(c - ring[k]) <= limit: new[k] = c
    z['outline'] = new
    return dict(edges=tried, slid=found)


def grow(sc, z, hm, others):
    """Extend the outline over same-colour paint the photo shows running on past it (clear view only)."""
    ring = np.array(z['outline'], float); soft(sc, z['color'])
    hard = sc.cache[(z['color'] if z['color'] in ('blue', 'yellow') else 'white') + '_hard']
    lo = np.floor(ring.min(axis=0)).astype(int); hi = np.ceil(ring.max(axis=0)).astype(int)
    size = hi - lo; pad = int(max(40, 1.3 * size.max()))
    x0, y0 = np.maximum(lo - pad, 0); x1, y1 = np.minimum(hi + pad, [sc.w, sc.h])
    if x1 - x0 < 8 or y1 - y0 < 8: return None
    win = (slice(y0, y1), slice(x0, x1)); off = np.array([x0, y0])
    zone = np.zeros((y1 - y0, x1 - x0), np.uint8); cv.fillPoly(zone, [np.rint(ring - off).astype(np.int32)], 1)
    if zone.sum() < 50: return None
    ft = tf(np.linalg.inv(hm), ring); c_ft = ft.mean(axis=0)
    ppf = float(np.sqrt(abs(np.linalg.det(np.array([tf(hm, [c_ft + [1, 0]])[0] - tf(hm, [c_ft])[0], tf(hm, [c_ft + [0, 1]])[0] - tf(hm, [c_ft])[0]])))))
    sp = (z.get('stripe') or {}).get('spacing') or 3.
    reach = int(np.clip(.9 * sp * ppf, 5, 60))
    paint = hard[win] & ~others[win]
    el = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    region = zone.copy()
    for _ in range(8):      # which paint belongs: strokes within a stripe gap of the zone, then of each other
        add = paint & (cv.dilate(region, el) > 0) & (region == 0)
        if add.sum() < 12: break
        region |= cv.dilate(add.astype(np.uint8), el) & (cv.dilate(region, el))
    claimed = paint & (region > 0) & (zone == 0)
    if claimed.sum() < 60: return None
    # the grown zone keeps a clean outline: the hull of the old zone and its strokes where the zone is a convex shape,
    # else the ground the strokes enclose (closing joins strokes without fattening them), simplified
    cs, _ = cv.findContours(zone, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE); zc = max(cs, key=cv.contourArea)
    convex = cv.contourArea(zc) / max(cv.contourArea(cv.convexHull(zc)), 1.) > .85
    if convex:
        ys, xs = np.nonzero(claimed); pts = np.vstack([zc[:, 0], np.c_[xs, ys]]).astype(np.int32)
        region = np.zeros_like(zone); cv.fillPoly(region, [cv.convexHull(pts)], 1)
    else:
        region = cv.morphologyEx(zone | claimed.astype(np.uint8), cv.MORPH_CLOSE, el)
    region[~sc.lot[win]] = zone[~sc.lot[win]]
    n, lab = cv.connectedComponents(region)
    lab_zone = np.bincount(lab[zone > 0]).argmax() if (zone > 0).any() else 0
    region = (lab == lab_zone).astype(np.uint8) if lab_zone else zone
    added = int(region.sum()) - int(zone.sum())
    new_paint = int((paint & (region > 0) & (zone == 0)).sum())
    own = float((hard[win] & (zone > 0)).sum()) / float(zone.sum())      # how painted the traced zone itself is
    cap = 2.5 if z['color'] == 'blue' else .6
    cs, _ = cv.findContours(region, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv.contourArea)
    spindly = cv.contourArea(c) / max(cv.contourArea(cv.convexHull(c)), 1.) < .6      # a shape that follows cracks, not a zone
    if added < .08 * zone.sum() or added > cap * zone.sum() or new_paint < 60 or new_paint / max(added, 1) < .35 * own or spindly:
        return None
    poly = cv.approxPolyDP(c, max(1.5, (.3 if convex else .6) * ppf), True)[:, 0].astype(float) + off
    if len(poly) < 3: return None
    z['outline'] = poly; z['extended'] = dict(added_px=added, paint_px=new_paint, share=round(added / float(zone.sum()), 2))
    return z['extended']


def stripes_from_photo(sc, hm, ring_px, colour, dir0, sp0):
    """Stripe direction (unit vector in feet), spacing and every stripe's own offset, read in the zone's ground frame."""
    inv = np.linalg.inv(hm); ring = tf(inv, ring_px)
    if not np.isfinite(ring).all(): return None
    c = ring.mean(axis=0)
    ppf = float(np.sqrt(abs(np.linalg.det(np.array([tf(hm, [c + [1, 0]])[0] - tf(hm, [c])[0], tf(hm, [c + [0, 1]])[0] - tf(hm, [c])[0]])))))
    r = float(np.clip(ppf, 3., 10.))
    lo = ring.min(axis=0) - 2; hi = ring.max(axis=0) + 2; size = np.ceil((hi - lo) * r).astype(int)
    if size.min() < 12 or size.max() > 1600: return None
    to_patch = np.array([[r, 0, -lo[0] * r], [0, -r, hi[1] * r], [0, 0, 1.]])
    warp = lambda a: cv.warpPerspective(a, to_patch @ inv, tuple(int(v) for v in size), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    seen = warp(sc.ev.weight) > .25
    mask = np.zeros((size[1], size[0]), np.uint8); cv.fillPoly(mask, [np.rint(tf(to_patch, ring)).astype(np.int32)], 1)
    mask = cv.erode(mask, np.ones((3, 3), np.uint8)) > 0
    use = mask & seen
    if use.sum() < 150 or use.sum() < .25 * mask.sum(): return None
    chans = ('blue', 'light') if colour == 'blue' else ('light', 'yellow')
    band = None
    for cname in chans:
        a = warp(sc.ev.ch[cname]); b = cv.GaussianBlur(a, (0, 0), max(.8, .15 * r)) - cv.GaussianBlur(a, (0, 0), max(2., .9 * r))
        v = b[use]; s = max(float(np.median(np.abs(v - np.median(v)))) * 1.4826, 1e-3); b = (b - np.median(v)) / s
        band = b if band is None else np.maximum(band, b)
    ys, xs = np.nonzero(use); val = band[ys, xs]; x_ft = xs / r + lo[0]; y_ft = hi[1] - ys / r
    def profile(theta):
        nrm = np.array([-np.sin(theta), np.cos(theta)]); t = (x_ft - c[0]) * nrm[0] + (y_ft - c[1]) * nrm[1]
        step = .5 / r * 2; bins = np.floor((t - t.min()) / step).astype(int); nb = bins.max() + 1
        cnt = np.bincount(bins, minlength=nb); tot = np.bincount(bins, weights=val, minlength=nb)
        ok = cnt >= max(4, .15 * np.median(cnt[cnt > 0]))
        p = np.where(ok, tot / np.maximum(cnt, 1), np.nan)
        return p, ok, t.min(), step
    best = None
    base = np.arctan2(dir0[1], dir0[0]) if dir0 is not None else None
    cands = np.radians(np.arange(0, 180, 3.)) if base is None else base + np.radians(np.arange(-24, 24.1, 3.))
    def strength(p, ok):
        q = p[ok]
        return float(np.nanstd(q)) if len(q) >= 6 else 0.
    for th in cands:
        p, ok, t0, step = profile(th); s = strength(p, ok)
        if best is None or s > best[0]: best = (s, th)
    if base is not None:      # the overhead may be wrong about the direction: a clearly stronger pattern at another angle wins
        wide = max(((strength(*profile(th)[:2]), th) for th in np.radians(np.arange(0, 180, 6.))), key=lambda v: v[0])
        if wide[0] > 1.35 * best[0]: best = wide
    for th in best[1] + np.radians([-2, -1, 1, 2]):
        p, ok, t0, step = profile(th); s = strength(p, ok)
        if s > best[0]: best = (s, th)
    if best[0] < .55: return None
    th = best[1]; p, ok, t0, step = profile(th)
    q = np.where(ok, p, np.nanmin(p[ok]) if ok.any() else 0.); q = np.convolve(q, np.ones(3) / 3, mode='same')
    guess = sp0 or 3.
    peaks, props = find_peaks(q, distance=max(2, int(.45 * guess / step)), prominence=.8)
    if len(peaks) < 2: return None
    offs = t0 + (peaks + .5) * step; gaps = np.diff(offs); sp = float(np.median(gaps))
    if not 1. <= sp <= 8.: return None
    return dict(dir=np.array([np.cos(th), np.sin(th)]), spacing=sp, offsets=offs, origin=c, strength=round(best[0], 2), found=int(len(peaks)),
                angle_changed_deg=None if base is None else round(float(np.degrees((th - base + np.pi / 2) % np.pi - np.pi / 2)), 1))


def stripe_lines(poly_ft, st):
    """Stripe segments (feet) for one piece: the measured stripes, carried on at the measured spacing where none was seen."""
    d = st['dir']; nrm = np.array([-d[1], d[0]]); c = st['origin']; r = np.asarray(poly_ft.exterior.coords)
    span = (r - c) @ nrm; reach = np.abs((r - c) @ d).max() + 1
    offs = sorted(float(o) for o in st.get('offsets', []) if span.min() < o < span.max()); sp = st['spacing']
    if not offs:
        ph = st.get('phase', sp / 2); offs = list(np.arange(np.floor(span.min() / sp) * sp + ph % sp, span.max(), sp))
    else:
        filled = [offs[0]]
        for o in offs[1:]:      # a gap of two or more spacings between measured stripes: the hidden ones go in evenly
            k = int(round((o - filled[-1]) / sp))
            if k >= 2: filled += list(np.linspace(filled[-1], o, k + 1)[1:-1])
            filled.append(o)
        offs = filled
        while offs[0] - sp > span.min() + .3 * sp: offs.insert(0, offs[0] - sp)
        while offs[-1] + sp < span.max() - .3 * sp: offs.append(offs[-1] + sp)
    out = []
    for o in offs:
        if not span.min() < o < span.max(): continue
        seg = LineString([c + nrm * o - d * reach, c + nrm * o + d * reach]).intersection(poly_ft)
        for g in getattr(seg, 'geoms', [seg]):
            if g.geom_type == 'LineString' and g.length > .8: out.append(np.asarray(g.coords))
    return out


def build_pieces(sc, z, hm):
    """Pieces of the outline (a self-crossing outline and a wedge the divider runs through both give two), each striped on its own."""
    flag_edges = mk.flag_edges(z)      # read before the pieces are replaced
    ring_px = np.array(z['outline'], float); inv = np.linalg.inv(hm); ring = tf(inv, ring_px)
    parts = rules.pieces(ring, 3.)
    g = z.get('row'); div = sc.by_id.get(f'{g}/divider') if g else None
    if div is not None and not div.get('dropped') and len(parts) == 1:
        cut = mk.split(parts[0], tf(inv, div['ends']))
        if len(cut) > 1: parts = sorted(cut, key=lambda p: -p.area)
    st0 = z.get('stripe') or {}
    out = []; rep = []
    for poly in parts:
        pr = np.asarray(poly.exterior.coords)[:-1]
        got = stripes_from_photo(sc, hm, tf(hm, pr), z['color'], st0.get('dir'), st0.get('spacing'))
        if got is None:
            d = st0.get('dir')
            if d is None:
                e = np.roll(pr, -1, axis=0) - pr; e = e[np.argmax(np.linalg.norm(e, axis=1))]; t = np.arctan2(e[1], e[0]) + np.pi / 4
                d = np.array([np.cos(t), np.sin(t)])
            d = np.asarray(d, float) / np.linalg.norm(d); sp = st0.get('spacing') or 2.5
            got = dict(dir=d, spacing=sp, offsets=[], origin=np.asarray(poly.centroid.coords[0]), phase=st0.get('phase') or sp / 2, source='aerial')
        else:
            got['source'] = 'photo'
        segs = stripe_lines(poly, got)
        fl = mk.carry_flags(flag_edges, tf(hm, pr))
        out.append(dict(outline=tf(hm, pr), stripes=[tf(hm, s) for s in segs], stripe_source=got['source'], **({'painted': fl} if fl else {}),
                        stripe_spacing_ft=round(float(got['spacing']), 2), stripes_measured=int(got.get('found', 0)),
                        stripe_angle_deg=round(float(np.degrees(np.arctan2(got['dir'][1], got['dir'][0])) % 180), 1)))
        rep.append(dict(source=got['source'], spacing=round(float(got['spacing']), 2), measured=int(got.get('found', 0)), stripes=len(segs)))
    z['pieces'] = out
    return rep


def fit_zones(sc):
    """All wedges and striped zones. Returns a per-zone report."""
    report = {}
    wedges = [m for m in sc.marks if m['kind'] == 'wedge']
    # paint that belongs to something else: other zones and every row line (never absorbed when a zone grows)
    taken = np.zeros((sc.h, sc.w), np.uint8); wline = max(3, int(sc.w / 700))
    for m in sc.marks:
        if m['kind'] == 'line' and not m.get('dropped'):
            e = np.rint(np.asarray(m['ends'])).astype(np.int32)
            if np.isfinite(m['ends']).all(): cv.line(taken, tuple(int(v) for v in e[0]), tuple(int(v) for v in e[1]), 1, 2 * wline + 1)
    for z in wedges:
        g = z.get('row'); hm = mk.group_matrix(sc.state, z['group']); rep = dict(type=z['type'], row=g)
        z['_expected'] = np.array(z['outline'], float)
        rep['tied'] = tie_corners(sc, z)
        if not g:      # no row to follow: the lines measured around it say where the map is off
            d = displacement(sc, np.asarray(z['outline']).mean(axis=0)); z['outline'] = np.asarray(z['outline']) + d; rep['follows_px'] = [round(float(v), 1) for v in d]
        pts, _ = mk.sample(dict(z, pieces=[dict(outline=z['outline'], stripes=[s + (np.asarray(z['outline']).mean(axis=0) - z['_expected'].mean(axis=0)) for p in z.get('pieces', []) for s in p.get('stripes', [])])]), 3.)
        seen = float((_lookup(sc.ev.weight, pts)[0] > .25).mean()) if len(pts) else 0.
        rep['in_view'] = round(seen, 2); z['visible'] = bool(seen >= .5); z['evidence'] = 'aerial'
        if len(pts) and seen >= .15:
            reach = int(ALIGN_REACH * sc.w * (1. if not g else .35))      # a wedge on a row is already where the row is
            al = align_shift(sc, pts, soft(sc, z['color']), reach)
            if al and al['score'] >= max(.18, al['base'] + .06):
                z['outline'] = np.asarray(z['outline']) + al['shift']; rep['aligned'] = dict(px=[float(v) for v in al['shift']], score=[al['base'], al['score']])
                z['evidence'] = 'photo'
            elif al and al['base'] >= .3:
                z['evidence'] = 'photo'
            rep['paint_score'] = None if not al else al['score']
        if seen >= .15:
            rep['edges'] = slide_edges(sc, z, hm)
            if rep['edges']['slid']: z['evidence'] = 'photo'
        report[z['id']] = rep
    # growth looks at paint no other mark claims, so every zone's final outline is drawn first
    for z in wedges:
        r = np.rint(np.asarray(z['outline'])).astype(np.int32)
        if np.isfinite(z['outline']).all(): z['_mask_ring'] = r
    for m in sc.marks:      # arrows and symbols are somebody else's paint too
        if m['kind'] in ('arrow', 'symbol', 'mark') and 'outline' in m and np.isfinite(m['outline']).all() and len(m['outline']) >= 3:
            r = np.rint(np.asarray(m['outline'])).astype(np.int32); cv.fillPoly(taken, [r], 1); cv.polylines(taken, [r], True, 1, 6 * wline)
    for z in wedges:
        if '_mask_ring' not in z or report[z['id']]['in_view'] < .15: continue
        others = taken.copy()
        for o in wedges:
            if o is not z and '_mask_ring' in o: cv.fillPoly(others, [o['_mask_ring']], 1)
        others = cv.dilate(others, np.ones((2 * wline + 1, 2 * wline + 1), np.uint8)) > 0
        hm = mk.group_matrix(sc.state, z['group'])
        ext = grow(sc, z, hm, others)
        if ext:
            report[z['id']]['extended'] = ext; z['evidence'] = 'photo_only' if z['evidence'] == 'aerial' else z['evidence']
    for z in wedges:
        hm = mk.group_matrix(sc.state, z['group'])
        try:
            report[z['id']]['stripes'] = build_pieces(sc, z, hm)
        except Exception as exc:      # one odd outline must not stop the lot
            report[z['id']]['stripes_error'] = f'{type(exc).__name__}: {exc}'
        if any(p.get('stripe_source') == 'photo' for p in z.get('pieces', [])): z['evidence'] = 'photo' if z['evidence'] == 'aerial' else z['evidence']
        r = report[z['id']]
        if r['in_view'] >= .75 and z['evidence'] == 'aerial' and (r.get('paint_score') or 0.) < .12 and not r.get('edges', {}).get('slid'):
            z['dropped'] = 'clear view, no paint'; z['evidence'] = 'photo'      # the photo sees this ground and shows no zone on it
        sc.log(f"zone {z['id']} ({z['type']}, {z['color']}): {r['in_view']:.0%} in view, evidence {z['evidence']}"
               + (f", slid {r['edges']['slid']}/{r['edges']['edges']} edges" if 'edges' in r else '')
               + (f", moved {r['aligned']['px']} px" if 'aligned' in r else '')
               + (f", grew {r['extended']['share']:.0%} over photo-only paint" if 'extended' in r else '')
               + f", pieces {[(s['source'], s['stripes']) for s in r.get('stripes', [])]}")
    return report


def fit_marks(sc):
    """Arrows, symbols and other filled or stroked marks: onto their own paint where it is in view, else with the lines around them."""
    report = {}
    fill = fill_indicator(sc); reach = int(ALIGN_REACH * sc.w * .7)
    for m in sc.marks:
        if m['kind'] not in ('arrow', 'symbol', 'mark'): continue
        key = 'outline' if 'outline' in m else 'path'
        pts = np.array(m[key], float); m['_expected'] = pts.copy()
        d = displacement(sc, pts.mean(axis=0)); pts = pts + d; rep = dict(follows_px=[round(float(v), 1) for v in d])
        m['evidence'] = 'aerial'
        if key == 'outline' and len(pts) >= 3:
            poly = np.zeros((0, 2))
            lo = np.floor(pts.min(axis=0)).astype(int); hi = np.ceil(pts.max(axis=0)).astype(int)
            xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1, 2), np.arange(lo[1], hi[1] + 1, 2))
            grid = np.c_[xs.ravel(), ys.ravel()].astype(float)
            inside = np.array([cv.pointPolygonTest(pts.astype(np.float32), (float(x), float(y)), False) >= 0 for x, y in grid]) if len(grid) else np.zeros(0, bool)
            inner = grid[inside]
            if len(inner) >= 12:
                seen = float((_lookup(sc.ev.weight, inner)[0] > .25).mean()); rep['in_view'] = round(seen, 2); m['visible'] = bool(seen >= .5)
                al = align_shift(sc, inner, fill, reach, step=3, min_seen=10) if seen >= .4 else None
                if al and al['score'] >= max(.3, al['base'] + .08):
                    pts = pts + al['shift']; m['evidence'] = 'photo'; rep['aligned'] = dict(px=[float(v) for v in al['shift']], score=[al['base'], al['score']])
                elif al and al['base'] >= .45:
                    m['evidence'] = 'photo'
                elif al and seen >= .7 and al['score'] < .2:
                    m['dropped'] = 'clear view, no paint'; m['evidence'] = 'photo'
                rep['paint_score'] = None if not al else al['score']
        else:
            seen = float((_lookup(sc.ev.weight, pts)[0] > .25).mean()); m['visible'] = bool(seen >= .5)
        m[key] = pts; report[m['id']] = rep
    done = sum(1 for r in report.values() if 'aligned' in r); gone = sum(1 for m in sc.marks if m['kind'] in ('arrow', 'symbol', 'mark') and m.get('dropped'))
    sc.log(f'arrows and symbols: {len(report)} marks, {done} moved onto their own paint, {gone} dropped (clear view, no paint)')
    return report
