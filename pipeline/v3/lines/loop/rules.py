"""Shape rules: regular rows and wedges rebuilt from the row, never copied from a trace.

Everything is computed in overhead feet (x east, y north). A row has its own frame: `u`
runs along the divider, `v` across it. Stall line i crosses the divider at u0 + i*pitch and
its outer end at depth v sits at u + k*v (k = cot of the stall angle, one per half so a
herringbone row is the same rule with two slopes; k = 0 is a 90 degree stall). Each half
has its own first and last line, because one half often carries an extra stall.

Row nodes are the places paint can meet: for every lattice index the outer end on rail a,
the divider crossing, and the outer end on rail b. Wedge rule: every wedge corner is a row
node, or a point on the divider or a rail; only zones that follow a curb keep free corners.
An edge between two nodes of one index is a stall line, an edge along the divider or a rail
is that line, and anything else is the row's end edge. The divider end, the stall-line end
and the wedge corner are therefore one shared point by construction, and move together.

A zone outline is the painted line only. The tracer marks each outline edge painted or not
(`edges`); an edge that only follows a curb, pad, island or building is a limit of the zone
and is never drawn, while its stripes still fill the whole outline. A zone with no row is
type 'free': its corners are free vertices in overhead feet (`FRAME`), so the photo's corner
snap and stripe tuning reach it the same way they reach a row wedge.
"""
import re

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

ROW_TYPES = ('band', 'end_triangle', 'small_v', 'access_aisle')
UNEVEN_FT = .5      # lattice misfit above which a row keeps its traced spacing (trace noise on an even row is about 0.2 ft)
FREE_TYPES = ('curb_zone', 'island')
MARK_TYPES = ('crosswalk', 'stop_bar', 'arrow', 'ada_symbol')
LARGEST_PIECE_ONLY = False      # the RE-054 stripe rule; set only to redraw an earlier run exactly (`loop --replay`)
FRAME = dict(o=np.zeros(2), u=np.array([1., 0.]), n=np.array([0., 1.]), pitch=9.)      # a free zone's own frame: overhead feet
# a trace note with one of these word stems means the outline was guessed: the zone goes to the point rebuild
REBUILD_NOTE = re.compile(r'\b(?:mask|hid|approx|unclear|interpolat|obscur|cover)\w*', re.I)


def _ft(to_feet, pts):
    p = np.asarray(pts, float).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(to_feet, float).T
    return q[:, :2] / q[:, 2:3]


def fit_row(row, to_feet):
    """Regular lattice from traced stall lines. Returns the row model or raises ValueError."""
    lines = [_ft(to_feet, s) for s in row.get('stall_lines', []) if len(s) == 2]
    if len(lines) < 2:
        raise ValueError('fewer than two stall lines')
    lines = np.array(lines)
    if row.get('divider') and len(row['divider']) == 2:
        d = _ft(to_feet, row['divider'])
    else:  # no divider traced: the line through the stall-line midpoints
        mid = lines.mean(axis=1); c = mid.mean(axis=0)
        ax = np.linalg.svd(mid - c)[2][0]; t = (mid - c) @ ax
        d = np.array([c + ax * t.min(), c + ax * t.max()])
    o = d[0]; u = d[1] - d[0]; length = np.linalg.norm(u)
    if length < 1:
        raise ValueError('degenerate divider')
    u /= length; n = np.array([-u[1], u[0]])
    uv = np.stack([(lines - o) @ u, (lines - o) @ n], axis=-1)          # (m,2,[u,v])
    flip = uv[:, 0, 1] > uv[:, 1, 1]
    uv[flip] = uv[flip][:, ::-1]
    dv = uv[:, 1, 1] - uv[:, 0, 1]
    ok = np.abs(dv) > 1.
    if ok.sum() < 2:
        raise ValueError('stall lines run along the divider')
    uv = uv[ok]; dv = dv[ok]
    k_line = (uv[:, 1, 0] - uv[:, 0, 0]) / dv
    cross = uv[:, 0, 0] - k_line * uv[:, 0, 1]                           # u at v = 0
    side = np.where(uv[:, 0, 1] > -1., 1, np.where(uv[:, 1, 1] < 1., -1, 0))  # half-lines of a herringbone
    order = np.argsort(cross); uv, k_line, cross, side = uv[order], k_line[order], cross[order], side[order]
    # spacing from one family of lines: the half-lines of a herringbone double every crossing, so take one side of the
    # divider, the one with more lines (a single row whose end lines overshoot the divider is still one family)
    ref = cross[side >= 0] if (side >= 0).sum() >= (side <= 0).sum() else cross[side <= 0]
    gaps = np.diff(np.unique(np.round(ref, 2)))
    gaps = gaps[gaps > 3.]
    if not len(gaps):
        raise ValueError('no stall spacing')
    pitch = float(np.median(gaps))
    idx = np.rint((cross - cross.min()) / pitch).astype(int)
    a = np.c_[np.ones(len(idx)), idx]
    (u0, pitch), *_ = np.linalg.lstsq(a, cross, rcond=None)
    resid = float(np.sqrt(np.mean((a @ [u0, pitch] - cross) ** 2)))
    du = None
    if resid > UNEVEN_FT:
        # Uneven row (access aisles, wide accessible stalls, a restriped end): the lines keep their traced order and
        # spacing. Each line gets the next index, or skips indices over a gap of several stalls, and carries its
        # offset from the even lattice. Two lines closer than a walkway are not stall spacing: no row is drawn.
        fam = np.unique(np.round(ref, 2)); fam = np.r_[fam[:1], fam[1:][np.diff(fam) > .5]]; step = np.diff(fam)
        if len(step) and step.min() < .4 * pitch:
            raise ValueError(f'stall lines are not stall-spaced (two lines {step.min():.1f} ft apart on a {pitch:.1f} ft spacing)')
        fidx = np.r_[0, np.cumsum(np.maximum(1, np.rint(step / pitch)))].astype(int)
        idx = fidx[np.abs(fam[None] - cross[:, None]).argmin(axis=1)]
        a = np.c_[np.ones(len(idx)), idx]
        (u0, pitch), *_ = np.linalg.lstsq(a, cross, rcond=None)
        du = {str(int(i)): float(cross[idx == i].mean() - (u0 + i * pitch)) for i in np.unique(idx)}
    ka = float(np.median(k_line[side >= 0])) if (side >= 0).any() else float(np.median(k_line))
    kb = float(np.median(k_line[side <= 0])) if (side <= 0).any() else ka
    top = uv[:, 1, 1]; bot = -uv[:, 0, 1]
    wa = float(np.median(top[top > 2.])) if (top > 2.).any() else 0.
    wb = float(np.median(bot[bot > 2.])) if (bot > 2.).any() else 0.
    kind = row.get('kind') or ('double' if min(wa, wb) > 4 else 'single')
    if kind == 'single':  # one side only: drop the stub on the closed side
        if wa >= wb: wb = 0.
        else: wa = 0.
    # index range of each half (gaps inside a half are filled: the lattice is regular)
    has_a = (top > 2.) & (wa > 0); has_b = (bot > 2.) & (wb > 0)
    ia = [int(idx[has_a].min()), int(idx[has_a].max())] if has_a.any() else None
    ib = [int(idx[has_b].min()), int(idx[has_b].max())] if has_b.any() else None
    return dict(id=row['id'], kind=kind, o=o, u=u, n=n, u0=float(u0), pitch=float(pitch), ia=ia, ib=ib,
                ka=ka, kb=kb, wa=wa, wb=wb, color=row.get('color', 'white'), lattice_rms_ft=resid,
                traced_lines=int(len(lines)), stall_angle_deg=float(np.degrees(np.arctan2(1, ka))),
                **({'du': du} if du else {}))


def line_u(m, i):
    """Where stall line i crosses the divider: the even lattice, plus the traced offset on an uneven row."""
    u = m['u0'] + i * m['pitch']
    du = m.get('du')
    if not du: return u
    k = sorted(du, key=int)       # between traced lines the offset is interpolated; past the ends it continues evenly
    return u + float(np.interp(i, [int(x) for x in k], [du[x] for x in k]))


def span(m):
    """(first, last) lattice index over both halves."""
    r = [x for x in (m['ia'], m['ib']) if x]
    return min(x[0] for x in r), max(x[1] for x in r)


def count(m):
    lo, hi = span(m); return hi - lo + 1


def node(m, i, s):
    """Row node of lattice index i: s = 'a' rail end, '0' divider crossing, 'b' rail end."""
    ui = line_u(m, i)
    p = [ui + m['ka'] * m['wa'], m['wa']] if s == 'a' else [ui - m['kb'] * m['wb'], -m['wb']] if s == 'b' else [ui, 0.]
    d = m.get('shift', {}).get(f'{i}{s}')      # a node snapped to its painted corner: every line that ends here follows
    return [p[0] + d[0], p[1] + d[1]] if d else p


def pt(m, uv):
    uv = np.asarray(uv, float).reshape(-1, 2)
    return m['o'] + uv[:, :1] * m['u'] + uv[:, 1:] * m['n']


def to_row(m, p):
    p = np.asarray(p, float).reshape(-1, 2) - m['o']
    return np.c_[p @ m['u'], p @ m['n']]


def stall_uv(m, i):
    """One stall line: only the halves that exist at this index."""
    pts = []
    if m['ib'] and m['ib'][0] <= i <= m['ib'][1]: pts.append(node(m, i, 'b'))
    pts.append(node(m, i, '0'))
    if m['ia'] and m['ia'][0] <= i <= m['ia'][1]: pts.append(node(m, i, 'a'))
    return np.array(pts)


def _side(m, s):
    return (m['wa'], m['ka']) if s == 'a' else (-m['wb'], m['kb'])


def slot(m, sides, ua, ub):
    """Striped parallelogram between two stall-line directions crossing the divider at ua, ub."""
    lo, hi = min(ua, ub), max(ua, ub)
    ring = []
    if 'b' in sides and m['wb'] > 0:
        v, k = _side(m, 'b'); ring += [[hi, 0.], [hi + k * v, v], [lo + k * v, v], [lo, 0.]]
    else:
        ring += [[hi, 0.], [lo, 0.]]
    if 'a' in sides and m['wa'] > 0:
        v, k = _side(m, 'a'); ring += [[lo + k * v, v], [hi + k * v, v]]
    return np.array(ring)


def aisle(m, uv):
    """Access-aisle rule: a striped slot between two stall-line directions of its row.

    Every traced corner lies on a line parallel to the stall lines; where those lines cross the divider
    gives the slot's two edges. An edge within a foot of a lattice line is that stall line.
    """
    uv = np.asarray(uv, float).reshape(-1, 2)
    sides = ('a' if m['wa'] > 0 and (uv[:, 1] > .3 * m['wa']).any() else '') + \
            ('b' if m['wb'] > 0 and (uv[:, 1] < -.3 * m['wb']).any() else '')
    if not sides: return None
    cross = uv[:, 0] - np.where(uv[:, 1] >= 0, m['ka'], m['kb']) * uv[:, 1]
    mid = (cross.min() + cross.max()) / 2; edges = []
    for part in (cross[cross < mid], cross[cross >= mid]):
        if not len(part): return None
        x = float(part.mean()); on = min((line_u(m, i) for i in range(span(m)[0] - 1, span(m)[1] + 2)), key=lambda u: abs(u - x))
        edges.append(float(on) if abs(on - x) <= min(.12 * m['pitch'], 1.) else x)
    if not 3. <= edges[1] - edges[0] <= 20.: return None      # an aisle is a walkway or a van space wide, in feet
    return dict(sides=sides, ua=edges[0], ub=edges[1])


def _arc(pts, step):
    """Points of one circular arc through the first and last of `pts` (those two are not returned)."""
    x, y = pts[:, 0], pts[:, 1]
    sol, *_ = np.linalg.lstsq(np.c_[2 * x, 2 * y, np.ones(len(pts))], x * x + y * y, rcond=None)
    c = sol[:2]; r2 = sol[2] + c @ c
    chord = np.linalg.norm(pts[-1] - pts[0])
    if not np.isfinite(r2) or r2 <= 0 or np.sqrt(r2) > 40 * max(chord, 1.):
        return pts[1:-1]                                   # as good as straight: nothing to bend
    ang = np.unwrap(np.arctan2(y - c[1], x - c[0])); r0 = np.linalg.norm(pts[0] - c); r1 = np.linalg.norm(pts[-1] - c)
    n = max(len(pts) - 2, int(np.ceil(abs(ang[-1] - ang[0]) * np.sqrt(r2) / step)) - 1)
    t = np.linspace(0., 1., n + 2)[1:-1]; a = ang[0] + (ang[-1] - ang[0]) * t; r = r0 + (r1 - r0) * t
    return np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a)]


def arcs(points, fixed=None, min_turn=4., max_turn=55., step=1.5):
    """Curb rule for a closed outline traced as many short edges.

    A sharp turn (or a corner tied to a row) is a corner. Between two corners the outline is one straight
    edge when it barely turns, one circular arc through both corners when it keeps turning the same way,
    and is left as traced when it wiggles. Returns (points, index of the traced corner or -1 for arc points).
    """
    p = np.asarray(points, float).reshape(-1, 2); n = len(p); idx = np.arange(n)
    if n < 5: return p, idx
    a = p - np.roll(p, 1, axis=0); b = np.roll(p, -1, axis=0) - p
    turn = np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1)))
    corner = np.abs(turn) > max_turn
    if fixed is not None: corner |= np.asarray(fixed, bool)
    if not corner.any(): corner[int(np.argmax(np.abs(turn)))] = True       # a closed loop still needs a start
    k0 = int(np.argmax(corner))
    p, turn, corner, idx = (np.roll(v, -k0, axis=0) for v in (p, turn, corner, idx))
    out, src = [], []; i = 0
    while i < n:
        out.append(p[i]); src.append(int(idx[i])); j = i + 1
        while j < n and not corner[j]: j += 1
        run = np.arange(i + 1, j)
        if len(run):
            big = turn[run][np.abs(turn[run]) >= min_turn]
            if len(big) >= 2 and (np.sign(big) == np.sign(big[0])).all():
                bent = _arc(np.vstack([p[i], p[run], p[j % n]]), step)
                out += list(bent); src += [-1] * len(bent)
            elif len(big):
                out += list(p[run]); src += [int(k) for k in idx[run]]
        i = j
    return np.array(out), np.array(src)


def half_wedge(m, s, end):
    """Triangle between the last stall line, the square end edge and the rail/divider."""
    i = span(m)[0 if end == 'start' else 1]
    sg = -1. if end == 'start' else 1.
    ue = line_u(m, i); v, k = _side(m, s)
    if v == 0:
        return None
    tip = ue + k * v
    if sg * k * v > 0:   # outer end leans outward: closes against the divider extension
        return np.array([[ue, 0.], [tip, v], [tip, 0.]])
    return np.array([[ue, 0.], [tip, v], [ue, v]])   # leans inward: closes against the rail


def end_triangle(m, end, extra=0.):
    """Both halves: the full last stall line, a square end edge and one rail. Divider splits it."""
    i = span(m)[0 if end == 'start' else 1]
    sg = -1. if end == 'start' else 1.
    ue = line_u(m, i)
    if min(m['wa'], m['wb']) <= 0:
        return None, None
    ta = ue + m['ka'] * m['wa']; tb = ue - m['kb'] * m['wb']
    out = sg * max(sg * ta, sg * tb, sg * ue) + sg * extra
    ring = [[tb, -m['wb']], [ue, 0.], [ta, m['wa']]]
    if abs(out - ta) > .05: ring.append([out, m['wa']])
    if abs(out - tb) > .05: ring.append([out, -m['wb']])
    elif abs(out - ta) <= .05: return None, None
    return np.array(ring), np.array([[ue, 0.], [out, 0.]])


def construct(m, typ, params):
    """Rule shape of one wedge on the row as it is now: (ring_uv, extra_lines_uv)."""
    if typ == 'small_v':
        return half_wedge(m, params['side'], params['end']), []
    if typ == 'end_triangle':
        ring, div = end_triangle(m, params['end'], params.get('extra', 0.))
        return ring, [div] if div is not None else []
    if typ == 'band':
        i = span(m)[0 if params['end'] == 'start' else 1]
        sg = -1. if params['end'] == 'start' else 1.
        ue = line_u(m, i)
        return slot(m, params['sides'], ue, ue + sg * params['depth']), []
    if typ == 'access_aisle':
        return slot(m, params['sides'], params['ua'], params['ub']), []
    if typ == 'snapped':
        return snapped_ring(m, params['verts']), [np.array(e) for e in divider_reach(m, params['verts'])]
    if typ == 'free':
        return snapped_ring(m, params['verts']), []
    raise ValueError(typ)


def _iou(a, b):
    try:
        pa, pb = Polygon(a).buffer(0), Polygon(b).buffer(0)
        un = pa.union(pb).area
        return pa.intersection(pb).area / un if un > 0 else 0.
    except Exception:
        return 0.


def snap(m, traced_uv, node_tol=.42, line_tol=3.5):
    """Tie every traced corner to the row: a node, a point on the divider/rail, or free."""
    verts = []
    lo, hi = span(m)
    for u, v in traced_uv:
        best = None
        for i in range(lo - 4, hi + 5):
            for s in ('a', '0', 'b'):
                if (s == 'a' and m['wa'] <= 0) or (s == 'b' and m['wb'] <= 0): continue
                d = float(np.hypot(*(np.array(node(m, i, s)) - [u, v])))
                if best is None or d < best[0]: best = (d, i, s)
        if best and best[0] <= node_tol * m['pitch']:
            verts.append(dict(kind='node', i=best[1], s=best[2])); continue
        lines = [('0', 0.)] + ([('a', m['wa'])] if m['wa'] > 0 else []) + ([('b', -m['wb'])] if m['wb'] > 0 else [])
        s, lv = min(lines, key=lambda t: abs(t[1] - v))
        if abs(lv - v) <= line_tol:
            verts.append(dict(kind='line', s=s, u=float(u)))
        else:
            verts.append(dict(kind='free', uv=[float(u), float(v)]))
    # drop repeated corners
    out = [verts[0]]
    for q in verts[1:]:
        if q != out[-1]: out.append(q)
    if len(out) > 1 and out[0] == out[-1]: out.pop()
    return out


def snapped_ring(m, verts):
    ring = []
    for q in verts:
        if q['kind'] == 'node': ring.append(node(m, q['i'], q['s']))
        elif q['kind'] == 'line': ring.append([q['u'], {'0': 0., 'a': m['wa'], 'b': -m['wb']}[q['s']]])
        else: ring.append(q['uv'])
    return np.array(ring, float) if len(ring) >= 3 else None


def divider_reach(m, verts):
    """The divider runs on to any wedge corner that sits on it beyond the last stall line."""
    lo, hi = span(m); a = line_u(m, lo); b = line_u(m, hi)
    us = [line_u(m, q['i']) for q in verts if q['kind'] == 'node' and q['s'] == '0'] + \
         [q['u'] for q in verts if q['kind'] == 'line' and q['s'] == '0']
    out = []
    if m['kind'] == 'double' and us:
        if min(us) < a - .1: out.append([[min(us), 0.], [a, 0.]])
        if max(us) > b + .1: out.append([[b, 0.], [max(us), 0.]])
    return out


def alternatives(m, end):
    """Canonical rule shapes for a row end, for the fixer's change-of-type move."""
    out = []
    for s in ('a', 'b'):
        ring = half_wedge(m, s, end)
        if ring is not None: out.append(('small_v', dict(end=end, side=s)))
    for extra in (0., m['pitch']):
        if end_triangle(m, end, extra)[0] is not None: out.append(('end_triangle', dict(end=end, extra=extra)))
    sides = ('a' if m['wa'] > 0 else '') + ('b' if m['wb'] > 0 else '')
    out.append(('band', dict(end=end, sides=sides, depth=m['pitch'])))
    out.append(('band', dict(end=end, sides=sides, depth=2 * m['pitch'])))
    return out


def nearest_row(rows, traced):
    def gap(r):
        uv = to_row(r, traced); lo, hi = span(r)
        a = line_u(r, lo) - 25; b = line_u(r, hi) + 25
        du = np.maximum(0, np.maximum(a - uv[:, 0], uv[:, 0] - b)); dv = np.maximum(0, np.abs(uv[:, 1]) - max(r['wa'], r['wb']) - 4)
        return float(np.hypot(du, dv).mean())
    best = min(rows.values(), key=gap, default=None)
    return best if best is not None and gap(best) < 12 else None


def needs_point_rebuild(zone):
    """The word of a trace note that says the outline was guessed (masked, hidden, approximate, ...), or None."""
    notes = [zone.get(k) for k in ('note', 'notes')]
    text = ' '.join(x if isinstance(x, str) else ' '.join(map(str, x)) for x in notes if x and isinstance(x, (str, list)))
    hit = REBUILD_NOTE.search(text)
    return hit.group(0).lower() if hit else None


def flag_rebuild(z, reason=None, replace=None):
    """Send zone `z` to the point rebuild for `reason`; an earlier reason starting with `replace` is dropped first."""
    old = [r for r in (z.get('rebuild_reason') or '').split('; ') if r and not (replace and r.startswith(replace))]
    reasons = old + ([reason] if reason and reason not in old else [])
    if reasons: z['rebuild'], z['rebuild_reason'] = 'points', '; '.join(reasons)
    else: z.pop('rebuild', None); z.pop('rebuild_reason', None)
    return z


def edge_list(zone, n):
    """The tracer's per-edge list for an n-corner outline (edge k: corner k -> k+1), or None when not given.
    A missing or unreadable entry counts as painted."""
    given = zone.get('edges')
    if not isinstance(given, list) or not given: return None
    out = []
    for k in range(n):
        e = given[k] if k < len(given) else None
        p = e.get('painted') if isinstance(e, dict) else e
        out.append(dict(painted=not (p is False or str(p).strip().lower() in ('false', 'no', '0')),
                        against=e.get('against') if isinstance(e, dict) else None))
    return out


def edge_paint(ring, traced, painted):
    """Painted flag of each edge of a rebuilt ring: that of the traced edge its middle half lies along."""
    a = np.asarray(traced, float); ab = np.roll(a, -1, axis=0) - a; ll = np.maximum((ab * ab).sum(axis=1), 1e-12)
    r = np.asarray(ring, float); out = []
    for p, q in zip(r, np.roll(r, -1, axis=0)):
        s = p + np.array([.25, .5, .75])[:, None] * (q - p)
        w = np.clip(((s[:, None] - a) * ab).sum(-1) / ll, 0, 1)
        out.append(bool(painted[int(np.argmin(np.linalg.norm(s[:, None] - (a + w[..., None] * ab), axis=-1).sum(axis=0)))]))
    return out


def outline_flags(z, ring):
    """Painted flag of each edge of the ring drawn for zone `z` (edge k: corner k -> k+1); None when all are painted."""
    edges = z.get('edges')
    if ring is None or not edges or all(e['painted'] for e in edges): return None
    p = z.get('params'); f = None
    if p is None: f = z.get('painted')
    elif 'verts' in p and all('painted' in q for q in p['verts']): f = [q['painted'] for q in p['verts']]
    elif 'verts' not in p: f = p.get('painted')
    if f is None or len(f) != len(ring):        # rebuilt as another shape (the fixer's retype): match edges by position
        f = edge_paint(ring, z['traced'], [e['painted'] for e in edges])
    return None if all(f) else [bool(x) for x in f]


def painted_runs(ring, flags):
    """Open polylines of consecutive painted edges of a closed ring (edge k: corner k -> k+1)."""
    r = np.asarray(ring, float); n = len(r)
    if not any(flags): return []
    k0 = next(k for k in range(n) if not flags[k]); out, cur = [], None
    for j in range(1, n + 1):
        k = (k0 + j) % n
        if flags[k]:
            cur = (cur or [r[k]]) + [r[(k + 1) % n]]
        elif cur:
            out.append(np.array(cur)); cur = None
    return out + ([np.array(cur)] if cur else [])


def free_zone(traced):
    """A zone with no row: its curb-rule outline as free vertices in overhead feet (type 'free', frame `FRAME`)."""
    bent, src = arcs(traced)
    verts = [dict(kind='free', uv=[float(x), float(y)], **({} if k >= 0 else {'arc': True})) for k, (x, y) in zip(src, bent)]
    return dict(type='free', row=None, params=dict(verts=verts), ring=bent, iou=round(_iou(bent, traced), 3))


def zone_ring(model, z):
    """(ring, extra lines) of a zone in overhead feet as its parameters say now; ring None when it collapsed."""
    if z.get('params') is not None and z.get('row') in model['rows']:
        m = model['rows'][z['row']]; ring, extra = construct(m, z['type'], z['params'])
        return (None, []) if ring is None else (pt(m, ring), [pt(m, e) for e in extra])
    if z.get('type') == 'free' and z.get('params'):
        return snapped_ring(FRAME, z['params']['verts']), []
    return (np.asarray(z['ring'], float) if 'ring' in z else None), list(z.get('extra', []))


def build_zone(zone, rows, to_feet):
    """Rebuild one zone from the rules. Returns a dict with `ring` in feet or `undrawn` with a reason.

    The tracer's per-edge `edges` list rides along: each edge of the rebuilt ring carries the painted
    flag of the traced edge it follows (on the vertex that starts it, or in `painted`). A note saying
    the outline was masked, hidden or approximate sets `rebuild='points'`.
    """
    z = _build_zone(zone, rows, to_feet)
    why = needs_point_rebuild(zone)
    if why: flag_rebuild(z, f"trace note says '{why}'")
    if not (z.get('edges') and 'ring' in z) or all(e['painted'] for e in z['edges']): return z
    f = edge_paint(z['ring'], z['traced'], [e['painted'] for e in z['edges']])
    p = z.get('params')
    if p is None: z['painted'] = f
    elif 'verts' in p and len(p['verts']) == len(f):
        for q, x in zip(p['verts'], f): q['painted'] = x
    else: p['painted'] = f
    return z


def _build_zone(zone, rows, to_feet):
    typ = zone.get('type', 'unrecognised')
    out = dict(id=zone['id'], type=typ, declared=typ, row=zone.get('row'), color=zone.get('color', 'yellow'),
               extra=[], rule=None, params=None, **({'note': zone['note']} if zone.get('note') else {}))
    if not zone.get('outline') or len(zone['outline']) < 3:
        if typ in MARK_TYPES and zone.get('points') and len(zone['points']) >= 2:
            return dict(out, path=_ft(to_feet, zone['points']), rule='traced mark')
        return dict(out, undrawn='no outline')
    traced = _ft(to_feet, zone['outline'])
    out['traced'] = traced
    edges = edge_list(zone, len(traced))
    if edges:
        out['edges'] = edges
        if len(zone['edges']) != len(traced): out['edges_mismatch'] = [len(zone['edges']), len(traced)]
    ang = zone.get('stripe_angle_deg'); sp = zone.get('stripe_spacing_px')
    if ang is not None:
        t = np.radians(float(ang)); out['stripe_dir'] = np.array([np.cos(t), -np.sin(t)])
    ft_px = abs(np.asarray(to_feet)[0][0])
    out['stripe_spacing'] = float(np.clip(float(sp) * ft_px, 1., 6.)) if sp else None
    out['stripe_traced'] = dict(dir=out.get('stripe_dir'), spacing=out['stripe_spacing'])      # the photo tunes around these, every time
    if typ == 'unrecognised' or typ not in ROW_TYPES + FREE_TYPES + MARK_TYPES:
        return dict(out, undrawn='unrecognised marking: flagged, not drawn')
    if typ == 'island':      # a raised curb or planting is a landmark and a limit for the rows around it, never a painted line
        return dict(out, undrawn='island: a raised curb or planting, not paint')
    if typ in MARK_TYPES:
        return dict(out, ring=traced, rule='traced mark', stripes=False)
    m = rows.get(zone.get('row')) or nearest_row(rows, traced)
    if m is None:
        if typ in FREE_TYPES:
            return dict(out, shape=typ, **free_zone(traced), rule='curb outline: straight edges and fitted arcs (no row)')
        return dict(out, undrawn='row-end wedge with no row to join')
    if typ == 'access_aisle':
        params = aisle(m, to_row(m, traced))
        if params:
            ring = slot(m, params['sides'], params['ua'], params['ub']); score = _iou(ring, to_row(m, traced))
            if score >= .7:      # the trace must show a slot; a tapered or odd outline keeps its traced corners (below)
                end = 'start' if ring[:, 0].mean() < (line_u(m, span(m)[0]) + line_u(m, span(m)[1])) / 2 else 'end'
                return dict(out, shape='access_aisle', row=m['id'], params=params, ring=pt(m, ring), end=end, iou=round(score, 3),
                            rule='access aisle: slot between two stall-line directions of its row', alternatives=[])
    # tie corners as firmly as the trace allows: loosen only while the rule shape still matches it
    uv = to_row(m, traced); verts, score = None, -1.
    for tol in (.42, .3, .2, .1):
        v = snap(m, uv, node_tol=tol); ring = snapped_ring(m, v)
        sc = _iou(ring, uv) if ring is not None else 0.
        if sc > score + .08: verts, score = v, sc
        if score >= .7: break
    tied = sum(q['kind'] != 'free' for q in verts); nodes = sum(q['kind'] == 'node' for q in verts)
    if typ in ROW_TYPES and (len(verts) < 3 or tied < 2 or nodes < 1):
        return dict(out, undrawn=f'wedge does not join row {m["id"]}: {tied}/{len(verts)} corners on the row, {nodes} on a line end')
    if typ in FREE_TYPES and tied == 0:
        return dict(out, shape=typ, **free_zone(traced), rule='curb outline: straight edges and fitted arcs')
    if typ in FREE_TYPES:       # corners on the row stay tied to it; the loose part of the outline follows the curb rule
        bent, src = arcs(snapped_ring(m, verts), fixed=[q['kind'] != 'free' for q in verts])
        verts = [verts[k] if k >= 0 else dict(kind='free', uv=[float(x), float(y)], arc=True) for k, (x, y) in zip(src, bent)]
    ring = snapped_ring(m, verts)
    if ring is None or Polygon(ring).buffer(0).area < 6:
        return dict(out, undrawn='rule shape collapsed')
    end = zone.get('end') if zone.get('end') in ('start', 'end') else \
        ('start' if ring[:, 0].mean() < (line_u(m, span(m)[0]) + line_u(m, span(m)[1])) / 2 else 'end')
    return dict(out, type='snapped', shape=typ, row=m['id'], params=dict(verts=verts), ring=pt(m, ring), end=end,
                iou=round(_iou(ring, to_row(m, traced)), 3),
                rule=f'{typ}: {nodes} corners on line ends, {tied - nodes} on divider/rail, {len(verts) - tied} free',
                alternatives=alternatives(m, end))


def pieces(ring, min_area=0.):
    """Every simple piece of an outline, largest first. An outline that crosses itself (a wedge traced as
    two offset halves) has one piece per lobe; none of them is thrown away."""
    r = np.asarray(ring, float).reshape(-1, 2)
    if len(r) < 3 or not np.isfinite(r).all(): return []
    try:
        poly = Polygon(r)
        parts = [poly] if poly.is_valid else list(polygonize(unary_union(LineString(np.r_[r, r[:1]]))))
    except Exception:
        return []
    return sorted((p for p in parts if p.geom_type == 'Polygon' and p.area > min_area), key=lambda p: -p.area)


def stripes(z, m=None):
    """Parallel stripes at one angle and one spacing, stopped at the outline; every piece of the outline is striped."""
    if z.get('stripes') is False or 'ring' not in z:
        return []
    out = []
    for poly in pieces(z['ring'], 4.)[:1 if LARGEST_PIECE_ONLY else None]:
        out += _stripes(z, poly)
    return out


def _stripes(z, poly):
    d = z.get('stripe_dir')
    if d is None:
        # no traced angle: 45 degrees to the longest outline edge
        r = np.asarray(z['ring']); e = np.roll(r, -1, axis=0) - r; e = e[np.argmax(np.linalg.norm(e, axis=1))]
        t = np.arctan2(e[1], e[0]) + np.pi / 4; d = np.array([np.cos(t), np.sin(t)])
    d = np.asarray(d, float) / np.linalg.norm(d); nrm = np.array([-d[1], d[0]])
    sp = z.get('stripe_spacing') or 2.5
    c = np.asarray(z.get('stripe_origin', poly.centroid.coords[0])); r = np.asarray(poly.exterior.coords)
    span = (r - c) @ nrm; reach = np.abs((r - c) @ d).max() + 1
    out = []
    for off in np.arange(np.floor(span.min() / sp) * sp + z.get('stripe_phase', sp / 2) % sp - sp, span.max(), sp):
        if not span.min() < off < span.max(): continue
        seg = LineString([c + nrm * off - d * reach, c + nrm * off + d * reach]).intersection(poly)
        for g in getattr(seg, 'geoms', [seg]):
            if g.geom_type == 'LineString' and g.length > .8:
                out.append(np.asarray(g.coords))
    return out


def build(trace):
    """Trace -> model: fitted rows, rule-built zones and the list of drawable primitives."""
    tf = trace['overhead']['to_feet']
    rows, problems = {}, []
    for r in trace.get('rows', []):
        try:
            rows[r['id']] = fit_row(r, tf)
        except (ValueError, KeyError, TypeError) as exc:
            problems.append(dict(id=r.get('id'), kind='row', reason=str(exc)))
    zones = []
    for z in trace.get('zones', []):
        try:
            zones.append(build_zone(z, rows, tf))
        except Exception as exc:
            problems.append(dict(id=z.get('id'), kind='zone', reason=f'{type(exc).__name__}: {exc}'))
    return dict(rows=rows, zones=zones, problems=problems)


def primitives(model, drop=()):
    """Flat drawable list: dict(id, group, cls, pts(ft), closed, color)."""
    out = []
    for m in model['rows'].values():
        if m['id'] in drop: continue
        lo, hi = span(m)
        for i in range(lo, hi + 1):
            out.append(dict(id=f"{m['id']}/s{i}", group=m['id'], cls='stall', pts=pt(m, stall_uv(m, i)), closed=False, color=m['color']))
        if m['kind'] == 'double' and hi > lo:
            out.append(dict(id=f"{m['id']}/divider", group=m['id'], cls='divider', closed=False, color=m['color'],
                            pts=pt(m, [node(m, lo, '0'), node(m, hi, '0')])))
    for z in model['zones']:
        if z['id'] in drop or 'undrawn' in z: continue
        g = z.get('row') or z['id']
        if g in drop: continue
        if 'path' in z:
            out.append(dict(id=z['id'], group=g, cls='mark', pts=z['path'], closed=False, color=z['color'])); continue
        ring, extra = zone_ring(model, z)
        if ring is None:
            continue
        z = dict(z, ring=ring, extra=extra)
        cls = 'mark' if z['declared'] in MARK_TYPES else 'wedge'
        flags = outline_flags(z, ring)
        if flags is None:
            out.append(dict(id=z['id'], group=g, cls=cls, pts=np.asarray(ring), closed=True, color=z['color'], zone=z.get('shape', z['type'])))
        else:       # only the painted edges are lines; the first run carries the whole ring for area checks
            for k, run in enumerate(painted_runs(ring, flags)):
                out.append(dict(id=z['id'] if k == 0 else f"{z['id']}/e{k}", group=g, cls=cls, pts=run, closed=False, color=z['color'],
                                zone=z.get('shape', z['type']), **({'ring': np.asarray(ring)} if k == 0 else {})))
        for e in z.get('extra', []):
            out.append(dict(id=z['id'] + '/divider', group=g, cls='divider', pts=e, closed=False, color=z['color']))
        for k, s in enumerate(stripes(z)):
            out.append(dict(id=f"{z['id']}/h{k}", group=g, cls='stripe', pts=s, closed=False, color=z['color']))
    return out
