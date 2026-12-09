"""Marks: every drawn parking mark as its own record in photo pixels.

A mark is a plain dict, written to JSON as it is:

  line    ends [[x, y], [x, y]]; type stall | angled_stall | parallel_tick | divider | cap | edge
  wedge   outline [[x, y], ...] and pieces [{outline, stripes [[a, b], ...]}] (a wedge the divider
          splits has two pieces, each with its own stripes)
  arrow, symbol, mark   outline (closed) or path (open)

Every mark carries id, kind, type, group (its row or zone), colour, evidence (photo | aerial |
neighbours | photo_only) and a visible flag. Geometry in feet stays next to it (`ft`) so a later
step can measure lengths; nothing here knows any property.
"""
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

from ..loop import rules
from ..loop.site import tf

# overlay palette (BGR), the same one the loop's judge cards use
COLORS = dict(stall=(255, 255, 0), divider=(255, 0, 255), wedge=(0, 140, 255), stripe=(0, 200, 255), mark=(0, 255, 0))
LINE_TYPES = ('stall', 'angled_stall', 'parallel_tick', 'divider', 'cap', 'edge')
EVIDENCE = ('photo', 'aerial', 'neighbours', 'photo_only')


def jsonable(o):
    if isinstance(o, dict): return {str(k): jsonable(v) for k, v in o.items() if not str(k).startswith('_')}
    if isinstance(o, (list, tuple, set)): return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray): return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)): return round(float(o), 3)
    if isinstance(o, (np.integer, np.bool_)): return o.item()
    if isinstance(o, Path): return str(o)
    return o


pieces = rules.pieces


def split(poly, line):
    """Cut one polygon along an infinite line through two points; pieces under 4% of the whole stay joined."""
    a, b = np.asarray(line, float); d = b - a; n = np.linalg.norm(d)
    if n < 1e-9: return [poly]
    d /= n; r = np.asarray(poly.exterior.coords); reach = np.abs((r - a) @ d).max() + np.abs((r - a) @ [-d[1], d[0]]).max() + 1
    cut = LineString([a - d * reach, a + d * reach])
    try:
        parts = [p for p in polygonize(unary_union([poly.exterior, cut])) if poly.buffer(1e-6).contains(p.representative_point())]
    except Exception:
        return [poly]
    if len(parts) < 2 or min(p.area for p in parts) < .04 * poly.area: return [poly]
    return parts


def row_matrix(state, g):
    """Row frame (u along the divider, v across) -> photo pixels."""
    m = state.model['rows'][g]; d = state.delta.get(g, np.eye(3))
    frame = np.array([[m['u'][0], m['n'][0], m['o'][0]], [m['u'][1], m['n'][1], m['o'][1]], [0, 0, 1.]])
    return state.hg @ d @ frame


def group_matrix(state, g):
    """Overhead feet -> photo pixels for one group (the photo-wide map and the group's own delta)."""
    return state.hg @ state.delta.get(g, np.eye(3))


def line_type(m):
    """Stall rows by their own geometry: parallel-parking ticks are short lines far apart."""
    depth = max(m['wa'], m['wb'])
    if m['pitch'] > 1.5 * max(depth, 1.):
        return 'parallel_tick'
    return 'stall' if abs(m['stall_angle_deg'] - 90) < 8 else 'angled_stall'


def from_state(state, drop=()):
    """Marks of a placed layout, before anything is measured: every position comes from the overhead trace."""
    out = []
    rows = state.model['rows']
    for g, m in rows.items():
        if g in drop or g in state.drop: continue
        hm = row_matrix(state, g); lo, hi = rules.span(m); typ = line_type(m)
        for i in range(lo, hi + 1):
            for s, half in (('a', m['ia']), ('b', m['ib'])):
                if not half or not half[0] <= i <= half[1]: continue
                uv = np.array([rules.node(m, i, '0'), rules.node(m, i, s)], float)
                out.append(dict(id=f'{g}/s{i}{s}', kind='line', type=typ, group=g, row=g, index=i, side=s, color=m['color'],
                                ends=tf(hm, uv), uv=uv, evidence='aerial', visible=None))
        if m['kind'] == 'double' and hi > lo:
            uv = np.array([rules.node(m, lo, '0'), rules.node(m, hi, '0')], float)
            out.append(dict(id=f'{g}/divider', kind='line', type='divider', group=g, row=g, color=m['color'],
                            ends=tf(hm, uv), uv=uv, evidence='aerial', visible=None))
    for z in state.model['zones']:
        if z['id'] in drop or z['id'] in state.drop or 'undrawn' in z: continue
        g = z.get('row') if z.get('row') in rows else None
        gid = g or z['id']
        if gid in state.drop: continue
        hm = group_matrix(state, gid)
        declared = z['declared']
        if 'path' in z:
            ft = np.asarray(z['path'], float)
            out.append(dict(id=z['id'], kind='mark', type=declared, group=gid, row=g, color=z['color'], path=tf(hm, ft), ft=ft,
                            evidence='aerial', visible=None))
            continue
        ties = None; extra = z.get('extra', [])
        if z.get('params') is not None and g:
            m = rows[g]; ring_uv, extra_uv = rules.construct(m, z['type'], z['params'])
            if ring_uv is None: continue
            ring = rules.pt(m, ring_uv); extra = [rules.pt(m, e) for e in extra_uv]
            if z['type'] == 'snapped':
                ties = [dict(row=g, index=q['i'], side=q['s']) if q['kind'] == 'node' else
                        dict(row=g, on=q['s']) if q['kind'] == 'line' else None for q in z['params']['verts']]
        else:
            ring = np.asarray(z['ring'], float)
        painted = rules.outline_flags(z, ring)      # None: every edge painted; else edges along a curb/pad/building are not drawn
        if declared in rules.MARK_TYPES:
            kind = 'arrow' if declared == 'arrow' else 'symbol' if declared == 'ada_symbol' else 'mark'
            out.append(dict(id=z['id'], kind=kind, type=declared, group=gid, row=g, color=z['color'], outline=tf(hm, ring), ft=ring,
                            evidence='aerial', visible=None, **({'painted': painted} if painted else {})))
            continue
        zz = dict(z, ring=ring)
        mark = dict(id=z['id'], kind='wedge', type=z.get('shape', z['type']), group=gid, row=g, color=z['color'],
                    outline=tf(hm, ring), ft=ring, ties=ties, evidence='aerial', visible=None,
                    stripe=dict(dir=z.get('stripe_dir'), spacing=z.get('stripe_spacing'), phase=z.get('stripe_phase')),
                    pieces=[dict(outline=tf(hm, ring), stripes=[tf(hm, s) for s in rules.stripes(zz)], **({'painted': painted} if painted else {}))])
        out.append(mark)
        for k, e in enumerate(extra):
            e = np.asarray(e, float)
            out.append(dict(id=f"{z['id']}/divider{k}", kind='line', type='divider', group=gid, row=g, color=z['color'],
                            ends=tf(hm, e), ft=e, evidence='aerial', visible=None, of=z['id']))
    return out


# ---- geometry helpers --------------------------------------------------------
def segments(mark):
    """Every drawn stroke of a mark as (class, points, closed)."""
    k = mark['kind']
    if k == 'line':
        cls = 'divider' if mark['type'] == 'divider' else 'stall'
        return [(cls, np.asarray(mark['ends'], float), False)]
    if k == 'wedge':
        out = []
        for p in mark.get('pieces') or [dict(outline=mark['outline'], stripes=[])]:
            ring = np.asarray(p['outline'], float)
            if mark.get('open'):       # a planted error: one edge left undrawn
                out.append(('wedge', ring, False))
            elif p.get('painted') is not None and len(p['painted']) == len(ring):      # unpainted edges are limits, never lines
                out += [('wedge', r, False) for r in rules.painted_runs(ring, p['painted'])]
            else:
                out.append(('wedge', ring, True))
            out += [('stripe', np.asarray(s, float), False) for s in p.get('stripes', [])]
        return out
    if 'path' in mark:
        return [('mark', np.asarray(mark['path'], float), False)]
    ring = np.asarray(mark['outline'], float)
    if mark.get('painted') is not None and len(mark['painted']) == len(ring):
        return [('mark', r, False) for r in rules.painted_runs(ring, mark['painted'])]
    return [('mark', ring, True)]


def flag_edges(mark):
    """The painted/unpainted flags of a wedge as positioned edges [(a, b, painted)], kept on the mark once so that later
    rebuilds (stripes, slides, lot clips) can carry them over by position. [] when every edge is painted."""
    if '_flag_edges' in mark: return mark['_flag_edges']
    out = []
    for p in mark.get('pieces') or []:
        ring = np.asarray(p['outline'], float); fl = p.get('painted')
        if fl is None or len(fl) != len(ring): continue
        out += [(ring[k], ring[(k + 1) % len(ring)], bool(fl[k])) for k in range(len(ring))]
    if not out and mark.get('painted') is not None and mark.get('outline') is not None:
        ring = np.asarray(mark['outline'], float)
        if len(mark['painted']) == len(ring): out = [(ring[k], ring[(k + 1) % len(ring)], bool(mark['painted'][k])) for k in range(len(ring))]
    mark['_flag_edges'] = out if any(not f for _, _, f in out) else []
    return mark['_flag_edges']


def carry_flags(edges, ring, tol=None):
    """Flags for each edge of `ring` from the nearest flagged edge (midpoint to segment distance, similar direction).
    None when there is nothing to carry (every edge painted)."""
    if not edges: return None
    ring = np.asarray(ring, float); n = len(ring); out = []
    span = float(np.ptp(ring, axis=0).max()) if n else 1.; tol = tol if tol is not None else max(6., .15 * span)
    for k in range(n):
        a, b = ring[k], ring[(k + 1) % n]; m = (a + b) / 2; d = b - a; L = np.linalg.norm(d)
        best = None
        for p, q, f in edges:
            e = q - p; le = np.linalg.norm(e)
            if le < 1e-9 or L < 1e-9: continue
            t = np.clip((m - p) @ e / le ** 2, 0, 1); dist = np.linalg.norm(m - (p + t * e))
            if abs(d @ e) / (L * le) < .8: dist += tol      # a different direction is a worse match
            if best is None or dist < best[0]: best = (dist, f)
        out.append(True if best is None or best[0] > tol else best[1])
    return out


def points(mark):
    return np.vstack([p for _, p, _ in segments(mark)]) if segments(mark) else np.zeros((0, 2))


def centre(mark):
    p = points(mark); p = p[np.isfinite(p).all(axis=1)]
    return p.mean(axis=0) if len(p) else np.array([np.nan, np.nan])


def sample(mark, step=3.):
    """Points every `step` px along a mark's strokes, with the stroke class of each."""
    pts, cls = [], []
    for c, q, closed in segments(mark):
        if closed: q = np.r_[q, q[:1]]
        for a, b in zip(q, q[1:]):
            if not np.isfinite([a, b]).all(): continue
            n = max(2, int(np.linalg.norm(b - a) / step) + 1)
            pts.append(np.linspace(a, b, n)); cls += [c] * n
    return (np.vstack(pts), np.array(cls)) if pts else (np.zeros((0, 2)), np.zeros(0, str))


def draw(canvas, marks, offset=(0, 0), scale=1., width=2, colors=COLORS, alpha=None):
    """Antialiased overlay strokes. With `alpha` (a single-channel canvas) the coverage is drawn there too."""
    for mk in marks:
        for cls, q, closed in segments(mk):
            if not np.isfinite(q).all() or len(q) < 2: continue
            q = np.rint(((q - offset) * scale) * 8).astype(np.int32)
            if np.abs(q).max() > 2 ** 28: continue
            w = max(1, width - 1) if cls == 'stripe' else width
            cv.polylines(canvas, [q], closed, colors[cls], w, cv.LINE_AA, shift=3)
            if alpha is not None:
                cv.polylines(alpha, [q], closed, 255, w, cv.LINE_AA, shift=3)


def layer(marks, shape, allowed=None, width=None):
    """Transparent RGBA layer (BGRA order, as OpenCV writes PNG) of the drawn marks in the photo frame."""
    h, w = shape[:2]; width = width or max(2, round(w / 1320))
    rgb = np.zeros((h, w, 3), np.uint8); a = np.zeros((h, w), np.uint8)
    draw(rgb, marks, width=width, alpha=a)
    if allowed is not None: a[~allowed] = 0
    rgb[a == 0] = 0
    return np.dstack([rgb, a])


def composite(base, lay):
    """Layer over a backdrop; the caller's `allowed` mask already kept it off kept objects."""
    a = lay[..., 3:4].astype(np.float32) / 255
    return np.rint(base * (1 - a) + lay[..., :3] * a).astype(np.uint8)


def save(path, marks, **meta):
    kinds = {}
    for m in marks: kinds[m['kind']] = kinds.get(m['kind'], 0) + 1
    Path(path).write_text(json.dumps(jsonable(dict(meta, counts=kinds, marks=marks)), indent=1))


def load(path):
    data = json.loads(Path(path).read_text())
    for m in data['marks']:
        for k in ('ends', 'outline', 'path', 'ft', 'uv'):
            if m.get(k) is not None: m[k] = np.asarray(m[k], float)
        for p in m.get('pieces') or []:
            p['outline'] = np.asarray(p['outline'], float); p['stripes'] = [np.asarray(s, float) for s in p.get('stripes', [])]
    return data


def write_set(folder, name, marks, backdrop, allowed, **meta):
    """`<name>_lines.png` (RGBA layer), `<name>_marks.json` and `<name>_on_slab.jpg` in `folder`."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    lay = layer(marks, backdrop.shape, allowed)
    cv.imwrite(str(folder / f'{name}_lines.png'), lay, [cv.IMWRITE_PNG_COMPRESSION, 3])
    save(folder / f'{name}_marks.json', marks, size=[backdrop.shape[1], backdrop.shape[0]], **meta)
    out = composite(backdrop, lay)
    cv.imwrite(str(folder / f'{name}_on_slab.jpg'), out, [cv.IMWRITE_JPEG_QUALITY, 93])
    return lay, out
