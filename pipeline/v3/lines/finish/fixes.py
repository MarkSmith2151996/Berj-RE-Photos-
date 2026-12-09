"""Fine fixes on single marks, and the fixer that turns a reviewer's finding into one of them.

Every fix touches one thing: one end of one line, one corner or edge of one wedge, one line added
or removed, one line run out to the end of its paint, one zone's stripes re-spaced, one line or
one row nudged. The fixer never takes the reviewer's word alone where the photo can be read: in
clear view a change is kept only when the photo's paint agrees with it; where the ground is
hidden the reviewer's point is used, within bounds.
"""
import cv2 as cv
import numpy as np

from ..loop.site import tf
from . import marks as mk, zones
from .evidence import FAINT, FOUND, colour_of, measure, scales

PROBLEMS = ('off_paint', 'wrong_angle', 'too_long', 'too_short', 'missing_line', 'extra_line', 'zone_shape', 'zone_stripes',
            'missing_zone', 'extra_zone', 'on_object_or_outside', 'wrong_arrow', 'other')


def duplicate_of(sc, m, tol=None):
    """The live line that already covers most of line `m` (same direction, within a stripe width), or None."""
    e = np.asarray(m['ends'], float); length = np.linalg.norm(e[1] - e[0])
    if length < 4 or not np.isfinite(e).all(): return None
    d = (e[1] - e[0]) / length; tol = tol or max(3., sc.w * .0012)
    pts = e[0] + np.linspace(0, 1, max(6, int(length / 3)))[:, None] * (e[1] - e[0])
    for o in sc.marks:
        if o is m or o.get('dropped') or o['kind'] != 'line': continue
        f = np.asarray(o['ends'], float); lo = np.linalg.norm(f[1] - f[0])
        if lo < 4 or not np.isfinite(f).all(): continue
        do = (f[1] - f[0]) / lo
        if abs(d @ do) < .97: continue
        rel = pts - f[0]; along = rel @ do; across = np.abs(rel @ np.array([-do[1], do[0]]))
        if ((along >= -tol) & (along <= lo + tol) & (across <= tol)).mean() >= .6: return o
    return None


def colour_key(m):
    c = m.get('color_measured') or m.get('color')
    return c if c in ('blue', 'yellow') else 'white'


def on_paint(sc, m, half=2):
    """(share of the line's in-view length lying on paint of its colour, share of the line in view)."""
    a, b = np.asarray(m['ends'], float); n = max(6, int(np.linalg.norm(b - a) / 2)); t = (np.arange(n) + .5) / n
    pts = a + t[:, None] * (b - a); d = (b - a) / max(np.linalg.norm(b - a), 1e-9); nrm = np.array([-d[1], d[0]])
    ind = zones.soft(sc, colour_key(m)); best = np.zeros(n, np.float32)
    for k in range(-half, half + 1):
        v, _ = zones._lookup(ind, pts + nrm * k); best = np.maximum(best, v)
    see, _ = zones._lookup(sc.ev.weight, pts); s = see > .25
    return (float((best[s] > .3).mean()) if s.sum() >= 4 else None), float(s.mean())


def line_scales(sc, m):
    """(matrix, along px/ft, across px/ft) for a line mark, from its row when it has one, else the ground map."""
    hm = mk.row_matrix(sc.state, m['row']) if m.get('row') in sc.state.model['rows'] else sc.state.hg
    ft = tf(np.linalg.inv(hm), m['ends'])
    al, ac = scales(hm, ft[0], ft[1])
    return hm, al, ac


def remeasure(sc, m, reach_ft, ext_ft=(6., 6.), want=None, tilt=3.):
    hm, al, ac = line_scales(sc, m)
    return measure(sc.ev, m['ends'][0], m['ends'][1], along=al, across=ac, reach_ft=reach_ft, ext_ft=ext_ft, want=want, tilt_deg=tilt), al, ac


# ---- single fixes --------------------------------------------------------------
def move_end(m, which, to):
    """One end of one line goes to `to` (projected onto the line, so the line keeps its position and angle)."""
    a, b = np.asarray(m['ends'], float); d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    p = a + d * ((np.asarray(to, float) - a) @ d); e = [a, b]; e[which] = p
    if np.linalg.norm(e[1] - e[0]) < 4 or (e[1] - e[0]) @ d <= 0: return None
    m['ends'] = np.array(e); return dict(fix='move_end', id=m['id'], end=which, to=[round(float(v), 1) for v in p])


def extend_to_paint(sc, m, which=None):
    """Run a line out (or back) to where its paint ends, for one end or both; only ends in view change."""
    r, al, ac = remeasure(sc, m, reach_ft=.6, ext_ft=(10., 10.), tilt=1.5)
    if r['status'] not in ('found', 'faint'): return None
    a, b = np.asarray(m['ends'], float); e = np.asarray(r['ends'], float); new = [a.copy(), b.copy()]; did = []
    for k, hid in ((0, r['hidden_start']), (1, r['hidden_end'])):
        if which is not None and k != which: continue
        if hid or np.linalg.norm(e[k] - new[k]) < 1.5: continue
        new[k] = e[k]; did.append(k)
    if not did: return None
    m['ends'] = np.array(new); m['evidence'] = 'photo'; m['visible'] = True
    ee = list(m.get('end_evidence') or ['photo', 'photo'])
    for k in did: ee[k] = 'photo'
    m['end_evidence'] = ee
    return dict(fix='extend_to_paint', id=m['id'], ends=did)


def owner_map(sc):
    """Index image of which mark owns each pixel (0 none), to tell a line's own paint from a neighbour's."""
    out = np.zeros((sc.h, sc.w), np.float32); w = max(3, int(sc.w / 900)) * 2 + 1
    for i, m in enumerate(sc.marks):
        if m.get('dropped'): continue
        for cls, q, closed in mk.segments(m):
            if np.isfinite(q).all() and len(q) >= 2: cv.polylines(out, [np.rint(q).astype(np.int32)], closed, float(i + 1), w)
    return out


def snap_tips(sc, m, owner=None, reach_ft=1.5):
    """Each end the photo shows moves out to where its own paint really stops. (Ends are read on a smoothed
    profile, which leaves them a little short; here the last stretch is followed pixel by pixel.)"""
    if m['kind'] != 'line' or m.get('dropped') or m.get('evidence') != 'photo': return None
    e = np.array(m['ends'], float); length = np.linalg.norm(e[1] - e[0])
    if length < 8 or not np.isfinite(e).all(): return None
    hm, al, ac = line_scales(sc, m); d = (e[1] - e[0]) / length; nrm = np.array([-d[1], d[0]])
    ind = zones.soft(sc, colour_key(m)); idx = sc.marks.index(m) + 1 if owner is not None and m in sc.marks else -1; moved = []
    body = e[0] + np.linspace(.15, .85, max(8, int(length / 3)))[:, None] * (e[1] - e[0]); lv = np.zeros(len(body), np.float32)
    for off in (-1, 0, 1): lv = np.maximum(lv, zones._lookup(ind, body + nrm * off)[0])
    cut = max(.3, .55 * float(np.median(lv)))            # the paint's edge is where the (blurred) indicator falls to half the line's own level
    for k, out in ((0, -d), (1, d)):
        if (m.get('end_evidence') or ['photo', 'photo'])[k] != 'photo': continue
        n = int(round(reach_ft * al))
        if n < 2: continue
        pts = e[k] + out * np.arange(1, n + 1)[:, None]; v = np.zeros(n, np.float32)
        for off in (-1, 0, 1): v = np.maximum(v, zones._lookup(ind, pts + nrm * off)[0])
        ok = (v > cut) & (zones._lookup(sc.ev.weight, pts)[0] > .75) & sc.inside(pts)
        q = np.rint(pts).astype(int); inb = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < sc.w) & (q[:, 1] < sc.h)
        free = np.zeros(n, bool); free[inb] = sc.allowed[q[inb, 1], q[inb, 0]]; ok &= free
        if owner is not None:
            own = zones._lookup(owner, pts)[0]; ok &= (own == 0) | (own == idx)      # another mark's paint is not this line's tip
        last = 0; miss = 0
        for i in range(n):
            if ok[i]: last = i + 1; miss = 0
            else:
                miss += 1
                if miss >= 3: break
        if last >= 2 and last < n: e[k] = e[k] + out * last; moved.append(k)      # (still painted at the far end of the reach: not a tip, left to the line measure)
    if not moved: return None
    m['ends'] = e; m['length_ft'] = round(float(np.linalg.norm(e[1] - e[0]) / max(al, 1e-6)), 2)
    return dict(fix='snap_tips', id=m['id'], ends=moved)


def nudge_line(sc, m, reach_ft, want=None, pointed=False):
    """Move one line sideways onto the paint nearest its place (or nearest `want` px off it). With `pointed` (a reviewer
    pointed at the paint) a faint reading within a few pixels of the point is enough."""
    r, al, ac = remeasure(sc, m, reach_ft=reach_ft, want=want)
    near = pointed and want is not None and r['status'] == 'faint' and abs(float(np.mean(r['offset_px'])) - want) <= max(4., .8 * ac)
    if r['status'] != 'found' and not near: return None
    old = np.asarray(m['ends'], float); e = np.asarray(r['ends'], float)
    d = (old[1] - old[0]) / max(np.linalg.norm(old[1] - old[0]), 1e-9); nrm = np.array([-d[1], d[0]])
    off = float(np.mean(r['offset_px']))
    if abs(off) < 1.: return None
    new = np.array([e[0] if not r['hidden_start'] else old[0] + nrm * r['offset_px'][0], e[1] if not r['hidden_end'] else old[1] + nrm * r['offset_px'][1]])
    m['ends'] = new; m['evidence'] = 'photo'; m['visible'] = True
    col = colour_of(r.get('colour'), None)
    if col: m['color_measured'] = col
    return dict(fix='nudge_line', id=m['id'], px=round(off, 1), z=round(float(r['z']), 1))


def remove(m, reason):
    m['dropped'] = reason; return dict(fix='remove', id=m['id'], reason=reason)


def add_line(sc, like, through, pointed=False):
    """A new line parallel to `like` (the nearest line of the row pattern, drawn or not) through photo point `through`.
    Kept only where the photo shows it, or where the ground is hidden and it fills a gap in the row's spacing. With
    `pointed` (a reviewer pointed at paint there) a faint reading is enough; the line is as long as its paint."""
    src = np.asarray(like['_expected'] if like.get('dropped') and like.get('_expected') is not None else like['ends'], float)
    a, b = src; length = np.linalg.norm(b - a); d = (b - a) / max(length, 1e-9); nrm = np.array([-d[1], d[0]]); c = np.asarray(through, float)
    new = dict(like, id=f"{like.get('row') or 'X'}/add{len(sc.marks)}", ends=np.array([c - d * length / 2, c + d * length / 2]), added=True, index=None)
    for k in ('measure', 'dropped', 'faded', 'color_measured', '_expected', 'uv', 'stops_at', '_ext', '_side', '_follow'): new.pop(k, None)
    hm, al, ac = line_scales(sc, new)
    half = min(length / 2, 3.5 * al)                     # look at a short piece around the point, then follow the paint both ways
    new['ends'] = np.array([c - d * half, c + d * half]); ext = min(14., length / max(al, 1e-6))
    r = measure(sc.ev, new['ends'][0], new['ends'][1], along=al, across=ac, reach_ft=2.5, ext_ft=(ext, ext))
    if r['status'] == 'found' or (pointed and r['status'] == 'faint'):
        new['ends'] = np.asarray(r['ends'], float); new['evidence'] = 'photo'; new['visible'] = True; new['end_evidence'] = ['photo', 'photo']
        if r['status'] == 'faint': new['faded'] = True
        col = colour_of(r.get('colour'), None)
        if col: new['color_measured'] = col
        if any(o is not like and o['kind'] == 'line' and not o.get('dropped') and _dist(o['ends'], new['ends'].mean(axis=0)) < 4 for o in sc.marks):
            return None                                   # that paint already has its line
        if duplicate_of(sc, new) is not None: return None  # (a divider or a longer line that runs along it)
    elif r['status'] == 'hidden':
        new['ends'] = np.array([c - d * length / 2, c + d * length / 2])
        gaps = sorted(abs(float((np.asarray(o['ends'], float).mean(axis=0) - c) @ nrm)) for o in sc.live()
                      if o['kind'] == 'line' and o.get('row') == like.get('row') and o.get('side') == like.get('side') and o['type'] != 'divider')
        pitch_px = ac * sc.state.model['rows'][like['row']]['pitch'] if like.get('row') in sc.state.model['rows'] else None
        if not gaps or pitch_px is None or gaps[0] < .7 * pitch_px: return None      # no free place in the spacing
        new['evidence'] = 'neighbours'; new['visible'] = False; new['end_evidence'] = ['neighbours', 'neighbours']
    else:
        return None
    new['length_ft'] = round(float(np.linalg.norm(new['ends'][1] - new['ends'][0]) / max(al, 1e-6)), 2)
    sc.marks.append(new); sc.index()
    return dict(fix='add_line', id=new['id'], evidence=new['evidence'], z=r.get('z'), status=r['status'])


def add_free_line(sc, like, through):
    """A painted line at any angle through the point a reviewer gave: the bar across the end of a stall line (a T or L
    end), the edge of an outlined area. Every direction but the row's own is tried (that one `add_line` has
    tried already); the one with the strongest line wins and the line is as long as its paint."""
    src = np.asarray(like['_expected'] if like.get('dropped') and like.get('_expected') is not None else like['ends'], float)
    d0 = (src[1] - src[0]) / max(np.linalg.norm(src[1] - src[0]), 1e-9); c = np.asarray(through, float)
    hm, al, ac = line_scales(sc, like); ppf = float(np.sqrt(max(al * ac, 1e-6))); best = None
    for ang in np.arange(15., 180., 15.):
        t = np.deg2rad(ang); d = np.array([d0[0] * np.cos(t) - d0[1] * np.sin(t), d0[0] * np.sin(t) + d0[1] * np.cos(t)]); half = 2. * ppf
        r = measure(sc.ev, c - d * half, c + d * half, along=ppf, across=ppf, reach_ft=1.5, ext_ft=(10., 10.), tilt_deg=7.5, min_clear_ft=1.5)
        if r['status'] not in ('found', 'faint') or (best is not None and r['z'] <= best['z']): continue
        re = np.asarray(r['ends'], float); rl = np.linalg.norm(re[1] - re[0])
        if rl < 1.2 * ppf or abs(((re[1] - re[0]) / rl) @ d0) > .978: continue      # the row line itself, seen at a small tilt
        if duplicate_of(sc, dict(kind='line', ends=re)) is not None: continue        # a line that is drawn already
        best = r
    if best is None: return None
    ends = np.asarray(best['ends'], float); length = float(np.linalg.norm(ends[1] - ends[0]))
    if length < 1.2 * ppf: return None
    # angles and lengths are judged on the ground: seen from the side, a bar square to a stall line can lie only 20 degrees off it
    inv = np.linalg.inv(hm); g = tf(inv, ends); g0 = tf(inv, src); ok_g = np.isfinite(g).all() and np.isfinite(g0).all()
    if ok_g:
        dg = (g[1] - g[0]) / max(np.linalg.norm(g[1] - g[0]), 1e-9); d0g = (g0[1] - g0[0]) / max(np.linalg.norm(g0[1] - g0[0]), 1e-9)
        cos_g = abs(float(dg @ d0g)); length_ft = float(np.linalg.norm(g[1] - g[0]))
    else: cos_g = abs(float(((ends[1] - ends[0]) / length) @ d0)); length_ft = length / ppf
    across_row = cos_g < .5
    new = dict(id=f"{like.get('row') or 'X'}/add{len(sc.marks)}", kind='line', type='cap' if across_row and length_ft < 10 else 'edge', group=like.get('group'),
               row=like.get('row'), side=like.get('side'), index=None, color=like.get('color'), ends=ends, added=True, evidence='photo', visible=True,
               end_evidence=['photo', 'photo'], length_ft=round(length_ft, 2), sector=like.get('sector'))
    if best['status'] == 'faint': new['faded'] = True
    col = colour_of(best.get('colour'), None)
    if col: new['color_measured'] = col
    if duplicate_of(sc, new) is not None: return None
    sc.marks.append(new); sc.index()
    return dict(fix='add_line', id=new['id'], type=new['type'], evidence='photo', z=best.get('z'), status=best['status'])


def rebuild(sc, z):
    hm = mk.group_matrix(sc.state, z['group'])
    try: zones.build_pieces(sc, z, hm)
    except Exception: pass
    sc.clip_one(z)


def move_corner(sc, z, k, to, check=True):
    """One corner of one zone. In view the move is kept only if the outline's paint score does not drop."""
    ring = np.array(z['outline'], float); old = ring.copy(); before = outline_score(sc, z)
    ring[k] = np.asarray(to, float); z['outline'] = ring
    after = outline_score(sc, z)
    if check and before is not None and after is not None and after < before - .02:
        z['outline'] = old; return None
    rebuild(sc, z); return dict(fix='move_corner', id=z['id'], corner=int(k), to=[round(float(v), 1) for v in to], paint=[before, after])


def move_edge(sc, z, k, offset_px):
    """One edge of one zone, sideways by `offset_px` (its two corners move along their other edges' normals)."""
    ring = np.array(z['outline'], float); n = len(ring); a, b = ring[k], ring[(k + 1) % n]
    d = (b - a) / max(np.linalg.norm(b - a), 1e-9); nrm = np.array([-d[1], d[0]])
    ring[k] = a + nrm * offset_px; ring[(k + 1) % n] = b + nrm * offset_px; z['outline'] = ring
    rebuild(sc, z); return dict(fix='move_edge', id=z['id'], edge=int(k), px=round(float(offset_px), 1))


def outline_score(sc, z):
    """Share of the zone outline's in-view length that lies on paint of its colour."""
    ring = np.asarray(z['outline'], float); pts = []
    for k in range(len(ring)):
        a, b = ring[k], ring[(k + 1) % len(ring)]; n = max(2, int(np.linalg.norm(b - a) / 3)); t = (np.arange(n) + .5) / n
        pts.append(a + t[:, None] * (b - a))
    pts = np.concatenate(pts) if pts else np.zeros((0, 2))
    if not len(pts): return None
    ind = zones.soft(sc, colour_key(z)); best = np.zeros(len(pts), np.float32)
    for dx, dy in ((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)):
        v, _ = zones._lookup(ind, pts + [dx, dy]); best = np.maximum(best, v)
    see, _ = zones._lookup(sc.ev.weight, pts); s = see > .25
    return round(float((best[s] > .3).mean()), 3) if s.sum() >= 8 else None


def refit_zone(sc, z, reach_ft=6.):
    """Slide a zone's edges again with a longer reach, let it grow over its own paint, and restripe it."""
    hm = mk.group_matrix(sc.state, z['group']); before = outline_score(sc, z); old = np.array(z['outline'], float)
    keep = zones.EDGE_REACH_FT; zones.EDGE_REACH_FT = reach_ft
    try: rep = zones.slide_edges(sc, z, hm)
    finally: zones.EDGE_REACH_FT = keep
    others = sc.taken(z)
    ext = zones.grow(sc, z, hm, others)
    after = outline_score(sc, z)
    if before is not None and after is not None and after < before - .02 and not ext:
        z['outline'] = old; return None
    moved = float(np.abs(np.asarray(z['outline'], float) - old).max()) if len(z['outline']) == len(old) else 99.
    if (not rep.get('slid') and not ext) or moved < 2.: z['outline'] = old if not ext else z['outline']; return None
    rebuild(sc, z); return dict(fix='refit_zone', id=z['id'], slid=rep.get('slid', 0), grew=bool(ext), paint=[before, after], moved_px=round(moved, 1))


def restripe(sc, z, spacing=None, angle_deg=None):
    """Read one zone's stripes again from the photo (any angle), or set its spacing or angle by hand."""
    st = dict(z.get('stripe') or {})
    if spacing: st['spacing'] = float(spacing)
    if angle_deg is not None: st['dir'] = np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])
    if not spacing and angle_deg is None: st['dir'] = None      # no prior: the photo's strongest pattern
    old = z.get('stripe'); z['stripe'] = st; before = [p.get('stripe_source') for p in z.get('pieces', [])]
    rebuild(sc, z); z['stripe'] = old if not spacing and angle_deg is None else st
    return dict(fix='restripe', id=z['id'], sources=[p.get('stripe_source') for p in z.get('pieces', [])], before=before)


def zone_from_paint(sc, at, colour=None, radius=None):
    """A zone the trace does not have: the connected paint around photo point `at`, outlined (photo-only evidence)."""
    import cv2 as cv
    radius = int(radius or .03 * sc.w); x, y = (int(round(v)) for v in at)
    x0, y0, x1, y1 = max(x - radius, 0), max(y - radius, 0), min(x + radius, sc.w), min(y + radius, sc.h)
    if x1 - x0 < 20 or y1 - y0 < 20: return None
    win = (slice(y0, y1), slice(x0, x1)); others = sc.taken(None)[win]; best = None
    for col in ([colour] if colour else ['blue', 'yellow', 'white']):
        zones.soft(sc, col); hard = sc.cache[col + '_hard'][win] & ~others & sc.lot[win]
        k = max(5, int(sc.w * .004) | 1); blob = cv.morphologyEx(hard.astype(np.uint8), cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        n, lab, stats, cen = cv.connectedComponentsWithStats(blob)
        for i in range(1, n):
            if stats[i, cv.CC_STAT_AREA] < 400 or hard[lab == i].sum() < 120: continue
            d = np.hypot(cen[i][0] - (x - x0), cen[i][1] - (y - y0))
            inside = lab[min(max(y - y0, 0), lab.shape[0] - 1), min(max(x - x0, 0), lab.shape[1] - 1)] == i
            score = (0 if inside else d)
            if d < radius * .6 and (best is None or score < best[0]): best = (score, col, lab == i)
    if best is None: return None
    _, col, m = best; cs, _ = cv.findContours(m.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE); c = max(cs, key=cv.contourArea)
    poly = cv.approxPolyDP(cv.convexHull(c), 2., True)[:, 0].astype(float) + [x0, y0]
    if len(poly) < 3: return None
    z = dict(id=f'ZP{len(sc.marks)}', kind='wedge', type='photo_zone', color=col, outline=poly, group=None, row=None, ties=None,
             stripe=dict(dir=None, spacing=None), evidence='photo_only', visible=True, added=True, ft=tf(np.linalg.inv(sc.state.hg), poly))
    sc.marks.append(z); sc.index(); rebuild(sc, z)
    if not any(p.get('stripe_source') == 'photo' for p in z.get('pieces', [])):      # an outline with no stripes read: not a striped zone
        sc.marks.remove(z); sc.index(); return None
    return dict(fix='zone_from_paint', id=z['id'], colour=col, corners=len(poly))


def nudge_row(sc, g, px):
    """Whole-row move by a photo-pixel vector (lines, divider and the row's wedges together)."""
    n = 0
    for m in sc.marks:
        if m.get('row') != g or m.get('dropped'): continue
        if m['kind'] == 'line': m['ends'] = np.asarray(m['ends'], float) + px; n += 1
        elif m['kind'] == 'wedge':
            m['outline'] = np.asarray(m['outline'], float) + px
            for p in m.get('pieces', []):
                p['outline'] = np.asarray(p['outline'], float) + px; p['stripes'] = [np.asarray(s, float) + px for s in p.get('stripes', [])]
            n += 1
    return dict(fix='nudge_row', row=g, px=[round(float(v), 1) for v in px], marks=n) if n else None


# ---- reviewer finding -> one fix ---------------------------------------------------
def apply(sc, finding, mark, at, pool):
    """Turn one reviewer finding into a fix. `mark` is the mark the reviewer named (or None), `at` the photo point
    it pointed at (or None), `pool` the sector's live marks. Returns the fix record, or a dict(skipped=reason)."""
    kind = finding.get('problem'); skip = lambda why: dict(skipped=why, problem=kind, id=mark and mark['id'])
    near_line = lambda: min((m for m in pool if m['kind'] == 'line' and m['type'] != 'divider' and not m.get('dropped')),
                            key=lambda m: _dist(m['ends'], at), default=None) if at is not None else None
    def pattern_line():      # the nearest line of the row pattern, drawn or dropped (a dropped one still says which way stalls run here)
        best = None
        for m in sc.marks:
            if m['kind'] != 'line' or m['type'] == 'divider': continue
            e = m.get('_expected') if m.get('dropped') else m['ends']
            if e is None or not np.isfinite(e).all(): continue
            dd = _dist(e, at)
            if best is None or dd < best[0]: best = (dd, m)
        return best[1] if best and best[0] < .1 * sc.w else None
    near_zone = lambda: min((m for m in pool if m['kind'] == 'wedge' and not m.get('dropped')),
                            key=lambda m: float(np.linalg.norm(np.asarray(m['outline']).mean(axis=0) - at)), default=None) if at is not None else None
    if kind in ('too_long', 'too_short'):
        m = mark if mark is not None and mark['kind'] == 'line' else near_line()
        if m is None: return skip('no line named')
        if m['kind'] != 'line': return skip('not a line')
        e = np.asarray(m['ends'], float)
        which = int(np.argmin([np.linalg.norm(e[0] - at), np.linalg.norm(e[1] - at)])) if at is not None else 1
        keep = np.array(e); length = np.linalg.norm(e[1] - e[0]); d = (e[1] - e[0]) / max(length, 1e-9)
        r = extend_to_paint(sc, m, which)
        if r:      # the paint end must lie the way the reviewer said, and far enough to matter
            moved = float((np.asarray(m['ends'], float)[which] - keep[which]) @ d) * (1 if which == 1 else -1)
            if (moved > 0) == (kind == 'too_short') and abs(moved) > max(4., .05 * length): return r
            m['ends'] = keep
        if at is None: return skip('no point given and the paint end in view agrees with the line')
        see, _ = zones._lookup(sc.ev.weight, e[which][None])
        length = np.linalg.norm(e[1] - e[0]); d = (e[1] - e[0]) / max(length, 1e-9); t = float((np.asarray(at) - e[which]) @ d)
        if (kind == 'too_long') != ((t < 0) if which == 1 else (t > 0)): return skip('the point given does not shorten/lengthen that end')
        if abs(t) > .45 * length and kind == 'too_long': return skip('would cut away nearly half the line')
        if see[0] > .75 and kind == 'too_short':
            return skip('that end is in clear view and its paint stops where the line stops')
        return move_end(m, which, at) or skip('move not possible')
    if kind in ('off_paint', 'wrong_angle'):
        if mark is not None and mark['kind'] == 'wedge': return refit_zone(sc, mark) or skip('no better paint fit found for the zone')
        m = mark if mark is not None and mark['kind'] == 'line' else near_line()
        if m is None: return skip('no line named')
        hm, al, ac = line_scales(sc, m)
        want = None
        if at is not None:
            a, b = np.asarray(m['ends'], float); d = (b - a) / max(np.linalg.norm(b - a), 1e-9); want = float((np.asarray(at) - a) @ [-d[1], d[0]])
            if abs(want) < 2: want = None
        pitch = sc.state.model['rows'][m['row']]['pitch'] if m.get('row') in sc.state.model['rows'] else 9.
        r = nudge_line(sc, m, reach_ft=.6 * pitch, want=want, pointed=want is not None)
        if r: return r
        share, seen = on_paint(sc, m)
        if (seen < .3 or m.get('evidence') != 'photo') and want is not None and abs(want) < .6 * pitch * ac:      # not read from the photo: take the reviewer's place
            a, b = np.asarray(m['ends'], float); d = (b - a) / max(np.linalg.norm(b - a), 1e-9); m['ends'] = np.array([a, b]) + np.array([-d[1], d[0]]) * want
            return dict(fix='nudge_line', id=m['id'], px=round(want, 1), hidden=True)
        return skip('no paint found to move the line onto')
    if kind == 'extra_line':
        m = mark if mark is not None else near_line()
        if m is None: return skip('no mark named')
        if m['kind'] == 'wedge': kind = 'extra_zone'; mark = m
        else:
            share, seen = on_paint(sc, m) if m['kind'] == 'line' else (None, 0.)
            if m['kind'] == 'line' and seen >= .5 and share is not None and share >= .6: return skip(f'the photo shows paint under {share:.0%} of this line')
            if m['kind'] == 'line' and seen < .3 and m.get('index') is not None: return skip('hidden line that the row spacing calls for')
            return remove(m, 'reviewer: not in the photo')
    if kind == 'missing_line':
        if at is None: return skip('no point given')
        like = pattern_line()
        if like is None: return skip('no row near the point')
        if not like.get('dropped') and _dist(like['ends'], at) < 3: return skip('a line is already drawn there')
        return add_line(sc, like, at, pointed=True) or add_free_line(sc, like, at) or skip('no paint found at the point given')
    if kind in ('zone_shape', 'zone_stripes'):
        z = mark if mark is not None and mark['kind'] == 'wedge' else near_zone()
        if z is None: return skip('no zone named')
        if kind == 'zone_stripes':
            r = restripe(sc, z)
            return r if 'photo' in r['sources'] else skip('stripes could not be read from the photo')
        r = refit_zone(sc, z)
        if r: return r
        if at is not None:
            ring = np.asarray(z['outline'], float); k = int(np.argmin(np.linalg.norm(ring - at, axis=1)))
            lim = .5 * np.sqrt(abs(_area(ring)))
            if np.linalg.norm(ring[k] - at) <= lim: return move_corner(sc, z, k, at) or skip('the photo paint disagrees with moving that corner')
        return skip('no better paint fit found for the zone')
    if kind == 'extra_zone':
        z = mark if mark is not None and mark['kind'] in ('wedge', 'arrow', 'symbol', 'mark') else near_zone()
        if z is None: return skip('no zone named')
        if z['kind'] == 'wedge':
            s = outline_score(sc, z); read = any(p.get('stripe_source') == 'photo' for p in z.get('pieces', []))
            if s is None: return skip('hidden zone from the overhead: kept')
            if read and s >= .35: return skip(f'the photo shows this zone: stripes read from it and paint under {s:.0%} of the outline')
            if not read and s >= .7: return skip(f'the photo shows paint under {s:.0%} of this outline')
        return remove(z, 'reviewer: not in the photo')
    if kind == 'missing_zone':
        if at is None: return skip('no point given')
        return zone_from_paint(sc, at) or skip('no striped paint found at the point given')
    if kind == 'wrong_arrow':
        m = mark if mark is not None and mark['kind'] in ('arrow', 'symbol', 'mark') else None
        if m is None: return skip('no arrow named')
        if at is not None and 'outline' in m:
            ring = np.asarray(m['outline'], float); c = ring.mean(axis=0); size = float(np.ptp(ring, axis=0).max())
            if size * .25 < np.linalg.norm(at - c) < .04 * sc.w:      # a real move: go there, then settle on the paint
                ring = ring + (at - c); lo = np.floor(ring.min(axis=0)).astype(int); hi = np.ceil(ring.max(axis=0)).astype(int)
                xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1, 2), np.arange(lo[1], hi[1] + 1, 2)); grid = np.c_[xs.ravel(), ys.ravel()].astype(float)
                import cv2 as cv
                inner = grid[[cv.pointPolygonTest(ring.astype(np.float32), (float(x), float(y)), False) >= 0 for x, y in grid]] if len(grid) else grid
                al = zones.align_shift(sc, inner, zones.fill_indicator(sc), int(max(6, size * .5)), step=2, min_seen=8) if len(inner) >= 8 else None
                if al and al['score'] >= max(.25, al['base']): ring = ring + al['shift']
                m['outline'] = ring; m['evidence'] = 'photo'; m['visible'] = True
                return dict(fix='move_mark', id=m['id'], px=[round(float(v), 1) for v in ring.mean(axis=0) - c])
        if m.get('evidence') != 'photo' or at is None: return remove(m, 'reviewer: not in the photo')
        return skip('arrow sits on its own paint')
    if kind == 'on_object_or_outside':
        m = mark
        if m is None: return skip('no mark named (the layer is already cut to the lot and kept objects)')
        if m['kind'] == 'line':
            r = sc.trim_to_ground(m)
            return r or skip('already cut to the lot and kept objects')
        return skip('zones are cut to the lot when drawn')
    return skip('not a fixable kind')


def _dist(ends, p):
    a, b = np.asarray(ends, float); d = b - a; t = np.clip(((p - a) @ d) / max(d @ d, 1e-9), 0, 1)
    return float(np.linalg.norm(a + t * d - p))


def _area(r):
    x, y = r[:, 0], r[:, 1]; return .5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
