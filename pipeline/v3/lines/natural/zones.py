"""Wedges, zones, access aisles and handicap symbols rebuilt from points on the real paint.

Command: python -m pipeline.v3.lines.natural zones --td TD_DIR --trace trace.json --marks layout_marks.json
         --out DIR [--stage pick|fit|all] [--workers 5] [--only Z2,Z22]
1. pick: for every zone of the trace (and every zone whose trace note says the paint was masked, hidden,
   approximate or unclear), GPT picks points on a zoomed top-down drone crop with coordinate ticks: painted
   edges (lines and arcs, each flagged painted or a bare limit, seen or hidden), visible stripes, blue stall lines,
   aisles and symbols. The old overlay is shown only to name the zones; its shapes are never copied.
2. fit: the code snaps every point to detected paint, refits straight edges on the paint, smooths curves, and
   measures each zone's own stripe angle and spacing (best-fitting even grid over the measured stripe positions,
   stray marks ignored; never copied between zones). The aerial layout fills only what the drone cannot see.
   Dividers stop at wedge edges; layout stall lines replaced by blue handicap lines are dropped.
Writes DIR/zones.json (per zone: parts, stripes, measures, sources) and DIR/marks.json (layout + rebuilt zones).
"""
import argparse
import json
import re
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.interpolate import splprep, splev
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from . import marks as mk, pick
from .ground import Frame, Ground, boost
from .topdown import load as load_td

SKIP = ('arrow', 'island')
REBUILD_WORDS = re.compile(r'\b(mask\w*|hidden|hides?|approximate\w*|unclear|interpolat\w*|obscur\w*|cover\w*)\b', re.I)

PROMPT = '''You are measuring painted parking markings on a TOP-DOWN view made from a drone photo: the photo was
flipped onto the ground plane at 0.1 ft per pixel (10 px = 1 ft; a painted line is 4 inches = 3-4 px wide; up is
away from the camera). Image 1: colour-boosted top-down crop with coordinate ticks (top-down pixels; magenta lines,
yellow labels). Image 2: the same crop with the OLD overlay drawn in thin lines and zone ids in white. Use image 2
only to know which marking each id means: its shapes are often WRONG; never copy them, measure the real paint in
image 1. Image 3: the original photo of the same area, for context only (no coordinates). Cars, poles and shadows
are still in image 1: paint under a car is unseen.

Zones to measure in this crop (id: traced type, colour, tracer's note):
{zones}

For each zone, put points on the CENTRE of the real painted lines:
- type: "wedge" (striped triangle or area at a row end), "curb_zone" (striped area along a curb, pad, island or
  building, may be curved), "handicap_group" (blue stall lines + access aisles + wheelchair symbols), "access_aisle",
  "symbol", "stub" (a short single painted line), or "absent" (no paint of this marking visible; say why in note).
- parts: one per separately outlined painted polygon; a wedge crossed by the row's centre divider is two halves =
  two parts. Each part: "edges" in order around the polygon; each edge = {{"points": 2 points for a straight edge,
  3-8 points along it for a curve, "shape": "line"|"arc", "painted": true if a painted line runs along it, false if
  it is only a limit (curb, pad or building edge) with no paint, "seen": true if you see it in image 1, false if it is
  hidden (car, object) and you inferred it}}. Consecutive edges share their corner point.
- stripes: every stripe you can SEE inside the zone as [[x,y],[x,y]] at its two visible ends. Do not invent hidden
  stripes: the code fills those from the spacing you measured.
- blue_lines (handicap): every blue stall line as [[x,y],[x,y]] from its closed end to its open end.
- aisles (handicap): each access aisle as {{"edges": [...], "stripes": [...]}} like a part.
- symbols: each wheelchair symbol {{"center": [x,y], "head": [x,y], "seen": true}}; head = the figure's head (it
  gives the direction). For a handicap stall whose symbol you cannot see, give its centre with "seen": false.
- "color": "yellow" or "blue".
Also add any painted marking in the crop that the old overlay misses (a blue stub, a missing aisle) as extra zones
with ids "N1", "N2", ...
Output: {{"zones": [{{"id": "...", "type": "...", "color": "...", "parts": [{{"edges": [...]}}], "stripes": [...],
"blue_lines": [], "aisles": [], "symbols": [], "visible": "full|partial|none", "note": ""}}]}}'''


def rebuild_reason(z):
    """Trace notes that say the paint was masked, hidden, approximate or unclear send the zone to the point rebuild."""
    m = REBUILD_WORDS.search(z.get('note') or '')
    return m.group(0).lower() if m else None


def trace_zones(trace):
    tf = np.asarray(trace['overhead']['to_feet'], float)
    out = []
    for z in trace['zones']:
        if z.get('type') in SKIP: continue
        pts = z.get('outline') or z.get('points')
        if not pts or len(pts) < 2: continue
        p = np.asarray(pts, float); q = np.c_[p, np.ones(len(p))] @ tf.T
        out.append(dict(id=z['id'], type=z.get('type'), color=z.get('color'), row=z.get('row'), note=z.get('note') or '',
                        ground=(q[:, :2] / q[:, 2:3]).tolist(), reason=rebuild_reason(z)))
    return out


def jobs_from(zones, layout, frame, gap_ft=10., max_ft=75.):
    """Group zones that sit close together into one crop."""
    lay = {}
    for e in layout:
        if e.get('zone'): lay.setdefault(e['zone'], []).extend(e['pts'])
        elif e['kind'] in ('symbol',): lay.setdefault(e['id'], []).append(e['center'])
    boxes = []
    for z in zones:
        p = np.asarray(lay.get(z['id']) or z['ground'], float)
        boxes.append([z['id'], p.min(axis=0), p.max(axis=0)])
    groups = []
    for zid, lo, hi in boxes:
        hit = None
        for g in groups:
            glo, ghi = g['lo'], g['hi']; nlo, nhi = np.minimum(glo, lo), np.maximum(ghi, hi)
            near = np.all(lo - gap_ft <= ghi) and np.all(glo - gap_ft <= hi)
            if near and (nhi - nlo).max() <= max_ft: hit = g; break
        if hit is None: groups.append(dict(ids=[zid], lo=lo.copy(), hi=hi.copy()))
        else: hit['ids'].append(zid); hit['lo'] = np.minimum(hit['lo'], lo); hit['hi'] = np.maximum(hit['hi'], hi)
    return groups


def box_px(frame, lo, hi, margin_ft=7.):
    c = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    c = c + margin_ft * np.sign(c - c.mean(axis=0))
    px = frame.to_px(c); return [int(px[:, 0].min()), int(px[:, 1].min()), int(px[:, 0].max()) + 1, int(px[:, 1].max()) + 1]


def overlay(img, frame, layout, box, scale, ids):
    x0, y0 = box[:2]; out = img.copy()
    P = lambda pts: np.round((frame.to_px(pts) - [x0, y0]) * scale * 16).astype(np.int32)
    for e in layout:
        col = (255, 160, 40) if e['color'] == 'blue' else (0, 200, 255)
        if e['kind'] in ('line', 'stripe', 'outline', 'fill'):
            cv.polylines(out, [P(e['pts'])], e['kind'] in ('outline', 'fill'), col, 1, cv.LINE_AA, 4)
        if e['kind'] == 'outline' or (e['kind'] == 'symbol'):
            c = (frame.to_px(e['pts']).mean(axis=0) if e['kind'] == 'outline' else frame.to_px([e['center']])[0]) - [x0, y0]
            zid = e.get('zone') or e['id']
            cv.putText(out, zid, tuple(int(v) for v in c * scale), cv.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 4, cv.LINE_AA)
            cv.putText(out, zid, tuple(int(v) for v in c * scale), cv.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv.LINE_AA)
    return out


def make_jobs(td_dir, trace, layout, out, only=None):
    frame, td, tdb, tl, tb, ppf, det = load_td(td_dir)
    meta = json.loads((Path(td_dir) / 'td.json').read_text())
    photo = cv.imread(meta['photo']); ground = Ground.load(meta['camera']); pb = boost(photo)
    zones = trace_zones(trace)
    if only: zones = [z for z in zones if z['id'] in only]
    groups = jobs_from(zones, layout, frame)
    jobs, info = [], []
    for k, g in enumerate(groups):
        box = box_px(frame, g['lo'], g['hi'])
        side = max(box[2] - box[0], box[3] - box[1]); scale = float(np.clip(1250 / side, .8, 4.))
        step = next(s for s in (10, 20, 25, 50, 100, 200) if side / s <= 16)
        a = pick.crop_card(tdb, box, scale, step, out / 'picks' / f'j{k:02d}_td.jpg')
        clean = cv.imread(str(a))
        x0, y0, x1, y1 = box; crop = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(tdb.shape[1], x1), min(tdb.shape[0], y1)
        crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = tdb[sy0:sy1, sx0:sx1]
        z = cv.resize(crop, (clean.shape[1], clean.shape[0]), interpolation=cv.INTER_CUBIC)
        cv.imwrite(str(out / 'picks' / f'j{k:02d}_old.jpg'), overlay(z, frame, layout, box, scale, g['ids']), [cv.IMWRITE_JPEG_QUALITY, 92])
        # context: the original photo around the same ground area
        gc = frame.to_ground(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)); pc = ground.to_photo(gc)
        px0, py0 = np.clip(pc.min(axis=0) - 40, 0, None).astype(int); px1, py1 = np.minimum(pc.max(axis=0) + 40, [photo.shape[1], photo.shape[0]]).astype(int)
        ctx = pb[py0:py1, px0:px1]
        if ctx.size:
            s = min(1.0, 1200 / max(ctx.shape[:2])) if max(ctx.shape[:2]) > 1200 else min(3., 900 / max(ctx.shape[:2]))
            cv.imwrite(str(out / 'picks' / f'j{k:02d}_photo.jpg'), cv.resize(ctx, None, fx=s, fy=s, interpolation=cv.INTER_CUBIC), [cv.IMWRITE_JPEG_QUALITY, 90])
        zl = '\n'.join(f"- {z['id']}: {z['type']}, {z['color']}, row {z['row']}; note: {z['note'] or '-'}" for z in zones if z['id'] in g['ids'])
        imgs = [a, out / 'picks' / f'j{k:02d}_old.jpg'] + ([out / 'picks' / f'j{k:02d}_photo.jpg'] if ctx.size else [])
        jobs.append((k, imgs, PROMPT.format(zones=zl), out / 'picks' / f'j{k:02d}.answer.txt'))
        info.append(dict(job=k, ids=g['ids'], box=box, scale=scale, step=step))
    return jobs, info, zones


ADA_PROMPT = '''This is a handicap (accessible) parking area of a parking lot. The blue paint is old and FADED: faint blue
smudges, short blue fragments and pale blue hatch strokes ARE the marking. Image 1: the drone photo, colour-boosted so
blue stands out, with coordinate ticks in PHOTO pixels (magenta lines, yellow labels). Image 2: the same ground area
seen from straight above (top-down; for orientation only). Image 3: the old overlay on the top-down view (ids in white;
its shapes are often WRONG, never copy them). Cars and poles still stand in image 1.
Zones expected here: {zones}

A handicap group normally has: accessible stalls whose separating lines are BLUE, an access aisle (a striped slot
about 5-8 ft wide) beside each accessible stall with blue hatch stripes inside, and a wheelchair symbol in each
accessible stall. Measure what the paint shows; where a car hides part of it, continue the visible pattern and mark
those parts "seen": false.
Return points in PHOTO pixels read from the ticks of image 1, on the centre of the painted lines:
{{"zones": [{{"id": "Z..", "type": "handicap_group", "color": "blue",
 "blue_lines": [[[x,y],[x,y]], ...],            every blue stall line, closed end to open end
 "aisles": [{{"edges": [{{"points": [[x,y],[x,y]], "shape": "line", "painted": true, "seen": true}}, ... 4 edges in order],
             "stripes": [[[x,y],[x,y]], ...]}}],  stripes you can see inside each aisle
 "symbols": [{{"center": [x,y], "head": [x,y], "seen": true}}],   one per accessible stall (seen false if not visible)
 "visible": "full|partial|none", "note": ""}}]}}
Give one zone per group (use the first id of the group). Only answer "absent" if there is truly no blue paint at all.'''


PHOTO_HEAD = '''You are measuring painted parking markings on a DRONE PHOTO crop (oblique view). Image 1: the colour-boosted
photo crop with coordinate ticks in PHOTO pixels (magenta lines, yellow labels): give every point in these
coordinates. Image 2: the same ground seen from straight above (top-down, for shape and orientation only; no
coordinates). Image 3: the OLD overlay on that top-down view with zone ids in white: its shapes are often WRONG,
never copy them. Cars, poles and shadows still stand in image 1: paint under a car is unseen.
'''


def photo_prompt(zones_text, notes):
    body = PROMPT.split('Zones to measure in this crop', 1)[1].replace('in image 1', 'in image 1 (the photo)')
    out = PHOTO_HEAD + '\nZones to measure in this crop' + body.replace('{zones}', zones_text)
    if notes:
        out += ('\n\nAn independent reviewer compared the previous attempt with the photo and found these problems '
                '(points are photo pixels). Fix them with points on the real paint:\n- ' + '\n- '.join(notes))
    return out.replace('{{', '{').replace('}}', '}')


def ada_jobs(td_dir, trace, layout, out, groups, tag='ada', notes_for=None, general=False):
    frame, td, tdb, tl, tb, ppf, det = load_td(td_dir)
    meta = json.loads((Path(td_dir) / 'td.json').read_text())
    photo = cv.imread(meta['photo']); ground = Ground.load(meta['camera'])
    pb = boost(photo, 2.6, 1.15)
    zones = {z['id']: z for z in trace_zones(trace)}
    jobs, info = [], []
    for k, ids in enumerate(groups):
        g = jobs_from([zones[i] for i in ids if i in zones], layout, frame, gap_ft=40, max_ft=200)[0]
        lo, hi = g['lo'] - 22, g['hi'] + 22
        c = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]); pc = ground.to_photo(c)
        box = [int(pc[:, 0].min()), int(pc[:, 1].min()), int(pc[:, 0].max()) + 1, int(pc[:, 1].max()) + 1]
        w, h = box[2] - box[0], box[3] - box[1]
        if h < .55 * w:                       # far rows are thin in the photo: keep the crop at least half as tall as wide
            cy = (box[1] + box[3]) / 2; box[1], box[3] = int(cy - .275 * w), int(cy + .275 * w)
        side = max(box[2] - box[0], box[3] - box[1]); scale = float(np.clip(1300 / side, .8, 5.))
        step = next(s for s in (5, 10, 20, 25, 50, 100) if side / s <= 16)
        a = pick.crop_card(pb, box, scale, step, out / 'picks' / f'{tag}{k}_photo.jpg')
        tbox = box_px(frame, g['lo'], g['hi'], 10.); tside = max(tbox[2] - tbox[0], tbox[3] - tbox[1]); ts = float(np.clip(1100 / tside, .8, 4.))
        b = pick.crop_card(tdb, tbox, ts, next(s for s in (10, 20, 25, 50, 100) if tside / s <= 16), out / 'picks' / f'{tag}{k}_td.jpg')
        clean = cv.imread(str(b)); x0, y0, x1, y1 = tbox; crop = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(tdb.shape[1], x1), min(tdb.shape[0], y1)
        crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = tdb[sy0:sy1, sx0:sx1]
        zz = cv.resize(crop, (clean.shape[1], clean.shape[0]), interpolation=cv.INTER_CUBIC)
        cv.imwrite(str(out / 'picks' / f'{tag}{k}_old.jpg'), overlay(zz, frame, layout, tbox, ts, ids), [cv.IMWRITE_JPEG_QUALITY, 92])
        zl = '; '.join(f"{i} ({zones[i]['type']}, note: {zones[i]['note'] or '-'})" for i in ids if i in zones)
        notes = notes_for(box) if notes_for else []
        if general: prompt = photo_prompt(zl, notes)
        else:
            prompt = ADA_PROMPT.format(zones=zl)
            if notes: prompt += ('\n\nAn independent reviewer compared the previous attempt with the photo and found these problems '
                                 '(points are photo pixels). Fix them with points on the real paint:\n- ' + '\n- '.join(notes))
        jobs.append((f'{tag}{k}', [a, b, out / 'picks' / f'{tag}{k}_old.jpg'], prompt, out / 'picks' / f'{tag}{k}.answer.txt'))
        info.append(dict(job=f'{tag}{k}', ids=ids, box=box, space='photo', notes=notes))
    return jobs, info


def photo_to_td(ans, frame, ground):
    """Convert every [x, y] in a photo-space answer to top-down px."""
    def conv(o):
        if isinstance(o, list) and len(o) == 2 and all(isinstance(v, (int, float)) for v in o):
            return frame.to_px(ground.to_ground([o]))[0].tolist()
        if isinstance(o, list): return [conv(v) for v in o]
        if isinstance(o, dict): return {k: conv(v) for k, v in o.items()}
        return o
    return conv(ans)


def keep_hidden(fitted, layout, cls_map, ground, share=.35):
    """Zones answered "absent" whose layout shape was under vehicles in the original: the aerial layout fills them."""
    out = []
    for f in fitted:
        if f['type'] != 'absent': continue
        pts = [e['pts'] for e in layout if e.get('zone') == f['id'] and e['kind'] == 'outline']
        if not pts: continue
        q = np.round(ground.to_photo(pts[0])).astype(np.int32); m = np.zeros(cls_map.shape, np.uint8); cv.fillPoly(m, [q], 1)
        if m.sum() < 30: continue
        veh = float(np.isin(cls_map[m > 0], (2, 3, 4)).mean())
        if veh >= share: f['type'] = 'aerial_fill'; f['note'] = (f.get('note') or '') + f' | kept from the aerial layout: {veh:.0%} of it was under vehicles'; out.append(f['id'])
    return out


# ---------------- fitting ----------------
def paint_points(det, box=None):
    ys, xs = np.where(det > 0)
    return np.c_[xs, ys].astype(float)


class Snapper:
    """Snaps picked points (top-down px) to detected paint."""

    def __init__(self, det, color=None):
        self.det = det
        m = det > 0 if color is None else np.isin(det, color)
        ys, xs = np.where(m); self.P = np.c_[xs, ys].astype(float)
        from scipy.spatial import cKDTree
        self.tree = cKDTree(self.P) if len(self.P) else None

    def point(self, p, tol=8.):
        if self.tree is None: return np.asarray(p, float), False
        idx = self.tree.query_ball_point(p, tol)
        if len(idx) < 4: return np.asarray(p, float), False
        return self.P[idx].mean(axis=0), True

    def line(self, a, b, tol=5., max_turn=8.):
        """Straight edge refit on the paint along a->b; returns (a', b', support share). A refit that would turn the
        edge by more than `max_turn` degrees is refused (the paint near it belongs to something else)."""
        a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; L = np.linalg.norm(d)
        if self.tree is None or L < 3: return a, b, 0.
        idx = self.tree.query_ball_point((a + b) / 2, L / 2 + tol)
        Q = self.P[idx] if idx else np.zeros((0, 2))
        if len(Q):
            t = (Q - a) @ d / (d @ d); off = np.abs((Q - a) @ np.array([-d[1], d[0]]) / L)
            Q = Q[(t > -.02) & (t < 1.02) & (off < tol)]
        if len(Q) < 8: return a, b, 0.
        c = Q.mean(axis=0); u = np.linalg.svd(Q - c)[2][0]
        if u @ d < 0: u = -u
        if u @ d / L < np.cos(np.radians(max_turn)): return a, b, 0.     # the paint here runs another way (hatch stripes)
        a2 = c + u * ((a - c) @ u); b2 = c + u * ((b - c) @ u)
        # support: share of the edge's length with paint near it
        n = max(2, int(L / 4)); s = a2 + np.outer(np.linspace(0, 1, n), b2 - a2)
        near = np.array([len(self.tree.query_ball_point(q, 3.)) > 0 for q in s])
        return a2, b2, float(near.mean())


def smooth(pts, n=60, s=1.):
    pts = np.asarray(pts, float)
    if len(pts) < 3: return pts
    try:
        tck, _ = splprep([pts[:, 0], pts[:, 1]], s=len(pts) * s, k=min(3, len(pts) - 1)); u = np.linspace(0, 1, n)
        x, y = splev(u, tck); return np.c_[x, y]
    except Exception:
        return pts


def edge_geom(e, snap):
    """One picked edge -> (polyline in top-down px, support share, seen, painted)."""
    pts = [np.asarray(p, float) for p in e.get('points', []) if len(p) == 2]
    if len(pts) < 2: return None
    painted = bool(e.get('painted', True)); seen = bool(e.get('seen', True))
    if e.get('shape') == 'arc' and len(pts) >= 3:
        sn = [snap.point(p)[0] if painted else p for p in pts]
        line = smooth(sn, n=max(12, 4 * len(sn)))
        sup = np.mean([snap.point(p, 3.)[1] for p in line]) if painted else 0.
        return line, float(sup), seen, painted
    if painted:
        a, b, sup = snap.line(pts[0], pts[-1])
        return np.array([a, b]), sup, seen, painted
    return np.array([pts[0], pts[-1]]), 0., seen, painted


def corner_join(geoms):
    """Consecutive straight edges meet at their line intersection; arcs keep their snapped ends."""
    out = [g[0].copy() for g in geoms]; n = len(out)
    for i in range(n):
        j = (i + 1) % n; a, b = out[i], out[j]
        if len(a) == 2 and len(b) == 2:
            d1, d2 = a[1] - a[0], b[1] - b[0]; m = np.array([d1, -d2]).T
            if abs(np.linalg.det(m)) > 1e-6:
                t = np.linalg.solve(m, b[0] - a[0]); x = a[0] + t[0] * d1
                if np.linalg.norm(x - a[1]) < 25 and np.linalg.norm(x - b[0]) < 25: a[1] = x; b[0] = x.copy()
                continue
        mid = (a[-1] + b[0]) / 2
        if np.linalg.norm(a[-1] - b[0]) < 25: a[-1] = mid; b[0] = mid.copy()
    return out


MIN_PICKS_FOR_SPACING = 3


def grid_fit(offs, weights=None, lo=18., hi=70., tol=5.):
    """Best-fitting even grid over measured stripe positions (top-down px): (spacing, phase), strays ignored.
    Spacing between 1.8 and 7 ft (painted hatches are never denser; a finer grid is fitting texture)."""
    offs = np.sort(np.asarray(offs, float))
    if len(offs) < 2: return None
    w = np.ones(len(offs)) if weights is None else np.asarray(weights, float)
    best = None
    for sp in np.arange(lo, hi + .01, .25):
        for ph in np.arange(0, sp, .5):
            k = np.round((offs - offs[0] - ph) / sp); d = np.abs(offs - offs[0] - ph - k * sp); hit = d < tol
            if hit.sum() < 2: continue
            grid = np.arange(k[hit].min(), k[hit].max() + 1)
            empty = sum(1 for j in grid if not np.any(hit & (k == j)))
            sc = w[hit].sum() - .6 * empty - .02 * d[hit].sum()
            if best is None or sc > best[0] + 1e-9: best = (sc, sp, offs[0] + ph)
    return None if best is None else (best[1], best[2])


def measure_stripes(picked, poly, snap):
    """Angle from the picked stripes (snapped), positions from picked stripes and paint inside the zone."""
    segs = []
    for s in picked:
        if len(s) != 2: continue
        a, b, sup = snap.line(s[0], s[1], tol=4.)
        if np.linalg.norm(b - a) > 6: segs.append((a, b, max(sup, .2)))
    if not segs: return None
    dirs = np.array([(b - a) / np.linalg.norm(b - a) for a, b, _ in segs])
    ref = dirs[0]; dirs = np.where((dirs @ ref)[:, None] < 0, -dirs, dirs)
    wts = np.array([w * np.linalg.norm(b - a) for a, b, w in segs])
    d = (dirs * wts[:, None]).sum(axis=0); d /= np.linalg.norm(d); n = np.array([-d[1], d[0]])
    offs = np.array([((a + b) / 2) @ n for a, b, _ in segs])
    # paint inside the zone (outline band left out) adds the stripes GPT did not mark; with three or more picked
    # stripes the picks alone set the spacing (detector peaks inside a hatch are often texture or stripe edges)
    inner = poly.buffer(-6)
    if snap.tree is not None and not inner.is_empty and len(segs) < MIN_PICKS_FOR_SPACING:
        x0, y0, x1, y1 = inner.bounds; idx = snap.tree.query_ball_point(((x0 + x1) / 2, (y0 + y1) / 2), np.hypot(x1 - x0, y1 - y0) / 2)
        Q = snap.P[idx] if idx else np.zeros((0, 2))
        if len(Q):
            from shapely import contains_xy
            Q = Q[contains_xy(inner, Q[:, 0], Q[:, 1])]
        if len(Q) > 20:
            pr = Q @ n; h, e = np.histogram(pr, bins=np.arange(pr.min() - 2, pr.max() + 3, 2)); h = np.convolve(h, [1, 2, 1], 'same')
            peaks = [(e[i] + e[i + 1]) / 2 for i in range(1, len(h) - 1) if h[i] >= h[i - 1] and h[i] >= h[i + 1] and h[i] >= .3 * h.max()]
            offs = np.r_[offs, [p for p in peaks if np.min(np.abs(offs - p)) > 6]]
    g = grid_fit(offs)
    if g is None:
        if len(offs) == 1: return dict(dir=d, spacing=None, phase=float(offs[0]), measured=offs.tolist())
        return None
    return dict(dir=d, spacing=float(g[0]), phase=float(g[1]), measured=sorted(float(o) for o in offs), n_picked=len(segs))


def fill_stripes(poly, meas, min_len=8.):
    if meas is None or meas.get('spacing') is None: return []
    d = np.asarray(meas['dir']); n = np.array([-d[1], d[0]]); sp, ph = meas['spacing'], meas['phase']
    r = np.asarray(poly.exterior.coords); pr = r @ n; reach = np.abs(r @ d).max() + 10
    out = []
    for k in range(int(np.floor((pr.min() - ph) / sp)), int(np.ceil((pr.max() - ph) / sp)) + 1):
        c = n * (ph + k * sp); L = LineString([c - d * reach, c + d * reach]).intersection(poly)
        for q in getattr(L, 'geoms', [L]):
            if q.geom_type == 'LineString' and q.length > min_len: out.append(np.asarray(q.coords))
    return out


def _ring_poly(lines):
    ring = np.vstack([l[:-1] if i < len(lines) - 1 else l for i, l in enumerate(lines)])
    if len(ring) < 3: return None
    poly = Polygon(ring).buffer(0)
    if poly.is_empty: return None
    return max(poly.geoms, key=lambda p: p.area) if poly.geom_type == 'MultiPolygon' else poly


def fit_part(part, snap, min_iou=.6):
    """Picked outline -> outline snapped to paint. When snapping changes the shape (IoU with the picked outline
    under `min_iou`, e.g. two edges pulled onto one line), the picked outline is kept and its edges count as unmeasured."""
    edges = [e for e in part.get('edges', []) if len([q for q in e.get('points', []) if len(q) == 2]) >= 2]
    geoms = [g for g in (edge_geom(e, snap) for e in edges) if g is not None]
    if len(geoms) < 2: return None
    lines = corner_join(geoms); poly = _ring_poly(lines)
    raw = [(np.array([np.asarray(e['points'][0], float), np.asarray(e['points'][-1], float)]) if e.get('shape') != 'arc'
            else np.asarray(e['points'], float), 0., bool(e.get('seen', True)), bool(e.get('painted', True))) for e in edges]
    picked = _ring_poly(corner_join(raw))
    if picked is not None and picked.area >= 30 and (poly is None or poly.area < 30 or
                                                    poly.intersection(picked).area / poly.union(picked).area < min_iou):
        lines, geoms, poly = corner_join(raw), raw, picked
    if poly is None or poly.area < 30: return None
    return dict(poly=poly, edges=[dict(pts=l, support=g[1], seen=g[2], painted=g[3]) for l, g in zip(lines, geoms)])


def fit_zone(z, snap_y, snap_b):
    color = 'blue' if z.get('color') == 'blue' or z.get('type') in ('handicap_group', 'access_aisle') else 'yellow'
    snap = snap_b if color == 'blue' else snap_y
    out = dict(id=z['id'], type=z.get('type'), color=color, parts=[], lines=[], symbols=[], note=z.get('note', ''),
               visible=z.get('visible'))
    if z.get('type') == 'absent': return out
    groups = [(p, z.get('stripes', []), False) for p in z.get('parts', [])] + [(a, a.get('stripes', []), True) for a in z.get('aisles', [])]
    allstripes = [s for _, ss, _ in groups for s in ss]
    for part, ss, is_aisle in groups:
        f = fit_part(part, snap)
        if f is None: continue
        f['aisle'] = is_aisle
        # stripes: measured on this part's own picks (fall back to the zone's picks when the part has none of its own)
        own = [s for s in ss if len(s) == 2 and f['poly'].buffer(8).contains(LineString(s).centroid)]
        pool = own or [s for s in allstripes if len(s) == 2 and f['poly'].buffer(8).intersects(LineString(s))]
        meas = measure_stripes(pool, f['poly'], snap)
        f['measure'] = meas; f['stripes'] = fill_stripes(f['poly'], meas); out['parts'].append(f)
    for s in z.get('blue_lines', []) or []:
        if len(s) != 2: continue
        a, b, sup = snap_b.line(s[0], s[1], tol=5.)
        out['lines'].append(dict(pts=np.array([a, b]), support=sup, color='blue', kind='handicap_stall'))
    if z.get('type') == 'stub':
        for part in z.get('parts', []):
            for e in part.get('edges', []):
                if len(e.get('points', [])) >= 2:
                    a, b, sup = snap.line(e['points'][0], e['points'][-1]); out['lines'].append(dict(pts=np.array([a, b]), support=sup, color=color, kind='stub'))
    for s in z.get('symbols', []) or []:
        if len(s.get('center', [])) == 2:
            out['symbols'].append(dict(center=np.asarray(s['center'], float), head=np.asarray(s.get('head') or s['center'], float), seen=bool(s.get('seen', True))))
    return out


def _long_axis(poly):
    r = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    e = [r[1] - r[0], r[2] - r[1]]; v = max(e, key=np.linalg.norm)
    return v / np.linalg.norm(v)


def neighbour_hatch(fitted):
    """Access aisles whose own stripes could not be measured (faded, hidden) take the hatch of the measured aisles
    elsewhere on the lot: median spacing and median angle to the aisle's long side. Their stripes count as neighbour-filled.
    Returns the ids of the zones filled this way."""
    meas = []
    for f in fitted:
        for p in f['parts']:
            m = p.get('measure')
            if p.get('aisle') and m and m.get('spacing') and m.get('n_picked'):
                ax = _long_axis(p['poly']); d = np.asarray(m['dir'])
                ang = np.degrees(np.arctan2(ax[0] * d[1] - ax[1] * d[0], ax @ d)) % 180
                meas.append((m['spacing'], ang))
    if not meas: return []
    sp = float(np.median([m[0] for m in meas])); ang = float(np.median([m[1] for m in meas]))
    filled = []
    for f in fitted:
        for p in f['parts']:
            if not p.get('aisle') or p['stripes']: continue
            ax = _long_axis(p['poly']); t = np.radians(ang)
            d = np.array([ax[0] * np.cos(t) - ax[1] * np.sin(t), ax[0] * np.sin(t) + ax[1] * np.cos(t)])
            n = np.array([-d[1], d[0]]); c = np.asarray(p['poly'].centroid.coords[0])
            p['measure'] = dict(dir=d, spacing=sp, phase=float(c @ n) % sp, measured=[], neighbour=True)
            p['stripes'] = fill_stripes(p['poly'], p['measure'])
            if p['stripes']: filled.append(f['id'])
    return sorted(set(filled))


def to_marks(fz, frame, ground_res=.1):
    """Fitted zone (top-down px) -> ground-foot marks with sources."""
    G = frame.to_ground; out = []
    for k, p in enumerate(fz['parts']):
        src_all = [('paint' if e['seen'] and (e['support'] > .35 or not e['painted']) else 'aerial') for e in p['edges']]
        for i, e in enumerate(p['edges']):
            if not e['painted']: continue
            out.append(dict(id=f"{fz['id']}/p{k}e{i}", kind='line', pts=G(e['pts']).tolist(), color=fz['color'], group=fz['id'],
                            zone=fz['id'], type='zone_edge', source=src_all[i]))
        for j, s in enumerate(p['stripes']):
            out.append(dict(id=f"{fz['id']}/p{k}h{j}", kind='stripe', pts=G(s).tolist(), color=fz['color'], group=fz['id'],
                            zone=fz['id'], type='stripe', source='paint' if p.get('measure') and p['measure'].get('n_picked')
                            else 'neighbour' if p.get('measure') and p['measure'].get('neighbour') else 'aerial'))
    for j, l in enumerate(fz['lines']):
        out.append(dict(id=f"{fz['id']}/l{j}", kind='line', pts=G(l['pts']).tolist(), color=l['color'], group=fz['id'],
                        zone=fz['id'], type=l['kind'], source='paint' if l['support'] > .35 else 'aerial'))
    for j, s in enumerate(fz['symbols']):
        c, h = G([s['center']])[0], G([s['head']])[0]; v = h - c
        hd = float(np.degrees(np.arctan2(v[1], v[0]))) if np.linalg.norm(v) > .2 else None
        out.append(dict(id=f"{fz['id']}/sym{j}", kind='symbol', center=c.tolist(), heading_deg=hd, size_ft=3.6, color='blue',
                        group=fz['id'], zone=fz['id'], type='ada_symbol', source='paint' if s['seen'] else 'neighbour'))
    return out


def merge(layout, rebuilt, fitted, frame):
    """Layout rows stay; zones rebuilt from paint replace their layout shapes; dividers stop at wedge edges;
    layout stall lines that a blue handicap line replaces are dropped."""
    done = {f['id'] for f in fitted if f['parts'] or f['lines'] or f['symbols'] or f['type'] == 'absent'}
    for e in layout:
        if e.get('zone') in {f['id'] for f in fitted if f['type'] == 'aerial_fill'}: e['source'] = 'aerial'
    # handicap groups replace the layout aisles/symbols of every id in their group
    for f in fitted:
        if f['type'] == 'handicap_group': done |= set(f.get('group_ids', []))
    keep = [e for e in layout if not (e.get('zone') in done or (e['kind'] == 'symbol' and e['id'] in done))]
    polys = [Polygon(np.asarray(m['pts'])).buffer(0) for m in []]
    zone_polys = []
    for f in fitted:
        for p in f['parts']:
            zone_polys.append(Polygon(frame.to_ground(np.asarray(p['poly'].exterior.coords))).buffer(0))
    zone_u = unary_union(zone_polys).buffer(-.4) if zone_polys else None
    blue = [np.asarray(m['pts']) for m in rebuilt if m.get('type') == 'handicap_stall']
    out = []
    for e in keep:
        if e['kind'] == 'line' and e.get('type') == 'divider' and zone_u is not None and not zone_u.is_empty:
            ls = LineString(e['pts']).difference(zone_u)
            for q in [g for g in getattr(ls, 'geoms', [ls]) if g.geom_type == 'LineString' and g.length > .5]:
                out.append(dict(e, pts=np.asarray(q.coords).tolist()))
            continue
        if e['kind'] == 'line' and blue and e.get('type') in ('stall', 'angled_stall'):
            p = np.asarray(e['pts'])
            if any(min(np.linalg.norm(p[0] - b[0]) + np.linalg.norm(p[-1] - b[-1]), np.linalg.norm(p[0] - b[-1]) + np.linalg.norm(p[-1] - b[0])) < 4. for b in blue):
                continue
        out.append(e)
    return out + rebuilt


def jsonable(o):
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, Polygon): return np.asarray(o.exterior.coords).tolist()
    if isinstance(o, dict): return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    return o


def main(argv=None):
    p = argparse.ArgumentParser(prog='natural zones', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--td', type=Path, required=True); p.add_argument('--trace', type=Path, required=True)
    p.add_argument('--marks', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--stage', choices=('pick', 'ada', 'repick', 'fit', 'all'), default='all')
    p.add_argument('--repick', help='zone groups re-picked on the photo with reviewer notes: "Z22,Z23;Z26,Z27,Z28"')
    p.add_argument('--repick-ada', default='', help='which --repick groups are handicap groups (first ids, comma list)')
    p.add_argument('--verdicts', type=Path, action='append', default=[], help='reviewer verdicts.json (notes for --repick)'); p.add_argument('--workers', type=int, default=5)
    p.add_argument('--tag', default='rp', help='job name prefix for --repick (use a new one for each re-pick round; must start with rp)')
    p.add_argument('--ada', help='handicap groups for the focused re-pick on the photo: "Z26,Z27,Z28;Z33"')
    p.add_argument('--map', type=Path, help='slab class map: zones answered absent that were under vehicles keep the aerial shape')
    p.add_argument('--only', help='comma-separated zone ids')
    a = p.parse_args(argv)
    trace = json.loads(a.trace.read_text()); layout = mk.load(a.marks); out = a.out; (out / 'picks').mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(',')) if a.only else None
    frame, td, tdb, tl, tb, ppf, det = load_td(a.td)
    if a.stage in ('pick', 'all'):
        jobs, info, zones = make_jobs(a.td, trace, layout, out, only)
        (out / 'jobs.json').write_text(json.dumps(dict(jobs=info, zones=zones), indent=1))
        res = pick.ask_many(jobs, a.workers)
        for k, (ans, rec) in res.items():
            info[k]['answer'] = ans; info[k]['session'] = rec.get('session_id'); info[k]['error'] = rec.get('error') or rec.get('parse_error')
        (out / 'jobs.json').write_text(json.dumps(dict(jobs=info, zones=zones), indent=1))
        print('picked', sum(1 for i in info if i.get('answer')), 'of', len(info), 'jobs')
    if a.stage == 'ada' or (a.stage == 'all' and a.ada):
        groups = [g.split(',') for g in a.ada.split(';')]
        jobs, ainfo = ada_jobs(a.td, trace, layout, out, groups)
        res = pick.ask_many(jobs, a.workers)
        for i in ainfo:
            ans, rec = res.get(i['job'], (None, {}))
            i['answer'] = ans; i['session'] = rec.get('session_id'); i['error'] = rec.get('error') or rec.get('parse_error')
        (out / 'ada_jobs.json').write_text(json.dumps(dict(jobs=ainfo), indent=1))
        print('ada picked', sum(1 for i in ainfo if i.get('answer')), 'of', len(ainfo))
    if a.stage == 'repick':
        probs = []
        for vf in a.verdicts:
            for rid, v in json.loads(vf.read_text()).items():
                probs += [f for f in v.get('problems', []) if f.get('point')]
        def notes_for(box):
            x0, y0, x1, y1 = box
            return [f"[{f['type']}] at ({int(f['point'][0])},{int(f['point'][1])}): {f['description']}" for f in probs
                    if x0 <= f['point'][0] <= x1 and y0 <= f['point'][1] <= y1][:14]
        groups = [g.split(',') for g in a.repick.split(';')]; ada_first = set(filter(None, a.repick_ada.split(',')))
        jobs, rinfo = [], []
        for gi, grp in enumerate(groups):
            j, inf = ada_jobs(a.td, trace, layout, out, [grp], tag=f'{a.tag}{gi}_', notes_for=notes_for, general=grp[0] not in ada_first)
            jobs += j; rinfo += inf
        res = pick.ask_many(jobs, a.workers)
        for i in rinfo:
            ans, rec = res.get(i['job'], (None, {}))
            i['answer'] = ans; i['error'] = rec.get('error') or rec.get('parse_error')
        # earlier re-picks of other groups stay; a group picked again replaces its earlier answer
        new_ids = {z for i in rinfo for z in i['ids']}
        old = json.loads((out / 'photo_jobs.json').read_text())['jobs'] if (out / 'photo_jobs.json').exists() else []
        kept = [i for i in old if not new_ids & set(i['ids'])]
        for i in rinfo:          # extra markings (N*) an earlier re-pick found beside the group carry over unless re-found
            ans = i.get('answer') or {}
            if not ans or any(str(z.get('id', '')).startswith('N') for z in ans.get('zones', [])): continue
            for o in old:
                if set(o['ids']) & set(i['ids']) and o.get('answer'):
                    extra = [dict(z, note=(z.get('note') or '') + f" | kept from re-pick {o['job']}") for z in o['answer'].get('zones', [])
                             if str(z.get('id', '')).startswith('N')]
                    ans['zones'] = ans.get('zones', []) + extra
        (out / 'photo_jobs.json').write_text(json.dumps(dict(jobs=kept + rinfo), indent=1))
        print('repicked', sum(1 for i in rinfo if i.get('answer')), 'of', len(rinfo), '| earlier re-picks kept:', [i['job'] for i in kept])
    if a.stage in ('fit', 'all'):
        J = json.loads((out / 'jobs.json').read_text()); info = J['jobs']
        meta = json.loads((Path(a.td) / 'td.json').read_text()); tdg = Ground.load(meta['camera'])
        photo_answers = []
        for fn in ('ada_jobs.json', 'photo_jobs.json'):      # photo-space answers (later files win) replace the general ones
            if (out / fn).exists(): photo_answers += json.loads((out / fn).read_text())['jobs']
        if photo_answers:
            for j in photo_answers:
                if not j.get('answer'): continue
                ans = photo_to_td(j['answer'], frame, tdg)
                for z in ans.get('zones', []):
                    zid = str(z.get('id') or '')
                    if zid.startswith('N'): z['id'] = f"{j['ids'][0]}_{zid}"      # extra marking found beside the group
                    elif zid not in j['ids']: z['id'] = j['ids'][0]
                ids = set(j['ids'])
                for jj in info:
                    if jj.get('answer'): jj['answer']['zones'] = [z for z in jj['answer'].get('zones', []) if z.get('id') not in ids]
                info.append(dict(job=j['job'], ids=j['ids'], answer=ans))
        snap_y = Snapper(det, (1, 2)); snap_b = Snapper(det, (3,))
        fitted, rebuilt, seen = [], [], set()
        for j in info:
            for z in (j.get('answer') or {}).get('zones', []):
                zid = z.get('id', '?')
                if zid.startswith('N'): zid = f"N{j['job']}_{zid[1:]}"; z = dict(z, id=zid)
                if zid in seen: continue
                seen.add(zid); fz = fit_zone(z, snap_y, snap_b)
                if str(j['job']).startswith(('ada', 'rp')): fz['group_ids'] = j['ids']      # a photo pick answers for its whole group
                fitted.append(fz)
        hatched = neighbour_hatch(fitted)
        if hatched: print('aisles hatched from their neighbours:', hatched)
        for fz in fitted: rebuilt += to_marks(fz, frame)
        kept = []
        if a.map:
            from .render import read_map
            kept = keep_hidden(fitted, layout, read_map(a.map), tdg)
        merged = merge(layout, rebuilt, fitted, frame)
        g = Ground(json.loads(a.marks.read_text())['ground_to_photo'])
        mk.save(out / 'marks.json', merged, g, note='RE-054 rows + zones rebuilt from points on the drone paint')
        summary = []
        for f in fitted:
            summary.append(dict(id=f['id'], type=f['type'], color=f['color'], visible=f.get('visible'), note=f.get('note'),
                                parts=[dict(area_ft2=round(p['poly'].area * frame.res ** 2, 1), stripes=len(p['stripes']),
                                            spacing_ft=None if not p.get('measure') or p['measure'].get('spacing') is None else round(p['measure']['spacing'] * frame.res, 2),
                                            angle_deg=None if not p.get('measure') else round(float(np.degrees(np.arctan2(*p['measure']['dir'][::-1]))), 1),
                                            edges=[dict(painted=e['painted'], seen=e['seen'], support=round(e['support'], 2)) for e in p['edges']])
                                       for p in f['parts']],
                                lines=len(f['lines']), symbols=len(f['symbols'])))
        (out / 'zones.json').write_text(json.dumps(jsonable(dict(zones=summary, fitted=[dict(f, parts=[dict(p, poly=p['poly']) for p in f['parts']]) for f in fitted])), indent=1))
        print(json.dumps(summary, indent=None)[:4000])


if __name__ == '__main__':
    main()
