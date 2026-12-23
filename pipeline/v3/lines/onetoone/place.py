"""Aerial-first placement of a true overhead trace on an oblique photo.

Every marking keeps its overhead shape, length and angle. The photo only says where the pavement lies: all strokes, stripes,
arrows and blue paint it shows are solved into one pavement-height surface (``surface``), and whole groups ride on it: a row,
the zones that share its corners and the arrows beside it. A group whose move is longer than the magnet's own cap needs two
separate kinds of paint that agree; otherwise it keeps its place in ``--today`` and is listed as unproven. Nothing is deleted
piece by piece for missing drone paint.

Used by ``python -m pipeline.v3.lines.magnet ... --aerial-first TRACE.json``; without that switch the magnet is untouched. The one
command reaches it with ``from_front --aerial-first``. ``--follow-drone`` adds ``follow``; ``--keep-drone-trace`` and ``--keep-drone-symbols``
hand line keep what only the drone shows (``drone_only``); without them nothing here changes.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import copy
import json
import multiprocessing

import cv2 as cv
import numpy as np
import shapely
from shapely.geometry import LineString

from .fit import blocks, fit_line, on_paint
from .paint import Photo, length, turn, unit, visible, walk
from .surface import Surface, arrow_outline, camera_foot, read_arrow, read_line

GLYPHS = 'arrow', 'symbol'
STATE = {}


@dataclass(frozen=True)
class Settings:
    touch_ft: float = .7            # strokes this close belong to one group
    row_gap_ft: float = 11.5        # parallel stall lines this close belong to one row
    arrow_ft: float = 16.           # an arrow joins the nearest group within this distance
    height_ft: float = 2.4          # search range of pavement height above and below the plane
    height_step_ft: float = .02
    seed_agree_ft: float = .5       # a group seeds the surface when its two halves agree this well
    seed_lead: float = 1.12         # ... and beats the best other height by this factor
    radii_ft: tuple = (2.2, 1.6, 1.1, .9, .8)
    robust: tuple = (3., 2., 1.4, 1., .9)
    smooth: tuple = (1., .5, .25, .12, .06)     # stiffest first; chosen on left-out lines
    default_smooth: float = .12
    agree_ft: float = 1.            # two kinds of paint agree when both sit this close to the placed group
    row_cap_ft: float = 1.5         # the magnet's own caps: longer moves need two kinds of evidence
    zone_cap_ft: float = 4.
    slide_ft: float = .35           # a line may slide this far (or 1 photo pixel) onto its own paint
    turn_deg: float = 1.5           # and turn this much, only where the photo is the sharper view of it
    target: float = .92
    left_out: float = .25           # share of lines kept out of the check fit
    workers: int = 12


def read_trace(doc):
    """Marks of a one-to-one trace: id, kind, colour, marking, ground feet, visible or not on the aerial."""
    out = []
    for m in doc['marks']:
        p = np.asarray(m['ground_ft'], float)
        if p.ndim != 2 or len(p) < 2 or not np.isfinite(p).all() or m.get('old_layout'):
            continue
        out.append(dict(id=str(m['id']), kind=m['type'], color=m.get('color'), pts=p, marking=m.get('group') or m['id'],
                        aerial=m.get('visibility', 'visible') == 'visible'))
    if len({m['id'] for m in out}) != len(out):
        raise ValueError('Duplicate mark IDs in the aerial trace')
    return out


def evidence_kind(m):
    return 'arrow' if m['kind'] == 'arrow' else 'blue' if m['color'] == 'blue' else 'hatch' if m['kind'] == 'stripe' else 'line'


def groups(marks, s):
    """Index lists: strokes that touch, neighbouring lines of one row, nearby strokes of one marking, and the arrows and symbols
    beside them."""
    parent = list(range(len(marks)))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    geo = [LineString(m['pts']) for m in marks]
    tree = shapely.STRtree(geo)
    stroke = [m['kind'] not in GLYPHS for m in marks]
    for i, m in enumerate(marks):
        if not stroke[i]:
            near = [(geo[i].distance(geo[j]), j) for j in tree.query(geo[i], predicate='dwithin', distance=s.arrow_ft) if stroke[j]]
            if near:
                parent[root(i)] = root(min(near)[1])
            continue
        for j in tree.query(geo[i], predicate='dwithin', distance=s.row_gap_ft):
            if j <= i or not stroke[j]:
                continue
            kinds = {m['kind'], marks[j]['kind']}       # a row's lines, and the zone edge that closes the row
            row = 'stall_line' in kinds and kinds <= {'stall_line', 'zone_edge'}
            if row:
                a, b = m['pts'], marks[j]['pts']
                d = unit(a[-1]-a[0])
                row = min(length(a), length(b)) > 10 and abs(d@unit(b[-1]-b[0])) > .97 and abs((a.mean(0)-b.mean(0))@d) < 8
            if row or m['marking'] == marks[j]['marking'] or geo[i].distance(geo[j]) <= s.touch_ft:
                parent[root(i)] = root(j)
    out = defaultdict(list)
    for i in range(len(marks)):
        out[root(i)].append(i)
    return list(out.values())


def height_votes(photo, surface, marks, s):
    """Mean stripe strength of a set of strokes at every candidate height (one flat height for the set), for each half of
    their alternate blocks: (heights, strengths[2, heights], open ft)."""
    h = np.arange(-s.height_ft, s.height_ft+1e-9, s.height_step_ft)
    total, n, open_ft = np.zeros((2, len(h))), np.zeros(2), 0.
    for m in marks:
        reach = min(12., s.height_ft*np.linalg.norm(m['pts'].mean(0)-surface.foot)/surface.height+.5)
        _, q, v, step, _ = walk(m['pts'], 0)
        off, r, _, ok, _ = photo.response(q, v, reach, step, 1.)
        w = np.where(ok, np.clip(photo.strength(r/photo.noise, m['color'] or 'yellow'), 0, 6), 0)
        k = np.arange(0, len(q), 3)
        side = np.floor((k+.5)*step/(1 if length(m['pts']) < 8 else 2)).astype(int) % 2
        g = (surface.along(q[k])*v[k]).sum(1)
        j = np.rint((g[:, None]*h-off[0])/(off[1]-off[0])).astype(int)
        hit = np.where((j >= 0) & (j < len(off)), w[k[:, None], np.clip(j, 0, len(off)-1)], 0)
        for i in (0, 1):
            total[i] += hit[side == i].sum(0)
            n[i] += (side == i).sum()
        open_ft += ok[k, len(off)//2].sum()*3*step
    return h, total/np.maximum(n, 1)[:, None], open_ft


def seed(marks, s):
    """One steady height reading per kind of paint in a group, or nothing."""
    photo, surface = STATE['photo'], STATE['surface']
    out = []
    kinds = {evidence_kind(m) for m in marks if m['kind'] not in GLYPHS}
    for kind in (*sorted(kinds), 'all'):        # hatches repeat every stripe; read together with their outline they do not
        part = [m for m in marks if m['kind'] not in GLYPHS and kind in ('all', evidence_kind(m))]
        if kind == 'all' and len(kinds) < 2:
            continue
        h, both, open_ft = height_votes(photo, surface, part, s)
        t = both.mean(0)
        c = np.vstack([m['pts'] for m in part]).mean(0)
        d = float(np.linalg.norm(surface.along(c)))
        i = int(t.argmax())
        far = np.abs(h-h[i])*d > 1.2
        halves = h[both.argmax(1)]
        if open_ft >= 8 and far.any() and t[i] > s.seed_lead*max(t[far].max(), 1e-6) \
                and abs(halves[0]-halves[1])*d < s.seed_agree_ft and abs(h[i]) < s.height_ft-.3:
            out.append(dict(q=c[None], along=np.array([d]), across=np.zeros(1), off=np.array([h[i]*d]), w=np.array([3.]),
                            tol=np.array([.3])))
    return out


def _seed(job):
    return seed(*job)


def _line(job):
    m, radius = job
    r = read_line(STATE['photo'], STATE['surface'], m['pts'], m['color'], radius)
    return None if r is None else dict(r, id=m['id'], kind=evidence_kind(m))


def _arrow(m):
    r = read_arrow(STATE['photo'], STATE['surface'], m['pts'])
    return None if r is None else dict(r, id=m['id'], kind='arrow')


def _slide(job):
    """Final stroke: pushed through the surface, then slid a little onto its own paint if the left-out half improves. Where a
    photo pixel across the line is finer than the aerial's, it may also turn or flex onto that paint."""
    m, s, aerial_ft = job
    photo, surface = STATE['photo'], STATE['surface']
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(m['pts'], axis=0), axis=1))]
    t = np.unique(np.r_[d, np.arange(0, d[-1], 10.)])
    p = surface.push(np.array([np.interp(t, d, c) for c in m['pts'].T]).T)
    if m['kind'] in GLYPHS:
        return dict(id=m['id'], pts=p, seen=None, share=None)
    x = photo.scan(p, m['color'], .8, 1.5)
    if not visible(x):
        return dict(id=m['id'], pts=p, seen=False, share=None)
    tol = np.maximum(photo.footprint(x['q'], x['v']), 1/6)
    cap = max(s.slide_ft, float(np.median(tol)))
    move = lambda use: p+np.clip(np.median(x['offset'][use]), -cap, cap)*np.average(x['v'][use], axis=0) if use.any() else p

    def follow(use):
        q = fit_line(p[[0, -1]] if len(m['pts']) == 2 else p, x, use)
        a, b = unit(q[-1]-q[0]), unit(p[-1]-p[0])
        far = max(np.linalg.norm(q[0]-p[0]), np.linalg.norm(q[-1]-p[-1])) > 2*cap
        return p if far or abs(a@b) < np.cos(np.deg2rad(s.turn_deg)) else q
    a, b = on_paint(p, x, None, tol)
    ride = a/b
    best, side = (ride, p, 'surface'), blocks(x)
    ways = [('slid', move)]
    if aerial_ft and float(np.median(photo.footprint(x['q'], x['v']))) < aerial_ft and x['seen'].sum()*x['s'] >= 4:
        ways.append(('followed the photo', follow))
    for name, way in ways:
        hit = n = 0
        for k in (0, 1):
            a, b = on_paint(way(x['seen'] & (side == k)), x, side != k, tol)
            hit, n = hit+a, n+b
        if n and hit/n > best[0]+.01:
            best = hit/n, way(x['seen']), name
    return dict(id=m['id'], pts=best[1], seen=True, share=best[0], ride=ride, how=best[2], tol_ft=float(np.median(tol)),
                seen_ft=float(x['seen'].sum()*x['s']))


def fit_surface(marks, photo, foot, height, s, out_ids=frozenset(), pool=None, smooth=None):
    """Rounds of reading and refitting; ``out_ids`` are read but never used in the fit, and choose the smoothness."""
    strokes = [m for m in marks if m['kind'] not in GLYPHS and m['aerial']]
    arrows = [m for m in marks if m['kind'] == 'arrow']
    STATE.update(photo=photo, surface=Surface(foot, height, np.vstack([m['pts'] for m in marks])))
    run = lambda f, jobs: [r for r in pool(f, jobs) if r]
    sets = [[marks[i] for i in g if marks[i]['id'] not in out_ids and marks[i]['aerial']] for g in groups(marks, s)]
    seeds = [r for rows in run(_seed, [(g, s) for g in sets if g]) for r in rows]
    if seeds:
        STATE['surface'] = STATE['surface'].solve(seeds, s.default_smooth, 1.5)   # start on each group's own reading
    best = None
    for radius, scale in zip(s.radii_ft, s.robust):
        rows = run(_line, [(m, radius) for m in strokes])+run(_arrow, arrows)
        used, left = ([r for r in rows if (r['id'] in out_ids) == k] for k in (False, True))
        if not used:
            raise ValueError('The photo shows none of the trace')
        judge = [r for r in left if r['kind'] != 'arrow']
        # early readings are wide and may sit on a neighbour's paint: start stiff
        floor = .25*radius if radius > 1 else 0.
        options = [max(m, floor) for m in (s.smooth if smooth is None and judge else [smooth or s.default_smooth])]
        options = [(m, STATE['surface'].solve(used, m, scale)) for m in sorted(set(options), reverse=True)]
        cost = lambda sf: np.minimum(STATE['surface'].misses(judge, sf), .6).mean()
        best = min(options, key=lambda o: cost(o[1])) if judge else options[0]
        misses = STATE['surface'].misses(judge, best[1])
        print(f'surface: radius {radius} ft, {len(used)} strokes and arrows read, {len(left)} left out, smoothness {best[0]:g}'+(
            f', left-out median {np.median(misses):.3f} ft, {(misses <= 1/6).mean():.0%} within 2 in' if judge else ''), flush=True)
        STATE['surface'] = best[1]
    check = None
    if out_ids:
        a = [float(np.hypot(*r['off'])) for r in run(_arrow, [m for m in arrows if m['id'] in out_ids])]
        lines = [r for r in run(_line, [(m, s.radii_ft[-1]) for m in strokes if m['id'] in out_ids])]
        check = dict(lines=len(lines), median_ft=float(np.median(misses)), p90_ft=float(np.percentile(misses, 90)),
                     within_2in=float((misses <= 1/6).mean()), arrows=len(a), arrow_median_ft=float(np.median(a)) if a else None)
    return STATE['surface'], len(seeds), smooth or best[0], check


def judge_group(members, rows, surface, s):
    """How far a group moved and which kinds of visible paint sit on it after the move."""
    c = np.vstack([m['pts'] for m in members]).mean(0)
    move = float(np.linalg.norm(surface.push(c)-c))
    kinds = {}
    for k in ('line', 'hatch', 'blue', 'arrow'):
        r = [rows[m['id']] for m in members if m['id'] in rows and rows[m['id']]['kind'] == k]
        if r:
            off = [float(np.hypot(*x['off'])) if k == 'arrow' else float(np.median(np.abs(x['off']))) for x in r]
            kinds[k] = dict(strokes=len(r), miss_ft=float(np.median(off)))
    agree = [k for k, v in kinds.items() if v['miss_ft'] <= s.agree_ft]
    cap = s.zone_cap_ft if any(m['kind'] in ('zone_edge', 'stripe') for m in members) else s.row_cap_ft
    proven = len(agree) >= (2 if move > cap else 1)
    return dict(marks=[m['id'] for m in members], markings=dict(Counter(m['marking'] for m in members).most_common(5)),
                centre_ft=c.tolist(), move_ft=move, cap_ft=cap, evidence=kinds, agree=agree,
                status='placed' if proven else 'unproven')


def bare(photo):
    """The photo with every pixel open to reading, for asking whether paint shows where the ground mask says there is no ground."""
    c = copy.copy(photo)
    c.mask = np.ones_like(photo.mask)
    return c


def in_view(photo, ground, p, gap_ft=2., least_ft=1., color=None):
    """The stretches of a placed stroke that fall on ground in the photo: cut where a building or a wall stands in front of it for
    ``gap_ft`` or more. Vehicles, wires and poles do not cut (they are removed later); missing paint never does. With a ``color``,
    a stretch the mask calls no ground stays when the photo shows this stroke's own paint along most of it."""
    t, q, _, step, _ = walk(p, 0)
    u = np.rint(photo.px(q)).astype(int)
    h, w = ground.shape
    inside = (u[:, 0] >= 0) & (u[:, 1] >= 0) & (u[:, 0] < w) & (u[:, 1] < h)
    ok = np.zeros(len(q), bool)
    ok[inside] = ground[u[inside, 1], u[inside, 0]] > 0

    def runs(v):
        e = np.flatnonzero(np.diff(np.r_[False, v, False]))
        return list(zip(e[::2], e[1::2]))
    for a, b in runs(~ok):
        if (b-a)*step < gap_ft and a > 0 and b < len(ok):
            ok[a:b] = True
    if color and not ok.all():
        x = bare(photo).scan(p, color, .4)
        for a, b in runs(~ok):
            k = slice(*np.searchsorted(x['t'], (a*step, b*step)))
            if inside[a:b].mean() > .9 and x['seen'][k].size and x['seen'][k].mean() >= .6:
                ok[a:b] = True
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    out = []
    for a, b in runs(ok):
        if (b-a)*step < min(least_ft, .5*d[-1]):
            continue
        lo, hi = a*step if a else 0., b*step if b < len(ok) else d[-1]
        s = np.r_[lo, d[(d > lo) & (d < hi)], hi]
        out.append(np.array([np.interp(s, d, c) for c in np.asarray(p, float).T]).T)
    return out


def stands_for(old, marks, final, reach_ft=12.):
    """The trace mark that one of today's marks is a version of: the nearest of its sort, against the trace as drawn for a mark
    that came from an aerial and against the placed trace for one the photo showed."""
    a, best = LineString(old['ground_ft']), (reach_ft, None)
    q = shapely.line_interpolate_point(a, np.linspace(.1, .9, 7), normalized=True)
    for m in marks:
        if (m['kind'] in GLYPHS) != (old['kind'] in GLYPHS):
            continue
        d = shapely.distance(q, LineString(m['pts'] if old.get('tag') == 'aerial-only' else final[m['id']]['pts'])).mean()
        best = min(best, (float(d), m['id']), key=lambda b: b[0])
    return best[1]


def symbol_paint(photo, strokes, step=.1):
    """How much lighter or bluer the photo is under a symbol's strokes than on the pavement around them."""
    q = np.vstack([walk(np.asarray(p, float), 0)[1] for p in strokes])
    c, r = q.mean(0), max(1., np.linalg.norm(q-q.mean(0), axis=1).max())
    g = np.stack(np.meshgrid(np.arange(-2*r, 2*r, step), np.arange(-2*r, 2*r, step)), -1).reshape(-1, 2)
    around = c+g[np.linalg.norm(g, axis=1) > 1.3*r]

    def read(x):
        u = photo.px(x).astype(np.float32)[None]
        a = cv.remap(photo.im, u[..., 0], u[..., 1], cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)[0].astype(float)
        return np.stack([a.mean(-1), a[:, 0]-a[:, 2]], -1)
    b = read(around)
    return float(np.maximum((read(q)-np.median(b, 0))/(1.5*np.median(np.abs(b-np.median(b, 0)), 0)+1e-6), 0).max(-1).mean())


def better_symbols(result, today, photo, reach_ft=3., gain=1.15):
    """A symbol is too small for the group's surface to prove. Where today's marks hold one drawn on the photo at the same place,
    the one with more of the photo's paint under its strokes is used."""
    swap, drawn = {}, defaultdict(list)
    for m in result:
        if m['kind'] == 'symbol':
            drawn[m['group']].append(m)
    old = [m for m in today if m['kind'] == 'symbol' and m.get('tag') in ('both', 'drone-only')]
    for k, ms in drawn.items():
        c = np.vstack([m['ground_ft'] for m in ms]).mean(0)
        near = [m for m in old if np.linalg.norm(np.mean(m['ground_ft'], 0)-c) < reach_ft]
        if near and symbol_paint(photo, [m['ground_ft'] for m in near]) > gain*symbol_paint(photo, [m['ground_ft'] for m in ms]):
            swap[k] = near
    return [m for m in result if not (m['kind'] == 'symbol' and m['group'] in swap)]+[
        dict(m, kept='the photo shows this symbol better') for ms in swap.values() for m in ms]


def place(marks, photo, foot, height, s, today=None, aerial_ft=None, ground=None, decision=None, drone=None, covers=None, raw=None,
          symbols=False):
    """Returns (result marks, group records, summary, surface). ``aerial_ft``: the aerial's own pixel size;
    ``ground``: 1 where the photo shows the lot's ground or something standing on it that is not a building. ``drone``: the
    drone trace's lines, only when placed lines may follow them (``follow``); ``covers``: 1 under a car, pole or wire.
    ``raw``: the drone trace's strokes as marks, for line keep; ``symbols``: line keep also gets the arrows and symbols the drone saw."""
    size = photo.im.shape[1::-1]

    def inside(p):              # any real stretch of it: a long row line may leave the picture at one end
        u = photo.px(walk(p, 0)[1])
        return ((u > 5) & (u < np.array(size)-5)).all(1).mean() > .1
    off_photo = [m for m in marks if not inside(m['pts'])] if decision is not None else []
    marks = [m for m in marks if inside(m['pts'])]
    if not marks:
        raise ValueError('No mark of the aerial trace falls inside the photo')
    context = multiprocessing.get_context('fork')

    def pool(f, jobs):          # forked per call, so workers see the current surface
        jobs = list(jobs)
        if s.workers < 2 or len(jobs) < 8:
            return [f(j) for j in jobs]
        with ProcessPoolExecutor(s.workers, mp_context=context) as ex:
            return list(ex.map(f, jobs, chunksize=1 if len(jobs) < 80 else 4))
    ids = sorted(m['id'] for m in marks)
    out = set(np.random.default_rng(21).choice(ids, int(len(ids)*s.left_out), replace=False)) if s.left_out else set()
    chosen, check = fit_surface(marks, photo, foot, height, s, out, pool)[2:] if out else (None, None)
    surface, seeds, smooth, _ = fit_surface(marks, photo, foot, height, s, pool=pool, smooth=chosen)
    rows = {r['id']: r for r in pool(_line, [(m, s.radii_ft[-1]) for m in marks if m['kind'] not in GLYPHS and m['aerial']])+pool(
        _arrow, [m for m in marks if m['kind'] == 'arrow']) if r}
    final = {r['id']: r for r in pool(_slide, [(m, s, aerial_ft) for m in marks])}
    records = [judge_group([marks[i] for i in g], rows, surface, s) for g in groups(marks, s)]
    drawn, followed = final, None
    if drone is not None:
        from .follow import follow
        new, followed = follow(marks, final, {i for g in records if g['status'] == 'placed' for i in g['marks']}, drone, photo, covers)
        drawn = {**final, **{i: dict(final[i], pts=p) for i, p in new.items()}}
    if today is not None:
        old = [LineString(m['ground_ft']) for m in today]
        tree = shapely.STRtree(old)
    result, kept = [], set()
    for n, g in enumerate(records):
        g['id'] = f'group-{n+1:02d}'
        if g['status'] == 'unproven' and today is not None:
            for i in g['marks']:
                kept.update(int(j) for j in tree.query(LineString(final[i]['pts']), predicate='dwithin', distance=6.))
            g['kept_today'] = True
            continue
        for i in g['marks']:
            m, f = next(m for m in marks if m['id'] == i), drawn[i]
            pts = surface.push(arrow_outline(m['pts'])) if m['kind'] == 'arrow' else f['pts']
            seen = f['seen'] if f['seen'] is not None else i in rows
            parts = [pts] if ground is None or decision is not None else in_view(
                photo, ground, pts, color=None if m['kind'] in GLYPHS else m['color'])
            if m['kind'] in GLYPHS and sum(map(length, parts)) < .6*length(pts):
                parts = []
            whole = len(parts) == 1 and abs(length(parts[0])-length(pts)) < .2
            if not whole:
                g.setdefault('behind_buildings', {})[i] = round(length(pts)-sum(map(length, parts)), 1)
            for part in [pts] if whole or m['kind'] in GLYPHS and parts else parts:
                result.append(dict(kind=m['kind'], group=m['marking'], group_move=dict(group=g['id'], move_ft=g['move_ft']),
                                   tag='both' if seen else 'aerial-only', sources=[dict(id=i, layer='aerial', source='aerial')],
                                   ground_ft=part.tolist(), drone_share=f['share']))
                if decision is not None:
                    result[-1].update(color=m['color'], aerial_unseen=not m['aerial'])
    placed = [LineString(m['ground_ft']) for m in result]
    if today is not None and kept:
        unproven = {i for g in records if g['status'] == 'unproven' for i in g['marks']}
        kept = {j for j in kept if stands_for(today[j], marks, final) in unproven}
        cover = shapely.union_all(placed).buffer(1.) if placed else shapely.Point(0, 0).buffer(0)
        result.extend(dict(today[j], kept='unproven group') for j in sorted(kept) if old[j].intersection(cover).length < .5*old[j].length)
    if today is not None and decision is None:
        result = better_symbols(result, today, photo)
        # paint only the photo shows (under a tree, a car or a sign on the aerial) keeps today's mark
        placed = [LineString(m['ground_ft']) for m in result]
        cover = shapely.union_all(placed).buffer(1.5)
        glyphs = shapely.union_all([g for g, m in zip(placed, result) if m['kind'] in GLYPHS]).buffer(3.)
        have, open_ = set(kept), bare(photo)      # the vehicle mask is wide: a line beside a car still counts
        for j, m in enumerate(today):
            if j in have or m.get('tag') not in ('both', 'drone-only'):
                continue
            if m['kind'] in GLYPHS:
                extra = not old[j].intersects(glyphs) and not old[j].intersects(cover)
            else:
                extra = old[j].length >= 2 and old[j].intersection(cover).length < .3*old[j].length and any(
                    visible(open_.scan(np.asarray(m['ground_ft'], float), c, .5)) for c in ('yellow', 'blue'))
            if extra:
                result.append(dict(m, kept='only the photo shows it'))
    for n, m in enumerate(result):
        m['id'] = f'line-{n+1:04d}'
        m['photo_px'] = photo.px(np.asarray(m['ground_ft'], float)).tolist()
    keep = None
    if decision is not None:
        from ..line_keep import cut, refine
        refused = [cut(m['id'], m['pts'], decision.camera, 'outside placement frame', 'aerial placement') for m in off_photo]
        extra = today or ()
        if followed and followed['after']:
            from .follow import doubles, without_returns
            before = [np.array(p) for p in followed['before'].values()]
            extra, followed['copies_held_back'] = without_returns(extra, before, [np.array(p) for p in followed['after'].values()])
        seen = None
        if symbols:                 # the prior's own, then any the prior lost
            seen = [m for m in extra if m['kind'] in GLYPHS and m.get('tag') in ('both', 'drone-only')]
            have = {x['id'] for m in seen for x in m['sources']}
            seen += [m for m in raw or () if m['kind'] in GLYPHS and m['id'] not in have]
        refined = refine(dict(marks=result), decision, extra, prior_cuts=refused, drone=raw, symbols=seen,
                         lean=lambda q: np.linalg.norm(q-foot, axis=1)/height)
        result, keep = refined['marks'], refined['line_keep']
        if followed and followed['after']:
            followed['returned_doubles'] = doubles(result, before, followed['after'])
    lines = [f for f in final.values() if f['seen']]
    summary = dict(settings=asdict(s), marks_in_photo=len(marks), seeds=seeds, smooth=smooth, left_out_check=check,
                   drone_visible=len(lines), at_target=sum(f['share'] >= s.target for f in lines),
                   at_target_surface_only=sum(f['ride'] >= s.target for f in lines),
                   median=float(np.median([f['share'] for f in lines])) if lines else None,
                   groups=dict(Counter(g['status'] for g in records)))
    per_line = {i: dict(share=f['share'], surface_only=f.get('ride'), how=f.get('how'), tol_in=None if not f.get('tol_ft') else
                        round(f['tol_ft']*12, 2), seen_ft=f.get('seen_ft')) for i, f in final.items()}
    if keep is not None:
        summary['line_keep'] = keep
    if followed is not None:
        summary['follow_drone'] = followed
    return result, records, dict(summary, lines=per_line), surface


def run(a, photo_im, mask, ground, focal_px, homography, put, decision=None, covers=None):
    """Entry for the magnet switch: writes result.json, ledger.json and magnet_log.json to ``a.out``. ``covers`` turns ``follow`` on."""
    from .convert import one_to_one
    s = Settings()
    doc, converted = one_to_one(json.loads(a.aerial_first.read_text()))
    marks = read_trace(doc)
    foot, height = camera_foot(homography, focal_px, photo_im.shape[1::-1])
    photo = Photo(photo_im, homography, mask)
    today = json.loads(a.prior.read_text())['marks'] if a.prior else None
    drone = None
    if covers is not None:
        from ..magnet.io import read_lines
        drone = read_lines(json.loads(a.drone.read_text()), 'drone')
    raw = None
    if a.keep_drone_trace:          # the list the magnet route gives line keep
        from ..magnet.io import read_lines, retraces
        lines = read_lines(json.loads(a.drone.read_text()), 'drone', grids=not a.explicit_drone_only)
        lines += retraces(json.loads(a.retraces.read_text())) if a.retraces else []
        raw = [dict(id=m.id, kind=m.kind, group=m.group, tag='drone-only', ground_ft=m.pts.tolist(),
                    sources=[dict(id=m.id, layer='drone', source=m.source)]) for m in lines]
    result, records, summary, surface = place(marks, photo, foot, height, s, today, doc.get('feet_per_pixel'), ground, decision, drone, covers,
                                              raw, a.keep_drone_symbols)
    if converted:
        summary['trace_converted'] = converted
    a.out.mkdir(parents=True, exist_ok=True)
    counts = dict(Counter(m['tag'] for m in result))
    keep = summary.pop('line_keep', None)
    if covers is not None:
        print('follow the drone trace:', summary['follow_drone']['ft_by_verdict'], flush=True)
    put(a.out/'result.json', dict(frame_photo_px=a.frame, marks=result, counts=counts, **({'line_keep': keep} if keep else {})))
    put(a.out/'ledger.json', dict(inputs=[dict(id=m['id'], source='aerial') for m in marks], groups=records))
    put(a.out/'magnet_log.json', dict(aerial_first=True, summary=summary, surface=surface.record()))
    print(counts, {k: v for k, v in summary.items() if k not in ('settings', 'lines', 'follow_drone')}, flush=True)
