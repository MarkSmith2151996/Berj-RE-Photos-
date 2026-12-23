"""What only the drone photo shows, handed to line keep on the ``--aerial-first`` route (both parts off by default).

``Copies`` (``--keep-drone-trace``): line keep also gets the raw drone trace, but a drone stroke of a line that is already placed is
never drawn beside it. "Beside" is the magnet's own same-line distance (``same_ft``, 14.4 in) at line keep's own angle, so a copy 7 in
away and one 8 to 11 in away are both refused, and so is one that crosses the placed line at a flat angle. The placed line stays where it
is; ``misses`` lists the stroke and how far off the line sits.

``units`` and ``whole_symbols`` (``--keep-drone-symbols``): an arrow or symbol is kept or refused as one thing, all its strokes or none.
"""
import numpy as np
import shapely
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from ..line_keep import ANGLE, REACH, DirectionIndex, length, path_of, pixels, runs, stroke, walk
from ..magnet.align import Settings as Magnet
from .paint import unit

SAME_FT, COPY_SHARE = Magnet.same_ft, Magnet.drone_overlap     # the magnet's same-line test: this close, for this share of the stroke
MISS_FT = 1/6               # a placed line this close, or within one photo pixel, is right (the rule of ``follow``)
SYMBOLS = 'arrow', 'symbol'
NEAR_FT = 3.                # a placed arrow or symbol this close is the same one (``place.better_symbols``)
STANDS_FT = 12.             # ... and up to here it may be, one for one (``place.stands_for``)
TOUCH_FT = .7               # strokes this close belong together (``place.Settings.touch_ft``)
LEAST_FT = 1.               # a lone stroke, a curb or a wheel stop is narrower than any whole arrow or symbol
STOP_FT = .75, .5, 4.       # the widest and tallest wheel stop, and the least length of one in view: seen at a flat angle its
                            # height adds to its width, so a thing that long must be wider than a stop would look there
READ_FT = .35               # two readings of one stroke lie this close (``line_keep.linked``)


class Copies:
    """The lines already placed, asked where a drone stroke is another copy of one of them."""

    def __init__(self, marks, footprint=None, same_ft=SAME_FT, angle=ANGLE):
        self.footprint, self.same_ft, self.cos = footprint, same_ft, np.cos(np.radians(angle))
        lines = [m for m in marks if stroke(m)]
        self.ids = [m['id'] for m in lines]
        self.paths = [path_of(m) for m in lines]
        s = [walk(p, 0) for p in self.paths]
        self.q = np.vstack([x[1] for x in s]) if s else np.zeros((0, 2))
        self.v = np.vstack([x[2] for x in s]) if s else np.zeros((0, 2))
        self.own = np.repeat(np.arange(len(s)), [len(x[1]) for x in s])
        self.tree = cKDTree(self.q) if s else None

    def read(self, q, v, skip=()):
        """(line beside each sample or -1, feet across to it). Line keep's own reach counts too, so nothing it calls covered is
        missed; past a line's end only that reach does."""
        own, off = np.full(len(q), -1), np.full(len(q), np.nan)
        if self.tree is None:
            return own, off
        skip = {i for i, name in enumerate(self.ids) if name in skip}
        for i, js in enumerate(self.tree.query_ball_point(q, self.same_ft)):
            js = np.array([j for j in js if self.own[j] not in skip], int)
            js = js[np.abs(self.v[js]@v[i]) >= self.cos] if len(js) else js
            if not len(js):
                continue
            d = self.q[js]-q[i]
            across, far = np.abs(d@v[i]), np.linalg.norm(d, axis=1)
            along = np.sqrt(np.maximum(far**2-across**2, 0))
            ok = (far <= REACH) | (along <= .1)
            if ok.any():
                k = np.where(ok, far, np.inf).argmin()
                own[i], off[i] = self.own[js[k]], across[k]
        return own, off

    def off_line(self, q, v, off):
        """Samples whose placed line is not on them: more than 2 in or one photo pixel away."""
        return np.nan_to_num(off) > np.maximum(MISS_FT, self.footprint(q, v) if self.footprint else 0)

    def covered(self, q, v, *_):
        """The samples of one whole stroke that must not be drawn: all that lies beside a placed line and, where most of a leg is a copy
        that stands off its line, the loose ends of that leg too. Where the stroke turns off its own course, at a corner, a bend or a curve,
        it is paint of its own."""
        own, off = self.read(q, v)
        gone = own >= 0
        apart = self.off_line(q, v, off)
        corner = np.flatnonzero(np.abs((v[1:]*v[:-1]).sum(1)) < self.cos)+1
        for a, b in zip(np.r_[0, corner], np.r_[corner, len(q)]):
            on = own[a:b] >= 0
            if on.mean() < COPY_SHARE or on.all() or apart[a:b][on].mean() < .5:
                continue
            course = np.linalg.eigh(v[a:b][on].T@v[a:b][on])[1][:, -1]           # the way across the copied part of the stroke
            turned = np.abs(v[a:b]@course) < np.cos(np.radians(Magnet.same_deg))
            for i, j, _ in runs(turned):                # a hook shorter than the magnet's shortest piece is a slip of the trace
                turned[i:j] &= length(q[a:b][i:j]) >= Magnet.min_piece_ft
            side = np.zeros(b-a)
            for n, i in enumerate(set(own[a:b][on])):
                p, k = self.paths[i], slice(a, b)
                away = np.full(b-a, np.inf)
                for tip, back in ((p[0], p[1]), (p[-1], p[-2])):
                    u = unit(tip-back)
                    far = q[k]-tip
                    away = np.where(far@u > 0, np.minimum(away, np.abs(far@[-u[1], u[0]])), away)
                side = away if n == 0 else np.minimum(side, away)
            gone[a:b] |= (side > REACH) & ~turned
        return gone


def misses(strokes, copies, decision, least_ft=1.):
    """Drone strokes whose line is placed, but not on them: [(stroke, line, feet, distance, painted feet)], worst first."""
    out = []
    for m in strokes:
        if not stroke(m):
            continue
        p = path_of(m)
        _, q, v, step, _ = walk(p, 0)
        own, off = copies.read(q, v)
        far = (own >= 0) & copies.off_line(q, v, off)
        if far.sum()*step < least_ft:
            continue
        ids, n = np.unique(own[far], return_counts=True)
        seen = decision.evidence(p, m.get('color'))[1]
        at = q[far][far.sum()//2]
        out.append(dict(id=m['id'], kind=m['kind'], line=copies.ids[ids[n.argmax()]], ft=round(float(far.sum()*step), 1),
                        off_in=round(float(np.median(off[far]))*12, 1), most_in=round(float(off[far].max())*12, 1),
                        paint_seen_ft=round(float((far & seen).sum()*step), 1), past_7in=bool((off[far] > REACH).any()),
                        at_ft=np.round(at, 2).tolist(), photo_px=np.round(decision.camera.to_photo(at[None])[0], 1).tolist()))
    return sorted(out, key=lambda r: -r['off_in'])


def units(marks):
    """The strokes of each arrow or symbol together: one kind, touching, or of one marking and close by. A second reading of a stroke
    is dropped."""
    marks = [m for m in marks if m['kind'] in SYMBOLS]
    geo = [LineString(path_of(m)) for m in marks]
    parent = list(range(len(marks)))

    def root(a):
        while parent[a] != a:
            a = parent[a]
        return a
    for i, m in enumerate(marks):
        for j in range(i):
            n = marks[j]
            if m['kind'] == n['kind'] and geo[i].distance(geo[j]) <= (NEAR_FT if m['group'] == n['group'] else TOUCH_FT):
                parent[root(i)] = root(j)
    out = {}
    for i, m in enumerate(marks):
        out.setdefault(root(i), []).append(m)
    out = [_once(ms) for ms in out.values()]
    for ms in sorted(out, key=lambda ms: sum(length(path_of(m)) for m in ms)):      # a lone stroke is part of the figure beside it
        near = [(shapely.distance(_lines(ms), _lines(o)), k) for k, o in enumerate(out) if o is not ms and o[0]['kind'] == ms[0]['kind']]
        if near and min(near)[0] <= NEAR_FT and _width(ms) < LEAST_FT:
            out[min(near)[1]] += ms
            out = [o for o in out if o is not ms]
    return out


def _lines(ms):
    return shapely.MultiLineString([path_of(m) for m in ms])


def _width(ms):
    c = _points(ms)
    c = c-c.mean(0)
    return np.ptp(c@np.linalg.svd(c, full_matrices=False)[2].T, axis=0).min()


def _once(marks):
    readings = {}
    for m in marks:
        readings.setdefault(m['group'], []).append(m)
    whole = []                              # a second reading of the whole figure, from another tile of the photo
    for ms in sorted(readings.values(), key=lambda ms: -sum(length(path_of(m)) for m in ms)):
        body = _lines(ms).convex_hull.buffer(.1)
        if all(body.intersection(b).area < .5*body.union(b).area for b, _ in whole):
            whole.append((body, ms))
    marks = [m for m in marks if any(m is k for _, ms in whole for k in ms)]
    kept = []
    for m in sorted(marks, key=lambda m: -length(path_of(m))):
        _, q, v, _, _ = walk(path_of(m), 0)
        solid = [shapely.Polygon(path_of(k)).buffer(.1) for k in kept if k['kind'] == 'arrow' and len(k['ground_ft']) > 3
                 and length(path_of(k)[[0, -1]]) < 1e-6]
        if any(shapely.contains_xy(b, *q.T).mean() > Magnet.drone_duplicate for b in solid):       # the centre line of a drawn outline
            continue
        if not kept or DirectionIndex(path_of(k) for k in kept).covered(q, v, READ_FT).mean() <= Magnet.drone_duplicate:
            kept.append(m)
    return [m for m in marks if any(m is k for k in kept)]


def _points(ms):
    return np.vstack([walk(path_of(m), 0)[1] for m in ms])


def _partners(new, old):
    """{index of a drone unit: (index of the placed one that stands for it, feet between their centres)}, one for one."""
    if not new or not old:
        return {}
    centre = lambda ms: (_points(ms).min(0)+_points(ms).max(0))/2
    a, b = np.array([centre(m) for m in new]), np.array([centre(m) for m in old])
    d = np.linalg.norm(a[:, None]-b[None], axis=2)
    same = np.array([[m[0]['kind'] == n[0]['kind'] for n in old] for m in new])
    d = np.where(same & (d <= STANDS_FT), d, 1e3)
    alone = np.full((len(new), len(new)), STANDS_FT)        # no partner is better than taking a nearer one's
    return {i: (j, float(d[i, j])) for i, j in zip(*linear_sum_assignment(np.hstack([d, alone]))) if j < len(old)}


def whole_symbols(candidates, placed, decision, lean=None, dead=()):
    """(strokes to draw, one record per drone arrow or symbol, the ``dead`` ones they replace). ``placed``: every mark in the result
    that can be painted; ``dead``: arrows and symbols line keep refused; ``lean``: see ``line_keep.refine``."""
    new, old = units(candidates), units(placed)
    ground = shapely.STRtree([_lines(ms) for ms in old]) if old else None
    lines, partner = DirectionIndex(path_of(m) for m in placed if stroke(m)), _partners(new, old)
    keep, records, gone, drawn = [], [], [], {}
    for i, ms in enumerate(new):
        shape = _lines(ms)
        at = _points(ms)
        note = dict(ids=[m['id'] for m in ms], sources=sorted({s['id'] for m in ms for s in m.get('sources', ())}), kind=ms[0]['kind'],
                    at_ft=np.round(at.mean(0), 2).tolist(), photo_px=np.round(decision.camera.to_photo(at.mean(0)[None])[0], 1).tolist())
        near = ground.query_nearest(shape, return_distance=True)[1] if ground is not None else ()
        if len(near) and near[0] <= NEAR_FT:
            note.update(verdict='already placed', off_ft=round(float(near[0]), 2))
        elif i in partner:
            note.update(verdict='already placed, further off', off_ft=round(partner[i][1], 2),
                        stands_for=[m['id'] for m in old[partner[i][0]]])
        else:
            twin = next((k for k, s in drawn.items() if s.distance(shape) <= TOUCH_FT), None)
            why, reads = refuse(ms, lines, decision, lean) if twin is None else ('refused: a second reading of one that is kept', None)
            note.update(verdict=why or 'kept', **({'strength': reads} if reads else {}))
            if not why:
                decision.open_symbol(np.array(shape.convex_hull.buffer(TOUCH_FT).exterior.coords))
                keep += ms
                drawn[i] = shape
                gone += [m for m in dead if m['kind'] == ms[0]['kind'] and shape.distance(LineString(path_of(m))) <= NEAR_FT]
        records.append(note)
    return keep, records, gone


def refuse(ms, lines, decision, lean=None):
    """(why this arrow or symbol must not be drawn, or '', and its paint strength by colour)."""
    paths = [path_of(m) for m in ms]
    q, v = (np.vstack(x) for x in zip(*(walk(p, 0)[1:3] for p in paths)))
    c = q-q.mean(0)
    axes = np.linalg.svd(c, full_matrices=False)[2]
    long, short = np.ptp(c@axes.T, axis=0)
    stop = 0 if lean is None or long < STOP_FT[2] else STOP_FT[0]+STOP_FT[1]*float(np.median(lean(q)))
    if short < max(LEAST_FT, stop):
        return 'refused: too narrow for a whole arrow or symbol', None
    if lines.covered(q, v).mean() > .5:
        return 'refused: these strokes are already drawn as lines', None
    xy = decision.camera.to_photo(q)
    if pixels(decision.hard, xy, outside=True)[0].mean() > .1:
        return 'refused: on a curb, wheel stop, building or other closed ground', None
    ground = decision.base | decision.pad | (decision.unsure if decision.named else decision.base)
    if pixels(ground, xy)[0].mean() < .9:
        return 'refused: not on the lot', None
    return decision.symbol_paint(paths, axes[0], q.mean(0))
