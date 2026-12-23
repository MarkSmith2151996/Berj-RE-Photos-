"""Let a placed line follow the drone trace's own stroke of the same line, by a few inches (off by default).

The height surface is smooth and the slide after it is one offset for the whole line, so a line that crosses a dip can sit a few
inches off its paint for part of its length. The drone trace was drawn on the photo itself. Where it has a stroke of the same line
(the magnet's own same-line test) a little to one side, that stretch bends gently onto the stroke and eases back.

Nothing moves unless the stretch passes every test in ``judge``; each refusal is logged with its reason. Far ground and refused stretches of
the same line are held still. Lines that meet stay met: an end that stood on a moved line slides along its own direction, and a move
that would still open a join, or make an even hatch uneven, is dropped. A stroke with a real corner is handled as one line per leg.
"""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

import numpy as np
import shapely
from shapely.geometry import LineString

from ..magnet.align import Line, Settings as Magnet
from ..magnet.io import LINE_KINDS
from ..magnet.merge import direction_match, indexed, length, same_line, samples
from .paint import turn, unit


@dataclass(frozen=True)
class Settings:
    least_ft: float = 2/12          # closer than this, or one photo pixel, is already right
    most_ft: float = 9/12           # further away it may be another line
    score: float = .95              # a line that scores this on its own paint is left alone
    pixel_ft: float = 4/12          # one photo pixel may cover the paint's own width, no more: near and middle distance
    beside: float = .5              # a rival counts when it runs beside this share of the stretch
    read: float = .6                # share of the open stretch on which the photo must show paint at the stroke
    step_ft: float = .5
    ease_deg: float = 2.            # how sharply a line may bend away from its old course
    gap_ft: float = 1/12            # a join may open by this much
    touch_ft: float = .7            # an end this close to another stroke stands on it (place.Settings.touch_ft)
    square_deg: float = 20.         # flatter than this, two touching strokes are pieces of one line


def rail(p, step):
    """(distance, points, directions, left normals) along a stroke, both ends included."""
    p = np.asarray(p, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, d[-1], max(2, int(np.ceil(d[-1]/step))+1))
    q = np.array([np.interp(t, d, c) for c in p.T]).T
    u = unit(np.gradient(q, axis=0))
    return t, q, u, turn(u)


def across(q, u, n, path, reach, cos):
    """Feet to the left from each point ``q`` to a same-way stroke; nan where it does not run beside that point."""
    x = rail(path, .05)
    v = x[1][None]-q[:, None]
    o = (v*n[:, None]).sum(2)
    ok = (np.abs((v*u[:, None]).sum(2)) <= .06) & (np.abs(o) <= reach) & (np.abs(u@x[2].T) >= cos)
    j, k = np.where(ok, np.abs(o), np.inf).argmin(1), np.arange(len(q))        # the nearest side of a stroke that passes twice
    return np.where(ok[k, j], o[k, j], np.nan)


def whole(rows, near_ft):
    """[(id, offsets)] of strokes beside a stretch, with in-line pieces of one painted line counted together."""
    rows = [(i, o) for i, o in rows if np.isfinite(o).any()]
    mid = np.array([np.nanmedian(o) for _, o in rows])
    out = []
    for n, (i, _) in enumerate(rows):
        same = np.array([rows[m][1] for m in np.flatnonzero(np.abs(mid-mid[n]) <= near_ft)])
        some = np.isfinite(same).any(0)
        o = np.full(same.shape[1], np.nan)
        o[some] = np.nanmedian(same[:, some], axis=0)
        out.append((i, o))
    return out


def runs(v):
    e = np.flatnonzero(np.diff(np.r_[False, v, False]))
    return list(zip(e[::2], e[1::2]))


def strokes(drone, ms):
    """The drone trace's lines as the magnet uses them: a repeat of a longer stroke of its kind is dropped."""
    drone = [m for m in drone if not m.glyph]
    caches, kept = {m: samples(m, ms) for m in drone}, defaultdict(list)
    for m in sorted(drone, key=lambda m: -length(m.pts)):
        if kept[m.kind]:
            tree, angles, _ = indexed(kept[m.kind], caches)
            dist, j = tree.query(caches[m][0])
            if ((dist < ms.same_ft) & direction_match(caches[m][1], angles[j], ms)).mean() > ms.drone_duplicate:
                continue
        kept[m.kind].append(m)
    kept = {k: v for k, v in kept.items() if v}
    return kept, {k: indexed(v, caches) for k, v in kept.items()}, caches


def bend(t, anchors, target, held, s):
    """Smooth sideways move along a line: through ``target`` at the ``anchors``, still where ``held``, easing back to nothing
    everywhere else."""
    h = t[1]-t[0]
    ease = max(4., .64*np.abs(target[anchors]).max()/np.tan(np.radians(s.ease_deg)))
    pull = np.where(held, 25., np.where(anchors, 1., .02))
    d2 = np.diff(np.eye(len(t)), 2, axis=0)/h**2 if len(t) > 2 else np.zeros((1, len(t)))
    a = np.diag(pull)+.02*(ease/np.sqrt(2))**4*d2.T@d2
    return np.linalg.solve(a, pull*np.where(anchors & ~held, target, 0.))


def judge(line, color, share, photo, covers, drone, kept, kd, caches, others, s, ms):
    """The stretches of one line that may follow its drone stroke: (move at each rail step or None, receipts)."""
    notes = []
    say = lambda verdict, ft, move, at, **more: notes.append(dict(id=line.id, verdict=verdict, ft=round(float(ft), 1),
                                                                 off_in=round(float(move)*12, 1), at_ft=np.round(at, 2).tolist(), **more))
    if line.kind not in kd:
        return None, notes
    good = same_line(line, kd, kept, caches, ms)[1]
    if not good:
        return None, notes
    t, q, u, n = rail(line.pts, s.step_ft)
    h, cos = t[1]-t[0], np.cos(np.radians(ms.same_deg))
    pixel = photo.footprint(q, n)
    tol = np.maximum(s.least_ft, pixel)
    near = LineString(line.pts).buffer(2*s.most_ft+max(s.least_ft, s.pixel_ft)+.1)     # a rival can lie on the stroke's far side
    beside = {d: across(q, u, n, d.pts, ms.same_ft, cos) for d in drone if near.intersects(LineString(d.pts))}
    own = np.array([beside[d] for d in good])
    pick = np.where(np.isnan(own), 9., np.abs(own)).argmin(0)
    off = own[pick, np.arange(len(t))]
    anchors, target, held = np.zeros(len(t), bool), np.zeros(len(t)), pixel > s.pixel_ft
    for a, b in runs(np.abs(np.nan_to_num(off)) > tol):
        k = np.arange(a, b)
        ft, mid = (b-a-1)*h, q[(a+b)//2]
        if ft < ms.min_piece_ft:
            continue
        move, margin = float(np.median(off[k])), float(np.median(tol[k]))
        if share is not None and share >= s.score:
            say('left alone: the line already scores 95% on its own paint', ft, move, mid, share=round(share, 3))
            continue
        held[k] = True                      # until the stretch passes
        if (np.abs(off[k]) > s.most_ft).any():
            say('refused: the drone stroke is more than 9 in away', ft, move, mid)
            continue
        if (pixel[k] > s.pixel_ft).any():
            far = pixel[k] > s.pixel_ft
            say('refused: too far, one photo pixel covers more than 4 in', far.sum()*h, move, mid, pixel_in=round(float(np.median(pixel[k]))*12, 1))
            k = k[~far]
            if (len(k)-1)*h < ms.min_piece_ft:
                continue
            move, margin, ft = float(np.median(off[k])), float(np.median(tol[k])), (len(k)-1)*h
        at = q[k]+off[k, None]*n[k]
        xy = np.rint(photo.px(at)).astype(int)
        inside = ((xy >= 0) & (xy < np.array(photo.im.shape[1::-1]))).all(1)
        xy = np.where(inside[:, None], xy, 0)
        clear = inside & ~(covers[xy[:, 1], xy[:, 0]] > 0)
        if (clear.sum()-1)*h < ms.min_piece_ft or clear.mean() < s.read:
            say('refused: the drone stroke lies under a car, pole or wire', ft, move, mid, open_share=round(float(clear.mean()), 2))
            continue
        x = photo.scan(at, color, .4, .65)
        seen = np.interp((k-k[0])*h, x['t'], (x['seen'] & (np.abs(x['offset']) <= np.maximum(s.least_ft, photo.footprint(x['q'], x['v'])))).astype(float)) >= .5
        if seen[clear].mean() < s.read:
            say('refused: the photo shows no readable paint at the drone stroke', ft, move, mid, read_share=round(float(seen[clear].mean()), 2))
            continue
        ours, rival = float(np.median(np.abs(off[k]))), None
        lines = [(m.id, across(at, u[k], n[k], m.pts, 2*ms.same_ft, cos)) for m in others
                 if m is not line and near.intersects(LineString(m.pts))]
        for i, d in whole(lines, s.least_ft):
            if np.isfinite(d).mean() >= s.beside and np.nanmedian(np.abs(d))-ours <= margin:
                rival = i, float(np.nanmedian(np.abs(d))), 'line'
        for i, o in whole([(d.id, o[k]) for d, o in beside.items()], s.least_ft):
            both = np.isfinite(o)
            if both.mean() >= s.beside and np.median(np.abs(o[both]-off[k][both])) > margin and np.median(np.abs(o[both]))-ours <= margin:
                rival = i, float(np.median(np.abs(o[both]))), 'drone stroke'
        if rival:
            say(f'refused: another parallel {rival[2]} matches about as well', ft, move, mid, rival=rival[0], rival_off_in=round(rival[1]*12, 1),
                margin_in=round(margin*12, 1))
            continue
        k = k[clear]
        held[k[0]:k[-1]+1] = pixel[k[0]:k[-1]+1] > s.pixel_ft
        anchors[k], target[k] = True, off[k]
        say('moved', ft, move, mid, stroke=sorted({good[i].id for i in pick[k]}), share=None if share is None else round(share, 3))
    if not anchors.any():
        return None, notes
    moved = anchors.copy()
    along = np.isfinite(off) & (np.abs(np.nan_to_num(off)) <= tol) & ~held          # already right: ease along the stroke itself
    anchors[along], target[along] = True, off[along]
    move = bend(t, anchors, target, held, s)
    miss = np.abs(move-target)[moved]
    if (np.abs(np.gradient(move, t)).max() > np.tan(np.radians(2*s.ease_deg)) or np.percentile(miss, 90) > np.median(tol[moved])
            or np.abs(move).max() > s.most_ft+.02 or (np.abs(move) > tol)[held].any()):
        for r in notes:
            if r['verdict'] == 'moved':
                r['verdict'] = 'refused: no smooth bend fits the stroke and leaves the rest of the line in place'
        return None, notes
    return move, notes


def shifted(line, move, s):
    """The stroke after a sideways move. A move that is itself straight keeps a two-point line straight."""
    t, q, _, n = rail(line.pts, s.step_ft)
    out = q+move[:, None]*n
    flat = np.abs(move-np.interp(t, t[[0, -1]], move[[0, -1]])).max() < .02
    if flat and len(line.pts) == 2:
        return out[[0, -1]]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line.pts, axis=0), axis=1))]
    keep = np.unique(np.r_[np.arange(0, len(t), 3), len(t)-1, [np.abs(t-v).argmin() for v in d]])
    return out[keep]


def joins(lines, s):
    """[(line, end, other)]: ends that stand on another stroke."""
    geo = [LineString(m.pts) for m in lines]
    tree, out = shapely.STRtree(geo), []
    for i, m in enumerate(lines):
        for e in (0, -1):
            out += [(m.id, e, lines[j].id) for j in tree.query(shapely.Point(m.pts[e]), predicate='dwithin', distance=s.touch_ft) if j != i]
    return out


def reach(p, e, other, s):
    """(feet the end ``e`` of ``p`` must run on along its own direction to meet the course of ``other``, or None when the two are
    nearly in line; sideways feet between them there)."""
    end = p[e]
    along = unit(end-p[1 if e == 0 else -2])
    g = LineString(other)
    at = g.project(shapely.Point(end))
    a, b = (np.array(g.interpolate(np.clip(at+k, 0, g.length)).coords[0]) for k in (-.5, .5))
    v = unit(b-a)
    side = float((a-end)@turn(v))
    slope = float(along@turn(v))
    return (None if abs(slope) < np.sin(np.radians(s.square_deg)) else side/slope), side


def run_on(p, e, ft):
    """A stroke with its end ``e`` run on by ``ft`` along its own direction, or cut back along itself."""
    p = np.asarray(p, float) if e else np.asarray(p, float)[::-1]
    if ft < 0:
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        t = np.r_[d[d < d[-1]+ft-1e-6], d[-1]+ft]
        p = np.array([np.interp(t, d, c) for c in p.T]).T
    else:
        p = np.vstack([p[:-1], p[-1]+ft*unit(p[-1]-p[-2])])
    return p if e else p[::-1]


def uneven(members, moves, s, same_deg=10.):
    """Would the moves change the gap between two neighbours of an evenly spaced hatch? Each direction of a hatch is one hatch."""
    way = [unit(m.pts[-1]-m.pts[0]) for m in members]
    left = set(range(len(members)))
    while left:
        d = way[min(left)]
        arm = [i for i in left if abs(way[i]@d) > np.cos(np.radians(same_deg))]
        left -= set(arm)
        if len(arm) < 3 or not any(members[i].id in moves for i in arm):
            continue
        at = np.array([np.asarray(shapely.line_interpolate_point(LineString(members[i].pts), .5, normalized=True).coords[0]) for i in arm])@turn(d)
        order = np.argsort(at)
        row = np.r_[0, np.cumsum(np.diff(at[order]) > s.touch_ft)]             # in-line pieces of one stripe are one place in the row
        if row[-1] < 2:
            continue
        pitch = np.diff([at[order][row == r].mean() for r in range(row[-1]+1)])
        even = np.abs(pitch-np.median(pitch)) <= 2*s.least_ft

        def push(i, f):
            v, sign = moves.get(members[i].id), np.sign(way[i]@d)
            return 0. if v is None else sign*float(np.interp(f if sign > 0 else 1-f, np.linspace(0, 1, len(v)), v))
        for f in np.linspace(.05, .95, 19):
            by = [np.array([push(arm[k], f) for k in order[row == r]]) for r in range(row[-1]+1)]
            wide = np.array([max(abs(x-y) for x in g for y in h) for g, h in zip(by[:-1], by[1:])])
            if even.sum() >= 2 and (wide[even] > s.gap_ft).any():
                return True
    return False


def settle(lines, moves, s):
    """Keep joins shut and hatches even: ({id: new points}, [(id, reason)] dropped, ids whose ends followed a neighbour)."""
    by, dropped = {m.id: m for m in lines}, []
    touch = joins(lines, s)
    gap = lambda p, e, other: shapely.Point(p[e]).distance(LineString(other))
    hatch = defaultdict(list)
    for m in lines:
        if m.kind == 'stripe':
            hatch[m.group].append(m)
    while True:                 # a dropped move can upset a hatch or a corner that was fine before: start over after each
        bad = next((members for members in hatch.values() if uneven(members, moves, s)), None)
        if bad:
            for m in bad:
                if m.id in moves:
                    del moves[m.id]
                    dropped.append((m.id, 'refused: the move would make an even hatch uneven'))
            continue
        new = {i: shifted(by[i], v, s) for i, v in moves.items()}
        path = lambda i: new[i] if i in new else by[i].pts
        slide, bad = {}, None
        mine = [(i, e, j) for i, e, j in touch if i in moves or j in moves]
        for i, e, j in mine:
            (r0, side0), (r1, side1) = reach(by[i].pts, e, by[j].pts, s), reach(path(i), e, path(j), s)
            if r0 is None or r1 is None:
                if abs(side1-side0) > s.gap_ft:
                    bad = i, j, 'refused: the move would put a step where two pieces of one line meet'
            elif abs(r1-r0) > s.gap_ft:
                if abs(r1-r0) > s.most_ft or length(path(i))+r1-r0 < 1:
                    bad = i, j, 'refused: the move would pull apart a shared corner or a row\'s divider'
                elif (i, e) not in slide or abs(r1-r0) > abs(slide[i, e]):
                    slide[i, e] = r1-r0
            if bad:
                break
        if not bad:
            for (i, e), ft in slide.items():
                new[i] = run_on(path(i), e, ft)
            bad = next(((i, j, 'refused: the move would pull apart a shared corner or a row\'s divider') for i, e, j in mine
                        if gap(path(i), e, path(j)) > gap(by[i].pts, e, by[j].pts)+s.gap_ft), None)
        if not bad:
            return new, dropped, sorted({i for i, _ in slide if i not in moves})
        out = max((k for k in bad[:2] if k in moves), key=lambda k: np.abs(moves[k]).max())
        del moves[out]
        dropped.append((out, bad[2]))


def legs(line, s):
    """A stroke with a real corner as one line per leg, sharing the corner; a curve or a straight line stays whole."""
    p = line.pts
    v = unit(np.diff(p, axis=0))
    cuts = [0, *(k+1 for k in range(len(v)-1) if v[k]@v[k+1] < np.cos(np.radians(s.square_deg))), len(p)-1]
    if len(cuts) == 2:
        return [line]
    return [Line(f'{line.id}#{n+1}', line.kind, line.group, p[a:b+1], line.source) for n, (a, b) in enumerate(zip(cuts[:-1], cuts[1:]))]


def follow(marks, final, placed, drone, photo, covers, s=Settings(), ms=Magnet()):
    """({mark id: new stroke}, log). ``placed``: ids of marks in groups the photo proved; ``covers``: 1 under a car, pole or wire;
    ``drone``: the drone trace as ``magnet.io.read_lines`` gives it."""
    own = [Line(m['id'], m['kind'], m['marking'], np.asarray(final[m['id']]['pts'], float), 'aerial') for m in marks if m['kind'] in LINE_KINDS]
    parts = {m.id: legs(m, s) for m in own}
    others = [p for v in parts.values() for p in v]                 # a line of a refused group is a rival too, but never moves
    lines, of = [p for i, v in parts.items() if i in placed for p in v], {p.id: i for i, v in parts.items() for p in v}
    drone = [p for m in drone if not m.glyph for p in legs(m, s)]
    kept, kd, caches = strokes(drone, ms)
    caches.update((m, samples(m, ms)) for m in lines)
    moves, notes, color = {}, [], {m['id']: m['color'] for m in marks}
    for m in lines:
        move, said = judge(m, color[of[m.id]], final[of[m.id]]['share'], photo, covers, drone, kept, kd, caches, others, s, ms)
        notes += said
        if move is not None:
            moves[m.id] = move
    new, dropped, ends = settle(lines, moves, s)
    for i, why in dropped:
        for r in notes:
            if r['id'] == i and r['verdict'] == 'moved':
                r['verdict'] = why
    feet = Counter()
    for r in notes:
        feet[r['verdict']] += r['ft']
    out, old = {}, {m.id: m.pts for m in own}
    for i in dict.fromkeys(of[k] for k in new):                     # legs back to one stroke; both moved their shared corner there
        p = [new.get(k.id, k.pts) for k in parts[i]]
        out[i] = np.vstack([p[0][:-1], *(x for a, b in zip(p[:-1], p[1:]) for x in ((a[-1:]+b[:1])/2, b[1:-1])), p[-1][-1:]]) if len(p) > 1 else p[0]
    log = dict(settings=asdict(s), lines_judged=len(lines), lines_moved=sorted({of[k] for k in moves}),
               ends_followed=sorted({of[k] for k in ends}-{of[k] for k in moves}),
               ft_by_verdict={k: round(v, 1) for k, v in feet.most_common()}, stretches=notes,
               before={i: old[i].tolist() for i in out}, after={i: np.asarray(p).tolist() for i, p in out.items()},
               largest_move_in={i: round(max(float(np.abs(v).max()) for k, v in moves.items() if of[k] == i)*12, 1) for i in {of[k] for k in moves}})
    return out, log


def without_returns(today, old, new):
    """Today's marks without the stretches that lay under a line's old course and no longer lie under its new one, so that a copy
    the moved line used to cover cannot come back beside it."""
    from ..line_keep import DirectionIndex, piece, stroke, walk
    was, now = DirectionIndex(old), DirectionIndex(new)
    out, gone = [], []
    for m in today:
        if not stroke(m):
            out.append(m)
            continue
        p = np.asarray(m['ground_ft'], float)
        _, q, v, step, _ = walk(p, 0)
        back = was.covered(q, v) & ~now.covered(q, v)
        if not back.any():
            out.append(m)
            continue
        gone.append(dict(id=m['id'], ft=round(float(back.sum()*step), 1)))
        out += [dict(m, ground_ft=piece(p, a*step, min(b*step, length(p))).tolist()) for a, b in runs(~back) if (b-a)*step >= 1]
    return out, gone


def doubles(result, old, moved_ids, reach_ft=1.2):
    """Kept strokes that run beside the old course of a moved line for most of their length: a copy that came back."""
    from ..line_keep import DirectionIndex, stroke, walk
    was = DirectionIndex(old)
    out = []
    for m in result:
        if stroke(m) and m.get('kept') and not {x.get('id') for x in m.get('sources', ())} & set(moved_ids):
            _, q, v, step, _ = walk(np.asarray(m['ground_ft'], float), 0)
            if was.covered(q, v, reach_ft, 10.).mean() > .6:
                out.append(dict(id=m['id'], ft=round(float(len(q)*step), 1), kept=m['kept']))
    return out
