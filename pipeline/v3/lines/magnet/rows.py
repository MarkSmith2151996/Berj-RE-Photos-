"""Row follow (RE-086): a row moves as one piece onto the lines the drone sees in it.

Runs once per aerial group (`Line.group`, the groups `align()` fits) after the RE-080 group pose and before the join
draws. The evidence is the join's own: for each line, its same-line drone pieces and, per straight segment, the join's
length-weighted fit of them (`merge.segment_fits`). The decision for a group is one of:

- 'row moved': two or more seen lines. One rigid move (shift and turn, plus stretch along the row within `stretch`
  when the seen lines are spread along it) maps the group's aerial lines onto their drone fits. Taken only when every
  seen line then lies within `row_agree_ft` and `row_agree_deg` of its own fit, and the group's total pose from the
  aerial stays within `row_follow_max_ft` and `max_angle_deg`.
- 'row shifted': exactly one seen line. A shift only (no turn); with one straight line that is a shift along its
  normal. The total shift from the aerial stays within the group's RE-080 cap (`row_cap_ft`, or `zone_cap_ft`).
- 'refused by paint': the move lowers the magnet's own paint support (`align.score`) by more than `paint_loss`.
- 'unchanged': anything else, with the reason.

Only the fit pool's drone strokes count as evidence (the RE-080 held-out strokes stay out, as in the pose fit), so the
held-out distance stays an independent check of the moved rows."""
from dataclasses import replace

import numpy as np

from .align import dens, groups, score, transform

MOVES = ('row moved', 'row shifted')


def unit(v):
    return v/np.linalg.norm(v)


def frame(lines, s):
    """Pivot (vertex mean, as in fit_group) and row axis: principal direction of the lines' centres, or the longest
    chord when the centres do not spread."""
    pivot = np.vstack([m.pts for m in lines]).mean(axis=0)
    centres = np.array([dens(m.pts, s.sample_ft).mean(axis=0) for m in lines])
    if len(lines) >= 2 and np.ptp(centres, axis=0).max() > s.epsilon:
        x = centres-centres.mean(axis=0)
        return pivot, np.linalg.eigh(x.T@x)[1][:, -1]
    longest = max((m.pts for m in lines), key=lambda p: np.linalg.norm(p[-1]-p[0]))
    return pivot, unit(longest[-1]-longest[0])


def misfit(items, pivot, axis, pose):
    """Per item, after the pose: the larger perpendicular distance of its drone extent's two ends from the moved aerial
    segment, and the angle between the moved segment and the drone fit."""
    out = []
    for it in items:
        a, b = transform(np.array([it['p0'], it['p1']]), pivot, axis, pose)
        v = unit(b-a)
        off = (it['ends']-a)@np.array([-v[1], v[0]])
        out.append((float(np.abs(off).max()), float(np.degrees(np.arccos(min(1., abs(v@it['u'])))))))
    return out


def turn_of(items):
    """Length-weighted mean signed angle from each seen aerial segment to its drone fit (degrees)."""
    d = []
    for it in items:
        v = unit(it['p1']-it['p0'])
        d.append(np.degrees(np.arctan2(v[0]*it['u'][1]-v[1]*it['u'][0], v@it['u'])))
    d = (np.asarray(d)+90) % 180-90
    w = np.array([it['weight'] for it in items])
    return float((d*w).sum()/w.sum())


def solve(items, pivot, axis, s, *, turn, stretch):
    """The rigid move onto the seen lines' drone fits. The turn is the length-weighted mean angle from each seen aerial
    segment to its fit (one turn for the whole group). After the turn, a least-squares shift (and stretch along the row
    when allowed, bounded by `stretch`) puts the drone extent ends of every seen segment on its moved aerial segment,
    each segment weighted by its drone length. Only shift directions the seen lines pin are used: when all seen
    lines run within same_deg of one direction, the shift along them is left at zero, as the drone pieces say nothing
    about it."""
    th = turn_of(items) if turn else 0.
    rows, rhs, wts = [], [], []
    for it in items:
        a, b = transform(np.array([it['p0'], it['p1']]), pivot, axis, (0., 0., th, 0.))
        v = unit(b-a)
        n = np.array([-v[1], v[0]])
        for q in it['ends']:
            rows.append([*n, ((q-pivot)@axis)*(axis@n)])
            rhs.append((q-a)@n)
            wts.append(it['weight']/2)
    A, y, w = np.asarray(rows), np.asarray(rhs), np.sqrt(wts)
    val, vec = np.linalg.eigh((A[:, :2]*w[:, None]**2).T@A[:, :2])
    basis = vec[:, val > np.sin(np.radians(s.same_deg))**2*val.max()]   # pinned shift directions

    def fit(sigma, use):
        cols = [A[:, :2]@basis] + ([A[:, 2:]] if use else [])
        M = np.hstack(cols)
        x = np.linalg.lstsq(M*w[:, None], (y-sigma*A[:, 2])*w, rcond=None)[0]
        return basis@x[:basis.shape[1]], (x[-1] if use else sigma)

    shift, sigma = fit(0., stretch)
    if abs(sigma) > s.stretch:
        shift, sigma = fit(float(np.sign(sigma)*s.stretch), False)
    return float(shift[0]), float(shift[1]), float(th), float(sigma)


def paint(lines, evidence, s):
    pts = {k: np.vstack([dens(m.pts, s.sample_ft) for m in v]) for k, v in groups(lines, 'kind').items()}
    return float(score(pts, {}, evidence, s)[1])


def decide(lines, items, prior, zone, evidence, s):
    """One group's action. `lines`: its non-glyph lines in the RE-080 pose (untrimmed); `items`: evidence per seen
    segment (line, p0, p1, u, ends, weight); `prior`: the RE-080 applied pose."""
    pivot, axis = frame(lines, s)
    seen = list(dict.fromkeys(it['line'] for it in items))
    entry = dict(action='unchanged', seen_lines=seen, pivot=pivot.tolist(), axis=axis.tolist(),
                 applied=dict(dx_ft=0., dy_ft=0., rotation_deg=0., stretch=0.))
    if len(lines) < 2:
        return dict(entry, reason='single-line group: no row-mates to keep parallel; the join draws it as in RE-085')
    if not seen:
        return dict(entry, reason='no seen line (no same-line drone piece of at least min_piece_ft in the fit pool)')
    several = len(seen) >= 2
    spread = False
    if several:
        t = lambda pts: (pts-pivot)@axis
        row = np.concatenate([t(dens(m.pts, s.sample_ft).mean(axis=0, keepdims=True)) for m in lines])
        own = np.concatenate([t(((it['p0']+it['p1'])/2)[None]) for it in items])
        spread = bool(np.ptp(row) > s.epsilon and np.ptp(own) >= s.row_stretch_spread*np.ptp(row))
    pose = solve(items, pivot, axis, s, turn=several, stretch=spread)
    fit = misfit(items, pivot, axis, pose)
    per_line = {}
    for it, (off, ang) in zip(items, fit):
        o, a = per_line.get(it['line'], (0., 0.))
        per_line[it['line']] = (max(o, off), max(a, ang))
    total = np.hypot(prior['dx_ft']+pose[0], prior['dy_ft']+pose[1])
    turned = prior['rotation_deg']+pose[2]
    corners = np.vstack([m.pts for m in lines])
    reach = float(np.linalg.norm(transform(corners, pivot, axis, pose)-corners, axis=1).max())
    entry.update(candidate=dict(zip(('dx_ft', 'dy_ft', 'rotation_deg', 'stretch'), map(float, pose))),
                 stretch_allowed=spread, shift_ft=float(np.hypot(*pose[:2])), turn_deg=float(pose[2]),
                 max_point_move_ft=reach, total_shift_ft=float(total), total_turn_deg=float(turned),
                 seen_after=[dict(line=k, offset_ft=round(o, 3), angle_deg=round(a, 2)) for k, (o, a) in per_line.items()])
    if several:
        bad = [k for k, (o, a) in per_line.items() if o > s.row_agree_ft+s.epsilon or a > s.row_agree_deg+s.epsilon]
        if bad:
            return dict(entry, reason=f'seen lines disagree: {", ".join(bad)} not within {s.row_agree_ft} ft and '
                                      f'{s.row_agree_deg} deg of its own drone fit after the best row move')
        if total > s.row_follow_max_ft+s.epsilon or abs(turned) > s.max_angle_deg+s.epsilon:
            return dict(entry, reason=f'move past the max: {total:.2f} ft and {turned:.2f} deg from the aerial '
                                      f'(limits {s.row_follow_max_ft} ft, {s.max_angle_deg} deg)')
    else:
        cap = s.zone_cap_ft if zone else s.row_cap_ft
        if total > cap+s.epsilon:
            return dict(entry, reason=f'one-line shift past the cap: {total:.2f} ft from the aerial (cap {cap} ft)')
    moved = [replace(m, pts=transform(m.pts, pivot, axis, pose)) for m in lines]
    before, after = paint(lines, evidence, s), paint(moved, evidence, s)
    entry.update(paint_before=before, paint_after=after)
    if after < before-s.paint_loss:
        return dict(entry, action='refused by paint',
                    reason=f'paint support {before:.3f} -> {after:.3f} (more than paint_loss {s.paint_loss} lower)')
    entry['applied'] = entry['candidate']
    return dict(entry, action='row moved' if several else 'row shifted',
                reason=f'{len(seen)} seen line{"s" if several else ""}')


def place(m, entry):
    """A line moved by its group's row pose (or unchanged)."""
    if entry is None or entry['action'] not in MOVES:
        return m
    p = entry['applied']
    pose = (p['dx_ft'], p['dy_ft'], p['rotation_deg'], p['stretch'])
    return replace(m, pts=transform(m.pts, np.asarray(entry['pivot']), np.asarray(entry['axis']), pose))


def apply(lines, log):
    """Every line in its group's row pose, from the magnet log (non-glyph lines only, as align moves them)."""
    return [m if m.glyph else place(m, log.get(m.group, {}).get('row_follow')) for m in lines]


def fine_tune(line, ref, points, s):
    """A joined line in a moved row keeps its own drone fit only when that fit lies within fine_tune_ft (over the drone
    extent) and fine_tune_deg of the row pose; otherwise it is drawn on the row pose. Returns (line, stats, kept)."""
    (c, u), (p0, v) = line, ref
    t = (np.vstack(points)-c)@u
    ends = c+np.outer([t.min(), t.max()], u)
    off = float(np.abs((ends-p0)@np.array([-v[1], v[0]])).max())
    ang = float(np.degrees(np.arccos(min(1., abs(u@v)))))
    kept = off > s.fine_tune_ft+s.epsilon or ang > s.fine_tune_deg+s.epsilon
    return ((p0, v) if kept else line), dict(offset_ft=round(off, 3), angle_deg=round(ang, 2)), kept
