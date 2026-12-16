"""Fit a single bounded pose to each aerial group using typed drone and photo evidence."""
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Settings:
    row_cap_ft: float = 1.5
    zone_cap_ft: float = 4.
    turn_deg: float = 3.
    stretch: float = .02
    coarse_step_ft: float = .5
    fine_span_ft: float = .75
    fine_step_ft: float = .125
    fine_angle_step_deg: float = 1.
    pull_ft: float = .6
    accept_gain: float = .02
    paint_loss: float = .01
    min_drone_agreement: float = .3
    drone_weight: float = .7
    paint_weight: float = .3
    holdout_share: float = .25
    holdout_seed: int = 11
    holdout_step_ft: float = .5
    holdout_reach_ft: float = 4.
    tree_step_ft: float = .2
    sample_ft: float = .25
    pose_batch: int = 48
    epsilon: float = 1e-9
    same_ft: float = 1.2
    same_deg: float = 10.
    aerial_overlap: float = .4
    drone_overlap: float = .6
    zone_overlap: float = .5
    drone_duplicate: float = .8
    min_fill_ft: float = 1.5
    # Merge rule (RE-085). 'join': an aerial line with a same-line drone piece of at least min_piece_ft is drawn once,
    # on a length-weighted straight fit of its drone pieces, per straight segment. 'split': the RE-080..RE-084 rule
    # (drone piece at the drone position, uncovered aerial stretches as fill at the aerial position).
    merge_rule: str = 'join'
    min_piece_ft: float = 1.5
    max_angle_deg: float = 10.
    straight_tol_ft: float = .25
    link_gap_ft: float = 3.
    # Join angle (RE-087). 'row': a joined line whose group has row-mates keeps its group's pose angle (the RE-080 pose,
    # or the RE-086 row pose where the row moved); its drone pieces set only its offset across the line, from a
    # length-weighted fit at that fixed angle. A line alone in its group keeps the drone fit's angle. 'drone': every
    # joined line on its drone fit's angle, the RE-085/RE-086 behaviour.
    join_angle: str = 'row'
    # Row follow (RE-086, rows.py). Before the join draws, a group whose lines the drone sees moves as one piece:
    # two or more seen lines that agree (each within row_agree_ft and row_agree_deg of its own drone fit after the
    # move) give one shift and turn, up to row_follow_max_ft and max_angle_deg from the aerial, with stretch along the
    # row only when the seen lines span at least row_stretch_spread of the row; one seen line gives a shift only, within
    # the RE-080 cap. A joined line in a moved row keeps its own fit only within fine_tune_ft and fine_tune_deg of the
    # row pose. row_follow False is the RE-085 behaviour.
    row_follow: bool = True
    row_agree_ft: float = .5
    row_agree_deg: float = 2.
    row_follow_max_ft: float = 8.
    row_stretch_spread: float = .5
    fine_tune_ft: float = .25
    fine_tune_deg: float = 2.
    clear_no_paint: float = .15
    low_pavement: float = .2
    clear_pavement: float = .7
    outline_join_ft: float = .025
    coarse_coverage_ft: float = 12.
    frame_margin_px: int = 40
    photo_pad_px: int = 200
    top_hat_px: int = 9
    paint_threshold: int = 40
    flat_threshold: int = 8
    background_scale: float = .25
    background_median_px: int = 7
    pavement_lab_delta: tuple = (28, 6, 8)
    pavement_erosion_px: int = 5
    paint_dilation_px: int = 3
    audit_photo_max_pixels: int = 1_000_000


@dataclass(frozen=True, eq=False)
class Line:
    id: str
    kind: str
    group: str
    pts: np.ndarray
    source: str
    glyph: bool = False
    outline: str = ''


def dens(path, step):
    """Preserve the frozen prototype's per-segment sample spacing and endpoint."""
    runs = [a + (b-a)*np.linspace(0, 1, max(1, int(np.linalg.norm(b-a)/step)), endpoint=False)[:, None]
            for a, b in zip(path[:-1], path[1:])]
    return np.vstack([*runs, path[-1:]])


def groups(lines, attr='group'):
    out = defaultdict(list)
    for line in lines:
        out[getattr(line, attr)].append(line)
    return out


def trees(lines, settings):
    return {kind: cKDTree(np.vstack([dens(m.pts, settings.tree_step_ft) for m in members]))
            for kind, members in groups((m for m in lines if not m.glyph), 'kind').items()}


def transform(path, pivot, axis, pose):
    dx, dy, angle, stretch = pose
    centered = path - pivot
    stretched = centered + np.outer(centered @ axis, axis)*stretch
    co, si = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return stretched @ np.array([[co, si], [-si, co]]) + pivot + [dx, dy]


def score(points, kd, evidence, s):
    """Score a batch of poses. Points are pooled by kind, never across kinds for drone support."""
    hp = hv = dn = dt = 0
    for kind, p in points.items():
        bare, paint, _ = evidence.at(p)
        hp += (bare & paint).sum(axis=-1)
        hv += bare.sum(axis=-1)
        if kind in kd:
            dn += np.isfinite(kd[kind].query(p, distance_upper_bound=s.pull_ft)[0]).sum(axis=-1)
        dt += p.shape[-2]
    paint = hp/np.maximum(1, hv)
    drone = np.broadcast_to(dn/dt, paint.shape)
    return np.stack((s.drone_weight*drone + s.paint_weight*paint, paint, drone), axis=-1)


def fit_group(lines, kd, evidence, s):
    zone = any(m.kind in ('zone_edge', 'stripe') for m in lines)
    cap = s.zone_cap_ft if zone else s.row_cap_ft
    paths = [m.pts for m in lines]
    pivot = np.vstack(paths).mean(axis=0)
    longest = max(paths, key=lambda p: np.linalg.norm(p[-1]-p[0]))
    axis = longest[-1]-longest[0]
    if np.linalg.norm(axis) <= s.epsilon:
        segments = np.vstack([np.diff(path, axis=0) for path in paths])
        axis = max(segments, key=np.linalg.norm)
    axis = axis/np.linalg.norm(axis)
    by_kind = groups(lines, 'kind')

    def sampled(pose):
        return {k: np.vstack([dens(transform(m.pts, pivot, axis, pose), s.sample_ft) for m in v])
                for k, v in by_kind.items()}

    zero = (0., 0., 0., 0.)
    before = score({k: np.vstack([dens(m.pts, s.sample_ft) for m in v]) for k, v in by_kind.items()}, kd, evidence, s)
    best, after = zero, before
    fine = sorted(set(np.arange(-s.turn_deg, s.turn_deg+s.epsilon, s.fine_angle_step_deg)) | {0., s.turn_deg})
    for step, span, turns in ((s.coarse_step_ft, cap, (-s.turn_deg, 0., s.turn_deg)),
                              (s.fine_step_ft, s.fine_span_ft, fine)):
        x, y = best[:2]
        offsets = [(dx, dy) for dx, dy in product(np.arange(x-span, x+span+s.epsilon, step),
                   np.arange(y-span, y+span+s.epsilon, step)) if np.hypot(dx, dy) <= cap+s.epsilon]
        candidates = [(dx, dy, r, st) for (dx, dy), r, st in product(offsets, turns, (-s.stretch, 0., s.stretch))]
        # Fixed rotation/stretch preserves sample counts across translations. Keep original search order on ties.
        poses = {p: sampled((0., 0., *p)) for p in dict.fromkeys(c[2:] for c in candidates)}
        values = {}
        for pair, points in poses.items():
            for i in range(0, len(offsets), s.pose_batch):
                batch = offsets[i:i+s.pose_batch]
                shifted = {k: v[None, :, :] + np.asarray(batch)[:, None, :] for k, v in points.items()}
                for xy, stats in zip(batch, score(shifted, kd, evidence, s)):
                    values[(*xy, *pair)] = stats
        for p in candidates:
            if values[p][0] > after[0]+s.epsilon:
                best, after = p, values[p]

    shift = float(np.hypot(*best[:2]))
    reason = ('gain below threshold' if after[0]-before[0] <= s.accept_gain else
              'paint support fell' if after[1] < before[1]-s.paint_loss else
              'long move without drone shape' if shift > s.row_cap_ft+s.epsilon and after[2] < s.min_drone_agreement
              else 'moved')
    moved = reason == 'moved'
    applied = best if moved else zero
    return [replace(m, pts=transform(m.pts, pivot, axis, applied)) if moved else m for m in lines], dict(
        zone=zone, cap_ft=cap, candidate=dict(zip(('dx_ft','dy_ft','rotation_deg','stretch'), map(float,best))),
        applied=dict(zip(('dx_ft','dy_ft','rotation_deg','stretch'), map(float,applied))),
        candidate_shift_ft=shift, shift_ft=shift if moved else 0.,
        hit_cap=shift >= cap-s.epsilon, moved=moved, reason=reason,
        before=before.tolist(), after_candidate=after.tolist(), after_applied=(after if moved else before).tolist(),
        whole_zone=bool(zone and moved and round(float(after[2]), 2) >= s.min_drone_agreement))


def align(drone, aerial, evidence, s, *, hold=None):
    if hold is None:
        rng = np.random.default_rng(s.holdout_seed)
        hold = {drone[i].id for i in rng.choice(len(drone), int(len(drone)*s.holdout_share), replace=False)}
    kd = trees([m for m in drone if m.id not in hold], s)
    result, log = {}, {}
    for ident, members in groups(aerial).items():
        fit = [m for m in members if not m.glyph]
        if not fit:
            continue
        moved, log[ident] = fit_group(fit, kd, evidence, s)
        result.update((m.id, m) for m in moved)
    return [result.get(m.id, m) for m in aerial], log, hold


def hold_samples(drone, before, after, hold, s):
    i, j = trees(before, s), trees(after, s)
    for m in drone:
        if m.id not in hold or m.glyph or m.kind not in i:
            continue
        p = dens(m.pts, s.holdout_step_ft)
        yield m.id, p, i[m.kind].query(p)[0], j[m.kind].query(p)[0]


def hold_summary(rows, s):
    a, b = (np.concatenate([r[i] for r in rows]) if rows else np.array([]) for i in (2,3))
    good_a, good_b = a < s.holdout_reach_ft, b < s.holdout_reach_ft
    common = good_a & good_b
    med = lambda x: float(np.median(x)) if len(x) else None
    return dict(before_ft=med(a[good_a]), after_ft=med(b[good_b]), before_samples=int(good_a.sum()),
                after_samples=int(good_b.sum()), paired_samples=int(common.sum()),
                paired_before_ft=med(a[common]), paired_after_ft=med(b[common]),
                eligible_samples=len(a), eligible_drone_ids=[r[0] for r in rows if len(r[1])])
