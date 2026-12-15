"""Local correction of the ground->photo camera map, anchored on clearly visible paint.

The correction moves ground points before the camera map: ``photo = H(g + d(g))``.

Anchors are individual paint features seen in both views, paired by the line magnet's own matcher
(``magnet.align.fit_group`` with its typed drone trees and pavement-gated photo strips) run with a wider window,
so a capped move can show its full size. The group fit only pairs strokes; each anchor is then measured from the
independently traced drone stroke itself:

- ``stroke``: an aerial stroke of a group that snaps with drone agreement (zone outlines and hatch stripes, row
  stall lines and dividers) whose same-kind drone stroke lies on visible paint. It measures the offset across the
  line (a one-dimensional constraint), sample by sample, so a turn shows up too.
- ``corner``: two outline strokes of one group meeting at an angle, each paired with a distinct drone stroke;
  the drone arms are intersected, a two-dimensional constraint.

Nothing is taken where vehicles, fixtures, standing objects or wires cover the paint, nor from drone strokes
labelled faint. The field solves, at each point, a kernel-weighted least-squares problem over the anchor
constraints (Wendland C2 weights, a small ridge toward zero) and fades to zero where anchor support is low.

Guard: anchors are split into folds of about a quarter, spread through each area. Each anchor is predicted
from the other folds. Anchors within a linking distance form an area; an area keeps the correction only when
its held-out error drops, and anchors inside a protected polygon may not get worse. Anchors of failed areas
pull the field to zero there. All thresholds are named settings; nothing here names a site.
"""
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point

from ..magnet import align as magnet_align


@dataclass(frozen=True)
class Settings:
    search_ft: float = 6.          # widened translation window used only to pair strokes
    min_drone_agreement: float = .3
    accept_gain: float = .02
    paint_loss: float = .01
    min_paint: float = .3          # pavement-gated paint support of the paired group after its pose
    match_ft: float = 1.           # a posed aerial stroke pairs with a drone stroke within this mean distance
    match_deg: float = 10.
    match_overlap: float = .5      # share of the shorter stroke covered by the other within match_ft
    exclude_visibility: tuple = ('faint',)
    clear_share: float = .6        # share of the drone stroke on visible, unblocked pavement
    min_hit_share: float = .3      # share of the drone stroke where the photo strip detector fires
    sample_ft: float = 1.
    min_samples: int = 3
    end_inside_ft: float = .3      # paint must fire this far inside a drone stroke end ...
    end_beyond_ft: tuple = (.4, .8, 1.2)  # ... and unblocked pavement must continue this far beyond it
    corner_deg: float = 30.
    corner_join_ft: float = .75
    radius_ft: float = 40.         # support radius of the smooth field (Wendland C2)
    support: float = 2.            # summed anchor weight at which the correction reaches full strength
    ridge: float = .05             # pull toward zero, relative to local weight, along unconstrained directions
    max_shift_ft: float = 6.
    folds: int = 4
    seed: int = 7
    keep_margin_ft: float = .05    # an area's held-out median error must drop by at least this much
    area_link_ft: float = 40.      # anchors closer than this belong to one guard area
    protect_tolerance_ft: float = .0
    map_step_ft: float = 2.


@dataclass(eq=False)
class Anchor:
    """Samples at registered ground points; ``normals`` rows are unit normals (1-D) or NaN (2-D constraint)."""
    id: str
    kind: str
    group: str
    pts: np.ndarray
    disp: np.ndarray
    normals: np.ndarray
    quality: float = 1.
    info: dict = field(default_factory=dict)

    def error(self, pred):
        r = self.disp - pred
        one = np.isfinite(self.normals[:, 0])
        e = np.linalg.norm(r, axis=1)
        e[one] = np.abs(np.einsum('ij,ij->i', r[one], self.normals[one]))
        return float(np.median(e))

    def summary(self):
        d = np.median(self.disp, axis=0)
        return dict(id=self.id, kind=self.kind, group=self.group, samples=len(self.pts), quality=round(self.quality, 3),
                    centre_ft=self.pts.mean(axis=0).round(3).tolist(), median_disp_ft=d.round(3).tolist(),
                    median_size_ft=round(self.error(np.zeros_like(self.disp)), 3), **self.info)


def wendland(r, radius):
    q = np.clip(r/radius, 0, 1)
    return (1-q)**4*(4*q+1)


class Field:
    """Kernel-weighted least squares over anchor constraints; each anchor's samples share weight = its quality."""

    def __init__(self, anchors, s, zero=()):
        self.s = s
        rows = [(a, False) for a in anchors] + [(a, True) for a in zero]
        if rows:
            self.pts = np.vstack([a.pts for a, _ in rows])
            self.disp = np.vstack([np.zeros_like(a.disp) if z else a.disp for a, z in rows])
            nrm = np.vstack([a.normals for a, _ in rows])
            self.w = np.concatenate([np.full(len(a.pts), a.quality/len(a.pts)) for a, _ in rows])
            one = np.isfinite(nrm[:, 0])
            self.P = np.where(one[:, None, None], np.einsum('ij,ik->ijk', np.nan_to_num(nrm), np.nan_to_num(nrm)),
                              np.eye(2)[None])
            self.tree = cKDTree(self.pts)
        else:
            self.tree = None

    def support(self, x):
        """Summed kernel weight of the anchors at each point (0 where none reaches)."""
        x = np.asarray(x, float).reshape(-1, 2)
        out = np.zeros(len(x))
        if self.tree is None:
            return out
        for i, near in enumerate(self.tree.query_ball_point(x, self.s.radius_ft)):
            if near:
                out[i] = (self.w[near]*wendland(np.linalg.norm(self.pts[near]-x[i], axis=1), self.s.radius_ft)).sum()
        return out

    def at(self, x):
        x = np.asarray(x, float).reshape(-1, 2)
        out = np.zeros_like(x)
        if self.tree is None:
            return out
        for i, near in enumerate(self.tree.query_ball_point(x, self.s.radius_ft)):
            if not near:
                continue
            k = self.w[near]*wendland(np.linalg.norm(self.pts[near]-x[i], axis=1), self.s.radius_ft)
            sw = k.sum()
            if sw <= 0:
                continue
            P = self.P[near]
            A = np.einsum('i,ijk->jk', k, P) + self.s.ridge*sw*np.eye(2)
            b = np.einsum('i,ijk,ik->j', k, P, self.disp[near])
            d = np.linalg.solve(A, b)*min(1., sw/self.s.support)
            n = np.hypot(*d)
            out[i] = d if n <= self.s.max_shift_ft else d*self.s.max_shift_ft/n
        return out


# ---------------------------------------------------------------- anchor measurement

def widened(base, s):
    return replace(base, row_cap_ft=s.search_ft, zone_cap_ft=s.search_ft)


def mover(members, pose, base):
    paths = [m.pts for m in members]
    pivot = np.vstack(paths).mean(axis=0)
    longest = max(paths, key=lambda p: np.linalg.norm(p[-1]-p[0]))
    axis = longest[-1]-longest[0]
    if np.linalg.norm(axis) <= base.epsilon:
        axis = max(np.vstack([np.diff(p, axis=0) for p in paths]), key=np.linalg.norm)
    axis = axis/np.linalg.norm(axis)
    return lambda p: magnet_align.transform(np.asarray(p, float), pivot, axis, pose)


def direction(p):
    v = p[-1]-p[0]
    return v/max(np.linalg.norm(v), 1e-12)


def pair(posed, candidates, s):
    """Best same-kind drone stroke for one posed aerial stroke, or None."""
    a = LineString(posed)
    da = direction(posed)
    best = None
    for m in candidates:
        if abs(direction(m.pts) @ da) < np.cos(np.radians(s.match_deg)):
            continue
        b = LineString(m.pts)
        if a.distance(b) > s.match_ft:
            continue
        sa = magnet_align.dens(posed, s.sample_ft/2)
        sb = magnet_align.dens(m.pts, s.sample_ft/2)
        ca = np.mean([b.distance(Point(p)) <= s.match_ft for p in sa])
        cb = np.mean([a.distance(Point(p)) <= s.match_ft for p in sb])
        cover = ca if a.length <= b.length else cb
        if cover < s.match_overlap:
            continue
        dist = float(np.mean([a.distance(Point(p)) for p in sb]))
        if dist > s.match_ft:
            continue
        if best is None or dist < best[0]:
            best = (dist, m)
    return None if best is None else best[1]


def stroke_measure(original, drone_pts, s):
    """1-D offsets of drone samples across the original aerial stroke; positions projected onto it."""
    a0, d = original[0], direction(original)
    n = np.array([-d[1], d[0]])
    q = magnet_align.dens(drone_pts, s.sample_ft)
    t = (q-a0) @ d
    L = np.linalg.norm(original[-1]-original[0])
    inside = (t >= -s.match_ft) & (t <= L+s.match_ft)
    q, t = q[inside], t[inside]
    pos = a0 + np.outer(np.clip(t, 0, L), d)
    off = (q-a0) @ n
    return pos, np.outer(off, n), np.repeat(n[None], len(pos), axis=0)


def end_offsets(original, drone_pts, evidence, s):
    """Along-line offsets at stroke ends where the drone stroke ends on visible paint (not at an occluder)."""
    d = direction(original)
    q = drone_pts[[0, -1]] if (drone_pts[-1]-drone_pts[0]) @ d >= 0 else drone_pts[[-1, 0]]
    out = []
    for k, (ea, eq) in enumerate(zip(original[[0, -1]], q)):
        u = -d if k == 0 else d
        beyond = eq + np.outer(s.end_beyond_ft, u)
        probe = np.vstack([eq - u*s.end_inside_ft, beyond])
        bare, hit, _ = evidence.at(probe)
        t = float((eq-ea) @ d)
        if bare.all() and hit[0] and abs(t) <= s.search_ft:
            out.append(t)
    return out


def group_fits(drone, aerial, evidence, base, s, exclude=frozenset()):
    """The magnet's group fit with a widened window: pairing poses and the reasons a group is not used."""
    kd = magnet_align.trees([m for m in drone if m.id not in exclude], base)
    wide = widened(base, s)
    ledger = {}
    for name, members in magnet_align.groups(aerial).items():
        fit = [m for m in members if not m.glyph]
        if not fit:
            continue
        _, log = magnet_align.fit_group(fit, kd, evidence, wide)
        before, after = log['before'], log['after_candidate']
        reasons = []
        if after[0]-before[0] <= s.accept_gain:
            reasons.append('gain below threshold')
        if after[1] < before[1]-s.paint_loss or after[1] < s.min_paint:
            reasons.append('paint support too low')
        if after[2] < s.min_drone_agreement:
            reasons.append('drone agreement below threshold')
        if log['candidate_shift_ft'] >= s.search_ft-1e-6:
            reasons.append('widened search hit its edge')
        ledger[name] = dict(zone=log['zone'], pose=[log['candidate'][k] for k in ('dx_ft', 'dy_ft', 'rotation_deg', 'stretch')],
                            shift_ft=round(log['candidate_shift_ft'], 3), drone_after=round(after[2], 3),
                            paint_after=round(after[1], 3), gain=round(after[0]-before[0], 3),
                            status='paired' if not reasons else 'not used', reasons=reasons)
    return ledger


def stroke_anchors(drone, aerial, evidence, fits, base, s, exclude=frozenset(), visibility=None):
    """Stroke and corner anchors of the groups the widened fit could pair."""
    usable = [m for m in drone if m.id not in exclude and not m.glyph and
              (visibility or {}).get(m.id) not in s.exclude_visibility]
    by_kind = magnet_align.groups(usable, 'kind')
    anchors, ledger = [], {}
    for name, members in magnet_align.groups(aerial).items():
        fit = [m for m in members if not m.glyph]
        if name not in fits or fits[name]['status'] != 'paired':
            continue
        move = mover(fit, fits[name]['pose'], base)
        quality = fits[name]['drone_after']
        paired = {}
        for m in fit:
            q = pair(move(m.pts), by_kind.get(m.kind, []), s)
            row = ledger.setdefault(m.id, dict(group=name, kind=m.kind))
            if q is None:
                row.update(status='not used', reasons=['no same-kind drone stroke on it'])
                continue
            bare, hit, _ = evidence.at(magnet_align.dens(q.pts, s.sample_ft))
            row.update(drone=q.id, clear_share=round(float(bare.mean()), 3), hit_share=round(float((bare & hit).mean()), 3))
            reasons = []
            if bare.mean() < s.clear_share:
                reasons.append('paint covered (vehicles, objects or wires)')
            if (bare & hit).mean() < s.min_hit_share:
                reasons.append('paint not visible in the photo strip')
            pos, disp, nrm = stroke_measure(m.pts, q.pts, s)
            if len(pos) < s.min_samples:
                reasons.append('too few overlapping samples')
            along = end_offsets(m.pts, q.pts, evidence, s) if not reasons else []
            if along:
                # A paint end seen in both views fixes the along-line offset too: the samples become 2-D.
                disp = disp + float(np.mean(along))*direction(m.pts)
                nrm = np.full_like(nrm, np.nan)
            row.update(status='anchor' if not reasons else 'not used', reasons=reasons, ends_on_paint=len(along))
            if not reasons:
                paired[m.id] = q
                anchors.append(Anchor(f'stroke:{m.id}', 'stroke', name, pos, disp, nrm, quality,
                                      dict(drone=q.id, line_kind=m.kind, ends_on_paint=len(along))))
        # Corners: two outline strokes of this group meeting at an angle, each paired with a distinct drone stroke.
        edges = [m for m in fit if m.kind == 'zone_edge' and m.id in paired]
        for i, e in enumerate(edges):
            for f in edges[i+1:]:
                if paired[e.id] is paired[f.id]:
                    continue
                ends = [(p, q) for p in (e.pts[0], e.pts[-1]) for q in (f.pts[0], f.pts[-1])]
                p, q = min(ends, key=lambda pq: np.linalg.norm(pq[0]-pq[1]))
                if np.linalg.norm(p-q) > s.corner_join_ft:
                    continue
                turn = np.degrees(np.arccos(min(1., abs(direction(e.pts) @ direction(f.pts)))))
                if turn < s.corner_deg:
                    continue
                a0, a1 = paired[e.id].pts[[0, -1]]
                b0, b1 = paired[f.id].pts[[0, -1]]
                A = np.array([a1-a0, b0-b1]).T
                t = np.linalg.solve(A, b0-a0)
                c = a0 + t[0]*(a1-a0)
                v = (p+q)/2
                ident = f'corner:{e.id}+{f.id}'
                bare, _, _ = evidence.at(np.vstack([c, c]))
                ok = bare[0] and np.hypot(*(c-v)) <= s.search_ft
                ledger[ident] = dict(group=name, kind='corner', disp_ft=(c-v).round(3).tolist(), status='anchor' if ok else 'not used',
                                     reasons=[] if ok else ['corner covered or beyond the search window'])
                if ok:
                    anchors.append(Anchor(ident, 'corner', name, v[None], (c-v)[None], np.full((1, 2), np.nan), quality,
                                          dict(drone=[paired[e.id].id, paired[f.id].id])))
    return anchors, ledger


# ---------------------------------------------------------------- guard

def areas(anchors, s):
    if not anchors:
        return np.empty(0, int)
    c = np.array([a.pts.mean(axis=0) for a in anchors])
    pairs = cKDTree(c).query_pairs(s.area_link_ft, output_type='ndarray')
    m = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(c), len(c)))
    return connected_components(m, directed=False)[1]


def folds(area_of, s):
    """About a quarter of every area per fold (seeded)."""
    rng = np.random.default_rng(s.seed)
    out = np.zeros(len(area_of), int)
    for a in np.unique(area_of):
        idx = np.flatnonzero(area_of == a)
        rng.shuffle(idx)
        out[idx] = (np.arange(len(idx))+int(rng.integers(s.folds))) % s.folds
    return out


def inside(protect, a):
    return protect is not None and protect.contains(Point(a.pts.mean(axis=0)))


def guard(anchors, s, protect=None):
    area_of = areas(anchors, s)
    fold_of = folds(area_of, s)
    rows = []
    for f in range(s.folds):
        fld = Field([a for a, k in zip(anchors, fold_of) if k != f], s)
        for a, k, ar in zip(anchors, fold_of, area_of):
            if k == f:
                rows.append(dict(id=a.id, kind=a.kind, group=a.group, fold=int(f), area=int(ar),
                                 centre_ft=a.pts.mean(axis=0).round(3).tolist(),
                                 before_ft=round(a.error(np.zeros_like(a.disp)), 3), after_ft=round(a.error(fld.at(a.pts)), 3),
                                 protected=inside(protect, a)))
    by = defaultdict(list)
    for r in rows:
        by[r['area']].append(r)
    verdicts = {}
    for ar, rs in sorted(by.items()):
        b, a = np.median([r['before_ft'] for r in rs]), np.median([r['after_ft'] for r in rs])
        ok = bool(a <= b - s.keep_margin_ft)
        verdicts[ar] = dict(area=int(ar), anchors=len(rs), before_ft=round(float(b), 3), after_ft=round(float(a), 3),
                            centre_ft=np.mean([r['centre_ft'] for r in rs], axis=0).round(1).tolist(),
                            groups=sorted({r['group'] for r in rs}), keep=ok,
                            reason='held-out error dropped' if ok else 'held-out error did not drop')
    prot = [r for r in rows if r['protected']]
    pb = [r['before_ft'] for r in prot]
    pa = [r['after_ft'] for r in prot]
    worse = bool(prot) and float(np.median(pa)) > float(np.median(pb)) + s.protect_tolerance_ft
    protected = dict(anchors=len(prot), before_ft=round(float(np.median(pb)), 3) if prot else None,
                     after_ft=round(float(np.median(pa)), 3) if prot else None,
                     individually_worse=[r['id'] for r in prot if r['after_ft'] > r['before_ft'] + s.protect_tolerance_ft],
                     keep=not worse)
    return rows, verdicts, protected, area_of


def fit(anchors, s, protect=None):
    """Guarded final field: anchors of failed areas (and of a protected area that got worse) pull to zero."""
    rows, verdicts, protected, area_of = guard(anchors, s, protect)
    keep, zero = [], []
    for a, ar in zip(anchors, area_of):
        ok = verdicts[ar]['keep'] and (protected['keep'] or not inside(protect, a))
        (keep if ok else zero).append(a)
    return Field(keep, s, zero), dict(heldout=rows, areas=list(verdicts.values()), protected=protected,
                                      kept=[a.id for a in keep], zeroed=[a.id for a in zero])


def grid(fld, outline, s):
    x0, y0, x1, y1 = outline.bounds
    xs = np.arange(np.floor(x0), x1+s.map_step_ft, s.map_step_ft)
    ys = np.arange(np.floor(y0), y1+s.map_step_ft, s.map_step_ft)
    gx, gy = np.meshgrid(xs, ys)
    return xs, ys, fld.at(np.c_[gx.ravel(), gy.ravel()]).reshape(*gx.shape, 2)


def anchor_doc(a):
    return a.summary() | dict(samples_ft=a.pts.round(3).tolist(), disp_ft=a.disp.round(4).tolist(),
                              normals=[None if not np.isfinite(n[0]) else n.round(6).tolist() for n in a.normals])


def save(path, anchors, report, s, extra=None):
    doc = dict(settings=asdict(s), model='photo = H(g + d(g)); d(x) solves a Wendland-weighted least-squares fit to '
               'the anchor constraints (1-D across stroke, 2-D at corners) with a ridge toward zero, scaled by '
               'min(1, local weight / settings.support) and capped at settings.max_shift_ft; zeroed anchors carry d = 0',
               anchors=[anchor_doc(a) for a in anchors], **report, **(extra or {}))
    Path(path).write_text(json.dumps(doc, indent=1))


def load(path):
    doc = json.loads(Path(path).read_text())
    s = Settings(**{k: tuple(v) if isinstance(v, list) else v for k, v in doc['settings'].items()})
    by = {}
    for a in doc['anchors']:
        nrm = np.array([[np.nan, np.nan] if n is None else n for n in a['normals']], float)
        by[a['id']] = Anchor(a['id'], a['kind'], a['group'], np.asarray(a['samples_ft'], float).reshape(-1, 2),
                             np.asarray(a['disp_ft'], float).reshape(-1, 2), nrm, a['quality'])
    return Field([by[i] for i in doc['kept']], s, [by[i] for i in doc['zeroed']]), doc


def group_of(m):
    """The magnet's grouping rule (``magnet.io.read_lines``): group, else zone, else row, else the stroke itself."""
    return m.get('group') or m.get('zone') or m.get('row') or str(m['id'])


def group_shifts(marks, fld, select=lambda m: True):
    """One translation per group: the support-weighted mean of the field over the group's sampled points.

    A row or zone that touches anchored paint moves as one piece with it; a group no anchor reaches stays put."""
    pts = defaultdict(list)
    for m in marks:
        if select(m):
            pts[group_of(m)].append(magnet_align.dens(np.asarray(m['ground_ft'], float), fld.s.sample_ft))
    out = {}
    for g, p in pts.items():
        p = np.vstack(p)
        w = fld.support(p)
        out[g] = (w @ fld.at(p))/w.sum() if w.sum() > 0 else np.zeros(2)
    return out


def warp_marks(marks, fld, ground_to_photo=None, select=lambda m: True, mode='group'):
    """Move each selected mark's ground points by the field; recompute photo points when a camera is given."""
    out, moved = [], {}
    shifts = group_shifts(marks, fld, select) if mode == 'group' else None
    for m in marks:
        m = dict(m)
        if select(m):
            g = np.asarray(m['ground_ft'], float)
            d = np.tile(shifts[group_of(m)], (len(g), 1)) if shifts is not None else fld.at(g)
            m['ground_ft'] = (g+d).tolist()
            if ground_to_photo is not None:
                m['pts'] = ground_to_photo(g+d).tolist()
            m['camera_correction_ft'] = d.round(4).tolist()
            moved[m['id']] = float(np.linalg.norm(d, axis=1).max())
        out.append(m)
    return out, moved
