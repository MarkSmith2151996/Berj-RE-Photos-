"""Group and choose immutable metric stroke sets; never reconstruct a marking."""
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely import LineString, contains_xy, distance, points, unary_union

from ..droneagent.compare import marks, sample


@dataclass(frozen=True)
class Settings:
    max_shift_ft: float = 10.
    max_turn_deg: float = 4.
    move_min_ft: float = 12.
    sample_ft: float = .20
    search_ft: float = 1.
    search_deg: float = 2.
    refine_steps: int = 3
    min_fit_gain: float = .025
    min_visibility_retained: float = .80
    min_surface_retained: float = .90
    pair_ft: float = 3.
    glyph_pair_ft: float = 4.
    pair_share: float = .30
    repeated_trace_share: float = .85
    row_gap_ft: float = 24.
    sector_share: float = .50
    duplicate_ft: float = 1.
    duplicate_share: float = .45
    paint_band_ft: float = .30
    strip_z: float = 6.
    metric_cell_ft: float = .10
    min_samples: int = 5
    paint_share: float = .60
    sharp_px_ft: float = 2.
    open_share: float = .55
    hidden_share: float = .45
    no_paint_share: float = .15
    second_opinion_gap: float = .25
    pavement_window_px: int = 15
    pavement_mad_scale: float = 3.5
    pavement_lab_floor: tuple = (12., 4., 5.)
    crop_pad_px: int = 22
    panel_scale: float = 2.
    batch_size: int = 7
    swap_count: int = 3
    max_sessions: int = 6
    workers: int = 2
    timeout_seconds: int = 540
    seed: int = 19

    def __post_init__(self):
        object.__setattr__(self, 'pavement_lab_floor', tuple(self.pavement_lab_floor))
        if not (0 <= self.max_shift_ft <= 10 and 0 <= self.max_turn_deg <= 4
                and 1 <= self.max_sessions <= 6 and self.swap_count >= 3):
            raise ValueError('Alignment or grading settings exceed experiment bounds')
        for name, value in asdict(self).items():
            if not np.all(np.isfinite(value)) or np.any(np.asarray(value) < 0):
                raise ValueError(f'Invalid setting: {name}')
        if min(self.search_ft, self.search_deg, self.sample_ft, self.metric_cell_ft, self.paint_band_ft,
               self.batch_size, self.workers, self.timeout_seconds, self.panel_scale) <= 0:
            raise ValueError('Steps and job sizes must be positive')


def samples(strokes, cfg):
    return np.vstack([sample(np.asarray(m['pts']), cfg.sample_ft) for m in strokes])


def collection(strokes):
    return unary_union([LineString(m['pts']) for m in strokes])


def in_sector(m, region, cfg):
    p = samples([m], cfg)
    return contains_xy(region, *p.T).mean() >= cfg.sector_share


def placed_marks(doc):
    for m in doc['marks']:
        kind = m.get('type', m.get('kind'))
        if kind == 'other' and m['id'].startswith('arrow-'):
            kind = 'arrow'  # Placed replay exports arrows as legacy 'other' lines.
        yield dict(m, pts=m['ground_ft'], kind=kind)


def groups(doc, drone, region, cfg, sector=None):
    """Use trace roles, separate glyphs from surrounding zones, split rows at large gaps."""
    zones = {z['id']: z for z in doc.get('zones', [])}
    grouped = defaultdict(list)
    source = list(marks(doc) if drone else placed_marks(doc))
    parents, has_row = defaultdict(set), set()
    if not drone:
        for m in source:
            if m.get('zone') and m['kind'] not in {'arrow','symbol'}:
                parents[m['zone']].add(m.get('group'))
                if m.get('row'):
                    has_row.add(m['zone'])
    for m in source:
        if not (drone and sector is not None and m.get('sector') == sector) and not in_sector(m, region, cfg):
            continue
        if LineString(m['pts']).length <= 0:
            raise ValueError(f'Degenerate source stroke: {m["id"]}')
        kind, zone, row = m['kind'], m.get('zone'), m.get('row')
        z = zones.get(zone, {})
        if kind == 'arrow':
            key = kind, m['id']
        elif zone:
            # Two parts of one sign zone can be recorded separately around the plinth.
            group = z.get('group') if z.get('kind') == 'sign' else None
            if not drone and zone not in has_row and len(parents[zone]) == 1:
                group = next(iter(parents[zone]))
            key = 'zone', group or zone
        elif row and kind == 'stall_line':
            key = 'row', row
        elif kind == 'symbol':
            key = 'symbol', m.get('group') or m['id']
        else:
            key = kind, m['id']
        grouped[key].append(dict(m, pts=np.asarray(m['pts']).tolist()))
    out = []
    for (kind, key), strokes in grouped.items():
        chunks = [strokes]
        if kind == 'row' and len(strokes) > 1:
            centres = np.array([np.mean(m['pts'], axis=0) for m in strokes])
            _, _, vt = np.linalg.svd(centres-centres.mean(0), full_matrices=False)
            u = centres @ vt[0]; order = np.argsort(u)
            chunks = [[strokes[i] for i in ids] for ids in np.split(order, np.flatnonzero(np.diff(u[order]) > cfg.row_gap_ft)+1)]
        for i, chunk in enumerate(chunks):
            out.append(dict(id=f'{kind}:{key}' + (f':{i+1}' if len(chunks)>1 else ''), kind=kind, strokes=chunk))
    return out


def repeated_traces(items, cfg):
    """Suppress a whole shorter trace of the same marking from an overlapping source tile."""
    active, covered = [], []
    for item in sorted(items, key=lambda g: -sum(LineString(m['pts']).length for m in g['strokes'])):
        p = points(samples(item['strokes'],cfg))
        ids = {m.get('sector') for m in item['strokes']}
        for parent in active:
            if (item['kind'] != parent['kind'] or ids & {m.get('sector') for m in parent['strokes']}):
                continue
            if (distance(p,collection(parent['strokes'])) <= cfg.duplicate_ft).mean() >= cfg.repeated_trace_share:
                covered.append(dict(item, covered_by=parent['id']))
                break
        else:
            active.append(item)
    order = {m['id']:i for i,m in enumerate(items)}
    return sorted(active,key=lambda m:order[m['id']]), covered


def place(p, pivot, dx, dy, degrees):
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return (np.asarray(p) - pivot) @ np.array([[c, s], [-s, c]]) + pivot + [dx, dy]


def align(strokes, evidence, cfg):
    """Search a bounded rigid pose against strip evidence; count lost pavement against the fit."""
    p = samples(strokes, cfg)
    pivot = p.mean(0)
    before = evidence(p)
    base = (0., 0., 0.)
    result, best = before, base
    length = sum(LineString(m['pts']).length for m in strokes)

    def rank(stats, pose):
        return stats['objective'], -np.hypot(*pose[:2]), -abs(pose[2])

    def test(grid):
        nonlocal best, result
        for dx, dy, deg in grid:
            if np.hypot(dx, dy) > cfg.max_shift_ft + 1e-9 or abs(deg) > cfg.max_turn_deg + 1e-9:
                continue
            pose = float(dx), float(dy), float(deg)
            stats = evidence(place(p, pivot, *pose))
            if (stats['eligible_samples'] >= cfg.min_samples
                and stats['visible_fraction'] >= cfg.min_visibility_retained * before['visible_fraction']
                and stats.get('surface_fraction', 1.) >= cfg.min_surface_retained * before.get('surface_fraction', 1.)
                and rank(stats, pose) > rank(result, best)):
                best, result = pose, stats

    if length >= cfg.move_min_ft:
        def offsets(limit, step):
            n = int(limit / step)
            return np.unique(np.r_[np.arange(-n, n+1) * step, -limit, limit])
        u = offsets(cfg.max_shift_ft, cfg.search_ft)
        a = offsets(cfg.max_turn_deg, cfg.search_deg)
        test((x,y,t) for x in u for y in u for t in a)
        for i in range(1, cfg.refine_steps+1):
            x, y, t = best
            d, r = cfg.search_ft/2**i, cfg.search_deg/2**i
            test((x+i*d,y+j*d,t+k*r) for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1))

    moved = result['objective'] > before['objective'] + cfg.min_fit_gain
    if not moved:
        best, result = base, before
    dx, dy, degrees = best
    shift = dict(dx_ft=dx, dy_ft=dy, degrees=degrees, pivot_ft=pivot.tolist(), length_ft=length,
                 reason='strip score improved' if moved else 'short group' if length < cfg.move_min_ft else 'no qualifying gain')
    final = [dict(m, pts=place(m['pts'], pivot, *best).tolist()) for m in strokes] if moved else strokes
    return final, shift, before, result


def pair(drone, aerial, cfg):
    """Mutual near-curve coverage with one-to-one assignment after aerial alignment."""
    costs = np.full((len(drone), len(aerial)), 1e6)
    data = {}
    prepare = lambda items: [(collection(g['strokes']), points(samples(g['strokes'], cfg))) for g in items]
    reference = prepare(aerial)
    for i, (d, dp) in enumerate(prepare(drone)):
        for j, (a, ap) in enumerate(reference):
            dk, ak = drone[i]['kind'], aerial[j]['kind']
            if dk != ak:
                continue
            if dk in {'arrow', 'symbol'}:
                off = d.centroid.distance(a.centroid)
                if off <= cfg.glyph_pair_ft:
                    costs[i,j] = off / cfg.glyph_pair_ft
                    data[i,j] = dict(centroid_gap_ft=off)
                continue
            if d.distance(a) > cfg.pair_ft:
                continue
            ds, ass = distance(dp,a), distance(ap,d)
            dc, ac = (ds <= cfg.pair_ft).mean(), (ass <= cfg.pair_ft).mean()
            if max(dc,ac) < cfg.pair_share or min(dc,ac) < cfg.pair_share/2:
                continue
            costs[i,j] = 2-dc-ac + np.r_[ds,ass].clip(0,cfg.pair_ft).mean()/cfg.pair_ft
            data[i,j] = dict(drone_overlap=float(dc), aerial_overlap=float(ac))
    return [(i,j,data[i,j]) for i,j in zip(*linear_sum_assignment(costs)) if (i,j) in data]


def conflicts(stroke, other, cfg):
    """Detect interior crosses and sustained near-parallel overlap, not a shared endpoint."""
    a, b = [LineString(x['pts']) for x in (stroke, other)]
    if a.crosses(b):
        x = a.intersection(b)
        for q in getattr(x, 'geoms', (x,)):
            if q.geom_type == 'Point' and min(q.distance(a.boundary), q.distance(b.boundary)) > cfg.duplicate_ft:
                return True
    short, long = sorted((a,b), key=lambda l: l.length)
    if short.distance(long) >= cfg.duplicate_ft:
        return False
    near = short.intersection(long.buffer(cfg.duplicate_ft, cap_style='flat'))
    # A perpendicular approach over no more than the width of the band is not doubling.
    return near.length >= max(2*cfg.duplicate_ft, cfg.duplicate_share*short.length) or short.equals(long)
