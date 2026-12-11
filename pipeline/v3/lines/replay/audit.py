"""Flag parking line candidates in their own trace frame; never edit the trace."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon


@dataclass(frozen=True)
class Settings:
    min_pitch_anchors: int = 3
    angle_spread_multiplier: float = 4.0
    angle_jitter_pitch: float = 0.06  # lateral endpoint uncertainty / row pitch
    grid_error_pitch: float = 0.25
    duplicate_pitch: float = 0.22
    end_error_pitch: float = 0.30
    zone_inset_pitch: float = 0.035
    zone_run_pitch: float = 0.04
    other_length_pitch: float = 0.55


def axial(a, b):
    """Signed angular difference modulo 180 degrees."""
    return (a - b + 90) % 180 - 90


def unit(p):
    return p / np.linalg.norm(p)


def trend(x, y):
    """Median pairwise slope and median intercept in the local row frame."""
    i, j = np.triu_indices(len(x), 1)
    dx = x[j] - x[i]
    use = np.abs(dx) > 0.1 * np.ptp(x)
    m = float(np.median((y[j] - y[i])[use] / dx[use])) if use.any() else 0.
    return [m, float(np.median(y - m*x))]


def lattice(x, cfg):
    gaps = np.diff(np.sort(x))
    typical = float(np.median(gaps)) if len(gaps) else 0.
    if typical <= 0 or len(x) < cfg.min_pitch_anchors:
        return None, None
    # Try near-neighbor intervals. Distinct slots vote once, so duplicates and
    # half stalls cannot win merely by stacking votes in one slot.
    best = None
    for p in [typical, *gaps[(gaps > .65*typical) & (gaps < 1.4*typical)]]:
        for phase in x:
            k = np.rint((x-phase)/p)
            resid = abs(x-phase-k*p)/p
            good = resid <= cfg.grid_error_pitch
            slots = np.unique(k[good])
            loss = sum(min(resid[k == s]) for s in slots)
            key = (len(slots), -loss, -abs(p-typical))
            if best is None or key > best[0]:
                best = (key, k, resid, good)
    _, k, resid, good = best
    ix = [min(np.flatnonzero(good & (k == s)), key=lambda i: resid[i]) for s in np.unique(k[good])]
    if len(ix) < cfg.min_pitch_anchors:
        return None, None
    pitch, phase = trend(k[ix], x[ix])
    return pitch, phase


def loop_to_replay(trace: dict) -> dict:
    """Adapt loop/v22method row records without changing their aerial pixel frame."""
    lines = []
    for row in trace['rows']:
        rid = row['id']
        lines.extend(dict(id=f'{rid}/{i+1}', kind='stall_line', points=p, row=rid,
                          color=row.get('color')) for i, p in enumerate(row['stall_lines']))
        if row.get('divider'):
            lines.append(dict(id=f'{rid}/divider', kind='divider', points=row['divider'], row=rid))
    zones = [dict(id=z['id'], kind='striped' if z.get('stripe_angle_deg') is not None else z['type'],
                  polygon=z['outline'], holes=z.get('holes', [])) for z in trace.get('zones', [])]
    return dict(lines=lines, zones=zones, grids=[])


def audit(geometry: dict, cfg: Settings = Settings()) -> dict:
    """Return row models and candidate measurements. Flags are not verdicts."""
    rows, others, dividers = defaultdict(list), defaultdict(list), defaultdict(list)
    lines = geometry['lines']
    for line in lines:
        rid = line.get('row')
        if line['kind'] == 'stall_line':
            rows[rid].append(line)
        if rid is not None and line['kind'] == 'divider':
            dividers[rid].append(np.asarray(line['points'], float))
        if rid is not None and line['kind'] == 'other' and len(line['points']) == 2 and not line.get('zone'):
            others[rid].append(line)
    hatch = {i for grid in geometry.get('grids', []) for i in grid['zones']}
    hatch.update(l.get('zone') for l in lines if l['kind'] == 'stripe' and l.get('zone'))
    zones = {z['id']: Polygon(z['polygon'], z.get('holes', []))
             for z in geometry.get('zones', []) if z['id'] in hatch or
             z['kind'] in ('wedge', 'handicap', 'striped', 'access_aisle', 'end_triangle')}
    if any(not p.is_valid for p in zones.values()):
        raise ValueError('Invalid striped-zone polygon')
    models, records = {}, {}
    for rid, stalls in rows.items():
        pp = np.asarray([[l['points'][0], l['points'][-1]] for l in stalls], float)
        delta = pp[:, 1] - pp[:, 0]
        length = np.linalg.norm(delta, axis=1)
        if np.any(length == 0):
            raise ValueError(f'Degenerate stall in row {rid}')
        angle = np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) % 180
        seed = min(angle, key=lambda a: np.sum(abs(axial(angle, a))))
        center = float((seed + np.median(axial(angle, seed))) % 180)
        spread = float(1.4826*np.median(abs(axial(angle, center))))
        mid = pp.mean(axis=1)
        origin = np.median(mid, axis=0)
        guide = max(dividers[rid], key=lambda g: LineString(g).length, default=None)
        d = np.array([np.cos(np.radians(center)), np.sin(np.radians(center))])
        axis = (unit(guide[-1]-guide[0]) if guide is not None else
                np.linalg.svd(mid-origin, full_matrices=False)[2][0] if len(mid) > 1 and np.ptp(mid) else
                np.array([-d[1], d[0]]))
        if axis[np.argmax(abs(axis))] < 0:
            axis = -axis
        normal = np.array([-axis[1], axis[0]])
        x = (mid-origin) @ axis
        pitch, phase = lattice(x, cfg)
        scale = pitch or float(np.median(length))
        limit = max(cfg.angle_spread_multiplier * spread,
                    float(np.degrees(np.arctan(cfg.angle_jitter_pitch*scale/np.median(length)))))
        near = abs(axial(angle, center)) <= limit
        usable = near if np.count_nonzero(near) >= cfg.min_pitch_anchors else np.ones(len(stalls), bool)
        ends = np.sort((pp-origin) @ normal, axis=1)
        rails = [trend(x[usable], v[usable]) for v in ends.T] if len(stalls) >= cfg.min_pitch_anchors else []
        palette = Counter(l['color'] for l in np.asarray(stalls, object)[usable] if l.get('color'))
        top = palette.most_common(2)
        color = top[0][0] if top and (len(top) == 1 or top[0][1] > top[1][1]) else None
        models[rid] = dict(anchors=len(stalls), angle_deg=center, angle_spread_deg=spread,
                           angle_limit_deg=limit, pitch_px=pitch, phase_px=phase, origin_px=origin.tolist(),
                           axis=axis.tolist(), normal=normal.tolist(), end_rails=rails,
                           divider_px=guide.tolist() if guide is not None else None, color=color)
        candidates = stalls + [l for l in others[rid] if
                               np.linalg.norm(np.diff(l['points'], axis=0)) >= cfg.other_length_pitch*scale]
        cores = {key: p.buffer(-cfg.zone_inset_pitch*scale) for key, p in zones.items()}
        alt = []
        for i, l in enumerate(candidates):
            points = np.asarray(l['points'], float)
            step = points[-1]-points[0]
            a = float(np.degrees(np.arctan2(step[1], step[0])) % 180)
            da = float(abs(axial(a, center)))
            t = float((np.mean(points[[0, -1]], axis=0)-origin) @ axis)
            period = None if pitch is None else abs((t-phase+pitch/2) % pitch-pitch/2)
            rail_err = [abs(float(v-m*t-b)) for v, (m, b) in zip(np.sort((points[[0,-1]]-origin) @ normal), rails)]
            seg = LineString(points)
            inside = {k: seg.intersection(p).length for k, p in cores.items() if seg.intersects(p)}
            inside = {k: v for k, v in inside.items() if v > cfg.zone_run_pitch*scale}
            dup = {} if pitch is None else {s['id']: abs(float(t-x[j])) for j, s in enumerate(stalls)
                   if s is not l and abs(t-x[j]) < cfg.duplicate_pitch*pitch and abs(axial(a,angle[j])) <= limit}
            flags = []
            if da > limit:
                flags.append('angle'); alt.append((l['id'], a))
            if inside:
                flags.append('striped_zone')
            if period is not None and period > cfg.grid_error_pitch*pitch:
                flags.append('spacing')
            if dup:
                flags.append('near_duplicate')
            if rails and max(rail_err) > cfg.end_error_pitch*scale:
                flags.append('ends')
            if l.get('color') and color and l['color'] != color:
                flags.append('row_color')
            if l.get('color') == 'white':
                flags.append('white')
            if i >= len(stalls) and not set(flags) & {'angle', 'striped_zone', 'white'}:
                continue
            records[l['id']] = dict(id=l['id'], row=rid, kind=l['kind'], drawn_color=l.get('color'),
                visibility=l.get('visibility'), flags=flags, angle_deg=a, angle_delta_deg=da,
                row_pos_px=t, grid_error_px=period, grid_error_pitch=period/pitch if pitch else None,
                end_rail_error_px=rail_err, zone_interior_px=inside, duplicate_sep_px=dup,
                angle_family_peers=[])
        for id_, a in alt:
            records[id_]['angle_family_peers'] = [k for k, b in alt if k != id_ and abs(axial(a,b)) <= limit]
    for l in lines:
        if l.get('color') == 'white' and l['id'] not in records:
            rid = l.get('row')
            p = np.asarray(l['points'], float)
            a = float(np.degrees(np.arctan2(*(p[-1]-p[0])[::-1])) % 180)
            model = models.get(rid)
            records[l['id']] = dict(id=l['id'], row=rid, kind=l['kind'], drawn_color='white', flags=['white'],
                angle_deg=a, angle_delta_deg=float(abs(axial(a, model['angle_deg']))) if model else None)
    return dict(settings=asdict(cfg), rows=models, lines=list(records.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--loop', action='store_true', help='adapt a loop/v22method aerial trace')
    args = parser.parse_args()
    geometry = json.loads(args.trace.read_text())
    args.out.write_text(json.dumps(audit(loop_to_replay(geometry) if args.loop else geometry), indent=2, allow_nan=False)+'\n')
