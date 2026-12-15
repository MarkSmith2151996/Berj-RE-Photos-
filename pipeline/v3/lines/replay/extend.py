"""Extend a frozen replay trace with traces of further screenshots, in one metric ground frame.

The base trace keeps every mark exactly as it is. An added trace only fills in outside the
base trace's coverage: its strokes are clipped at the coverage edge, and where two added frames
overlap each point is owned by the frame that sees it deepest inside its picture, so nothing is
drawn twice. A row or zone that continues across an edge stays one group: an added group takes
the name of the base (or earlier added) group it matches where both frames see the ground.

Matching is geometric and kind-blind: two strokes match when they run within `dist_ft` of each
other, within `angle_deg`, along at least `overlap` of the shorter stroke's length.
"""
from collections import Counter, defaultdict

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import substring

from .place import exact


def marks_of(trace, to_ground, prefix=''):
    """The trace's explicit strokes and expanded grid stripes, in ground feet, with a group each."""
    result = []
    for m in exact(trace, to_ground):
        m = dict(m, id=prefix+m['id'], ground_ft=m.pop('pts'))
        for key in ('zone', 'row', 'grid'):
            if m.get(key):
                m[key] = prefix+m[key]
        m['group'] = m.get('zone') or m.get('row') or m['id']
        result.append(m)
    return result


def _axis_angle(p):
    d = np.asarray(p[-1], float) - np.asarray(p[0], float)
    return float(np.degrees(np.arctan2(d[1], d[0])) % 180)


def _angle_gap(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def _samples(line, step):
    n = max(2, int(np.ceil(line.length / step)) + 1)
    return shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0, line.length, n)))


def matches(first, second, region=None, *, dist_ft=1., angle_deg=5., overlap=.5, min_ft=2., step=.25):
    """Pairs (i, j) of marks of `first` and `second` that trace the same line inside `region`."""
    def parts(marks):
        out = []
        for i, m in enumerate(marks):
            line = LineString(m['ground_ft'])
            if region is not None:
                line = line.intersection(region)
            for piece in getattr(line, 'geoms', [line]):
                if piece.geom_type == 'LineString' and piece.length >= min_ft:
                    out.append((i, piece))
        return out
    a, b = parts(first), parts(second)
    if not a or not b:
        return []
    tree = shapely.STRtree([p for _, p in b])
    found = set()
    for i, line in a:
        for k in tree.query(line, predicate='dwithin', distance=dist_ft):
            j, other = b[k]
            if (i, j) in found or _angle_gap(_axis_angle(line.coords), _axis_angle(other.coords)) > angle_deg:
                continue
            short, long_ = (line, other) if line.length <= other.length else (other, line)
            pts = _samples(short, step)
            near = shapely.distance(shapely.points(pts), long_) <= dist_ft
            if near.mean() >= overlap:
                found.add((i, j))
    return sorted(found)


def agreement(added, base, region, **kw):
    """Share of added strokes inside `region` that match a base stroke, and the reverse."""
    pairs = matches(added, base, region, **kw)
    def inside(marks):
        ids = []
        for i, m in enumerate(marks):
            piece = LineString(m['ground_ft']).intersection(region)
            if piece.length >= kw.get('min_ft', 2.):
                ids.append(i)
        return ids
    a_in, b_in = inside(added), inside(base)
    a_hit, b_hit = {i for i, _ in pairs}, {j for _, j in pairs}
    by_kind = {}
    for kind in sorted({added[i]['type'] for i in a_in} | {base[j]['type'] for j in b_in}):
        ai = [i for i in a_in if added[i]['type'] == kind]
        bj = [j for j in b_in if base[j]['type'] == kind]
        by_kind[kind] = dict(added=len(ai), added_matched=sum(i in a_hit for i in ai),
                             base=len(bj), base_matched=sum(j in b_hit for j in bj))
    same_kind = sum(added[i]['type'] == base[j]['type'] for i, j in pairs)
    return dict(added=len(a_in), added_matched=len(a_hit & set(a_in)), base=len(b_in), base_matched=len(b_hit & set(b_in)),
                added_share=len(a_hit & set(a_in)) / len(a_in) if a_in else None,
                base_share=len(b_hit & set(b_in)) / len(b_in) if b_in else None,
                pairs=len(pairs), pairs_same_kind=same_kind, by_kind=by_kind,
                unmatched_added=[added[i]['id'] for i in a_in if i not in a_hit],
                unmatched_base=[base[j]['id'] for j in b_in if j not in b_hit])


def _depth(poly, pts):
    inside = shapely.contains_xy(poly, pts[:, 0], pts[:, 1])
    return np.where(inside, shapely.distance(shapely.points(pts), poly.exterior), -np.inf)


def _keep_runs(line, keep, step):
    n = max(2, int(np.ceil(line.length / step)) + 1)
    t = np.linspace(0, line.length, n)
    pts = shapely.get_coordinates(shapely.line_interpolate_point(line, t))
    ok = keep(pts)
    runs, start = [], None
    for k, flag in enumerate(ok):
        if flag and start is None:
            start = k
        if (not flag or k == n - 1) and start is not None:
            end = k if flag else k - 1
            runs.append((t[start], t[end]))
            start = None
    return [substring(line, a, b) for a, b in runs if b > a]


def extend(base, covered, added, *, min_ft=.75, step=.25, link=None, **kw):
    """Merge `base` marks with added frames outside `covered`.

    `added` is a list of (marks, footprint polygon) in priority order. Returns the merged marks
    and a ledger of what was kept, clipped, dropped and renamed. `link` overrides the matching
    options used to join groups across an edge.
    """
    footprints = [fp for _, fp in added]
    link = dict(kw, **(link or {}))
    # Group joins: added groups follow the base group (or an earlier frame's group) they match.
    parent = {}
    def root(g):
        while parent.get(g, g) != g:
            g = parent[g]
        return g
    joins = []
    for k, (marks, fp) in enumerate(added):
        others = [(base, fp.intersection(covered), 'base')] + [(added[j][0], fp.intersection(footprints[j]), f'frame {j}')
                                                                for j in range(k)]
        for other, region, label in others:
            if region.is_empty:
                continue
            votes = defaultdict(Counter)
            for i, j in matches(marks, other, region, **link):
                votes[marks[i]['group']][other[j]['group']] += 1
            for g, c in votes.items():
                target, n = c.most_common(1)[0]
                if root(g) == g and root(target) != g:
                    parent[g] = root(target)
                    joins.append(dict(group=g, joined=root(target), via=label, matched_strokes=n))
    merged = [dict(m) for m in base]
    ledger = []
    for k, (marks, fp) in enumerate(added):
        rivals = [footprints[j] for j in range(len(added)) if j != k]
        def keep(pts, fp=fp, rivals=rivals):
            ok = ~shapely.contains_xy(covered, pts[:, 0], pts[:, 1])
            mine = _depth(fp, pts)
            for r in rivals:
                ok &= mine >= _depth(r, pts)
            return ok
        for m in marks:
            line = LineString(m['ground_ft'])
            pieces = [p for p in _keep_runs(line, keep, step) if p.length >= min_ft]
            group = root(m['group'])
            if not pieces:
                ledger.append(dict(id=m['id'], frame=k, action='dropped: inside coverage or owned by another frame'))
                continue
            whole = len(pieces) == 1 and abs(pieces[0].length - line.length) < 1e-6
            for n, piece in enumerate(pieces):
                ident = m['id'] if len(pieces) == 1 else f"{m['id']}#{n}"
                merged.append(dict(m, id=ident, ground_ft=[list(c) for c in (m['ground_ft'] if whole else piece.coords)],
                                   group=group, frame=k, clipped=not whole))
            ledger.append(dict(id=m['id'], frame=k, action='kept' if whole else f'clipped to {len(pieces)} piece(s)',
                               group=group, renamed=group != m['group']))
    ids = [m['id'] for m in merged]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate merged mark IDs')
    return merged, dict(joins=joins, marks=ledger)


def outline(zone, to_ground):
    """A replay zone's clip polygon in ground feet."""
    from ..natural.ground import apply
    return Polygon(apply(to_ground, zone['polygon']), [apply(to_ground, h) for h in zone.get('holes', [])]).buffer(0)
