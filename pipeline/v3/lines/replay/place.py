"""RE-054 registration adapter and exact config-B mark placement."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union

from .render import clip, stripes
from ..natural.ground import apply


def load(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=1))


def export(geometry, overhead, anchor_trace):
    """Compatibility document for the loop solve; never use its rebuilt marks as B output."""
    grid_lookup = {z: g for g in geometry['grids'] for z in g['zones']}
    rows, dividers, edges = defaultdict(list), {}, defaultdict(list)
    for s in geometry['lines']:
        a, b = s['points'][0], s['points'][-1]
        if s['kind'] == 'stall_line':
            rows[s.get('row') or 'unassigned'].append(s)
        elif s['kind'] == 'divider' and s.get('row'):
            old = dividers.get(s['row'])
            if old is None or np.linalg.norm(np.subtract(a,b)) > np.linalg.norm(np.subtract(*old)):
                dividers[s['row']] = [a,b]
        elif s.get('zone') and s['kind'] == 'zone_edge':
            edges[s['zone']].append(LineString(s['points']))
    typed_rows = []
    for name, ss in rows.items():
        segs = [[s['points'][0],s['points'][-1]] for s in ss]
        mid = np.mean(segs, axis=1)
        axis = np.linalg.svd(mid-mid.mean(0))[2][0]
        ix = np.argsort(mid @ axis)
        d = dividers.get(name)
        typed_rows.append(dict(id=name, kind='double' if d else 'single', divider=d,
                               color=ss[0]['color'], stall_lines=[segs[i] for i in ix],
                               inferred=[k for k,i in enumerate(ix) if ss[i].get('visibility') == 'inferred']))
    zones = []
    for z in geometry['zones']:
        ring = z['polygon']; g = grid_lookup.get(z['id'], {})
        support = unary_union(edges[z['id']]).buffer(1.)
        flags = []
        for a,b in zip(ring, ring[1:]+ring[:1]):
            edge = LineString([a,b])
            flags.append(dict(painted=bool(edge.length and edge.intersection(support).length >= .6*edge.length)))
        zones.append(dict(id=z['id'], type={'handicap':'access_aisle','wedge':'end_triangle','curved':'curb_zone','sign':'curb_zone'}.get(z['kind'],'unrecognised'),
                          row=z.get('row'), color=z['color'], outline=ring, edges=flags,
                          stripe_angle_deg=g.get('angle_deg'), stripe_spacing_px=g.get('pitch_px')))
    t = np.linalg.inv(overhead['to_feet']) @ anchor_trace['overhead']['to_feet']
    matches = [dict(m, aerial_px=apply(t, [m['aerial_px']])[0].tolist()) for m in anchor_trace['matches']]
    return dict(rows=typed_rows,zones=zones,matches=matches,overhead={k:overhead[k] for k in ('size','to_feet','pixel_ft')})


def exact(geometry, to_feet):
    """Emit B's explicit strokes and one union clip per grid; retain source IDs and ownership."""
    zones = {z['id']: z for z in geometry['zones']}
    marks = []
    for s in geometry['lines']:
        marks.append(dict(id=s['id'], kind='stripe' if s['kind']=='stripe' else 'line', type=s['kind'],
                          pts=apply(to_feet,s['points']).tolist(), color=s['color'], zone=s.get('zone'),
                          row=s.get('row'), visibility=s.get('visibility'), source='replay-B'))
    for g in geometry['grids']:
        group = g['zones']
        shape = unary_union([clip(zones[z]) for z in group])
        for i, seg in enumerate(stripes(shape,g)):
            marks.append(dict(id=f"{g['id']}/{i}", kind='stripe', type='stripe',
                              pts=apply(to_feet,seg).tolist(), color=g.get('color',zones[group[0]]['color']),
                              zone=group[0], grid=g['id'], source='replay-B'))
    return marks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('geometry','overhead','anchor_trace','out'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    save(a.out, export(load(a.geometry), load(a.overhead), load(a.anchor_trace)))
