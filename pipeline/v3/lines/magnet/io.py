"""Adapters for metric trace and placement documents; preserve source and whole group IDs."""
from dataclasses import replace

import numpy as np
from shapely import LineString, unary_union

from ..droneagent.compare import marks
from ..natural.ground import apply
from .align import Line, groups
from .merge import length


LINE_KINDS = {'stall_line','divider','zone_edge','stripe'}


def read_lines(doc, source, *, grids=True, warp=None):
    if 'lines' in doc:
        seq = marks(doc) if grids else doc['lines']
    else:
        seq = doc['marks']
    result = []
    ids = set()
    for row in seq:
        ident = str(row['id'])
        kind = row.get('type') or row['kind']
        kind = 'stall_line' if kind == 'line' else kind
        pts = np.asarray(next(row[k] for k in ('ground_ft','points','pts') if k in row),float)
        if pts.ndim!=2 or pts.shape[1]!=2 or not np.isfinite(pts).all() or len(pts)<2 or length(pts)==0:
            raise ValueError(f'Invalid metric stroke: {ident}')
        if warp is not None:
            pts = apply(warp,pts)
        zone = row.get('zone')
        group = row.get('group') or zone or row.get('row') or ident
        if ident in ids:
            raise ValueError(f'Duplicate input stroke ID: {ident}')
        ids.add(ident)
        result.append(Line(ident,kind,group,pts,source,kind not in LINE_KINDS,
                           (zone or group) if kind in ('zone_edge','stripe') else ''))
    return result


def retraces(doc):
    selected = [m for m in doc['marks'] if m.get('method')=='retrace' and
                (m.get('source')=='drone' or (m.get('source')=='native-strip' and m.get('owner')=='drone'))]
    result = []
    for source in ('drone','native-strip'):
        subset = [m for m in selected if m['source']==source]
        result.extend(replace(m,id='retrace/'+m.id) for m in read_lines(dict(marks=subset),source))
    return result


def insert_coarse(primary, document, ground, s):
    warp = ground.hi @ np.asarray(document['ground_to_photo']) if 'ground_to_photo' in document else None
    fallback = read_lines(document,'coarse',warp=warp)
    fine = unary_union([LineString(m.pts) for m in primary]).buffer(s.coarse_coverage_ft)
    selected, excluded = [], []
    for members in groups(fallback).values():
        # Do not split a row at the coverage edge; if any of the detail covers it, the detail owns it.
        target = excluded if any(fine.intersects(LineString(m.pts)) for m in members) else selected
        target.extend(replace(m,id='coarse/'+m.id,group='coarse/'+m.group,
                              outline='coarse/'+m.outline if m.outline else '') for m in members)
    return selected, excluded


def frame_select(layer, ground, frame, s):
    if frame is None:
        return layer, []
    x,y,u,v = frame
    pad = s.frame_margin_px
    kept, out = [], []
    for m in layer:
        pts = ground.to_photo(m.pts)
        inside = ((pts>[x-pad,y-pad]) & (pts<[u+pad,v+pad])).all(axis=1).any()
        (kept if inside else out).append(m)
    return kept, out
