"""Session state -> trace.json (the schema `lines loop --trace` reads) and trace_v22method.json
(the same plus each handicap group's shared grid), and the top-down overlay pictures."""
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from . import geom

LOOP_ZONE_KEYS = ('id', 'type', 'row', 'end', 'outline', 'edges', 'stripe_angle_deg', 'stripe_spacing_px', 'color', 'note', 'points')


def _end(row, poly):
    """'start' or 'end' of the row nearest a part (by the row's stall-line order)."""
    lines = row.get('stall_lines') or []
    if len(lines) < 2 or poly is None:
        return None
    c = np.asarray(poly.centroid.coords[0])
    d0 = np.linalg.norm(np.asarray(lines[0], float).mean(0) - c)
    d1 = np.linalg.norm(np.asarray(lines[-1], float).mean(0) - c)
    return 'start' if d0 < d1 else 'end'


def part_zone_id(group_id, i, kind):
    """Zone id of a group's i-th part (None for stalls, which are not zones)."""
    return None if kind == 'stall' else f"{group_id}{'A' if kind == 'aisle' else 'T'}{i}"


def link_parts(groups):
    """Copies of `groups` whose aisle and triangle parts carry the id of the zone exported for them,
    so a reader (the grader) scores those zones through their group and not a second time."""
    return [dict(g, parts=[dict(p, zone_id=part_zone_id(g['id'], i, p['kind'])) for i, p in enumerate(g.get('parts', []))])
            for g in groups]


def group_zones(groups, rows):
    """Handicap groups as loop zones: striped aisles -> access_aisle, end triangles -> end_triangle.
    Every zone of a group carries the group's one grid (angle, spacing) and its id in `group`."""
    out = []
    for g in groups:
        grid = g.get('grid') or {}
        row = rows.get(g.get('row'), {})
        for i, part in enumerate(g.get('parts', [])):
            if part['kind'] == 'stall':
                continue
            p = geom.poly(part['polygon'])
            out.append(dict(id=part_zone_id(g['id'], i, part['kind']),
                            type='access_aisle' if part['kind'] == 'aisle' else 'end_triangle',
                            row=g.get('row'), end=_end(row, p), outline=[[round(x, 2), round(y, 2)] for x, y in part['polygon']],
                            edges=[dict(painted=True, against=None) for _ in part['polygon']],
                            stripe_angle_deg=round(grid['angle_deg'], 2) if grid else None,
                            stripe_spacing_px=round(grid['pitch_px'], 3) if grid else None,
                            color='blue', group=g['id'],
                            note=f"handicap group {g['id']} ({g.get('chosen')}); one shared grid; flags: {'; '.join(g.get('flags', [])) or 'none'}"))
    return out


def build(layout, groups, overhead_meta, extra=None):
    """(trace, trace_v22method) dicts."""
    rows = {r['id']: r for r in layout.get('rows', [])}
    gz = group_zones(groups, rows)
    zones = [z for z in layout.get('zones', []) if not (z.get('type') == 'access_aisle' and z.get('group') in {g['id'] for g in groups})]
    loop_zones = [{k: z[k] for k in LOOP_ZONE_KEYS if k in z} for z in zones] + [{k: z[k] for k in LOOP_ZONE_KEYS + ('group',) if k in z} for z in gz]
    over = {k: overhead_meta[k] for k in ('to_feet', 'pixel_ft', 'size', 'source') if k in overhead_meta}
    trace = dict(lot_box=layout.get('lot_box'), rows=layout.get('rows', []), zones=loop_zones,
                 matches=layout.get('matches', []), lot_photo=layout.get('lot_photo', []),
                 notes=layout.get('notes', ''), overhead=over, tracer='v22method')
    full = dict(trace, zones=zones + gz, groups=link_parts(groups), buildings=layout.get('buildings', []), **(extra or {}))
    return trace, full


def draw(im, box, scale, trace_full, thick=2):
    """Vectors of a v22method trace on a picture of `box` scaled by `scale`."""
    x0, y0 = box[0], box[1]
    P = lambda p: (int(round((p[0] - x0) * scale)), int(round((p[1] - y0) * scale)))
    for r in trace_full.get('rows', []):
        for s in r.get('stall_lines', []):
            if np.asarray(s).shape == (2, 2):
                cv.line(im, P(s[0]), P(s[1]), (255, 255, 255), thick, cv.LINE_AA)
        if r.get('divider') and r.get('kind') == 'double':
            cv.line(im, P(r['divider'][0]), P(r['divider'][1]), (255, 255, 255), thick, cv.LINE_AA)
    gids = {g['id'] for g in trace_full.get('groups', [])}
    for z in trace_full.get('zones', []):
        if z.get('group') in gids or z.get('type') in ('arrow', 'ada_symbol', 'island', 'unrecognised'):
            continue
        ring = z.get('outline') or []
        col = (255, 160, 40) if z.get('color') == 'blue' else (0, 215, 255)
        edges = z.get('edges') or []
        for k in range(len(ring)):
            e = edges[k] if k < len(edges) and isinstance(edges[k], dict) else {}
            if e.get('painted') is not False:
                cv.line(im, P(ring[k]), P(ring[(k + 1) % len(ring)]), col, thick, cv.LINE_AA)
        for s in z.get('stripes', []):
            cv.line(im, P(s[0]), P(s[1]), col, max(1, thick - 1), cv.LINE_AA)
    for g in trace_full.get('groups', []):
        for part in g.get('parts', []):
            col = (90, 255, 90) if part['kind'] == 'stall' else (255, 160, 40)
            cv.polylines(im, [np.array([P(p) for p in part['polygon']], np.int32)], True, col, thick, cv.LINE_AA)
        for s in g.get('stripes', []):
            cv.line(im, P(s[0]), P(s[1]), (255, 160, 40), max(1, thick - 1), cv.LINE_AA)
    return im


def pictures(image, trace_full, out, review=None, max_side=4000):
    """Top-down pictures. `out` gets vectors only (no overhead pixels: aerial imagery stays out of
    shared folders): the full lot and one crop per handicap group on a dark ground. `review`
    (optional, a private folder) also gets the same pictures over the overhead."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    box = trace_full.get('lot_box')
    if not box:
        return []
    x0, y0, x1, y1 = [int(v) for v in box]
    scale = min(1., max_side / max(x1 - x0, y1 - y0))
    size = (int((x1 - x0) * scale), int((y1 - y0) * scale))
    files = []
    b = draw(np.full((size[1], size[0], 3), 30, np.uint8), box, scale, trace_full)
    cv.imwrite(str(out / 'topdown_vectors.jpg'), b, [cv.IMWRITE_JPEG_QUALITY, 90]); files.append(out / 'topdown_vectors.jpg')
    if review is not None:
        review = Path(review); review.mkdir(parents=True, exist_ok=True)
        base = cv.resize(np.ascontiguousarray(image[y0:y1, x0:x1]), size, interpolation=cv.INTER_AREA)
        a = draw(base, box, scale, trace_full)
        cv.imwrite(str(review / 'topdown_overlay.jpg'), a, [cv.IMWRITE_JPEG_QUALITY, 88]); files.append(review / 'topdown_overlay.jpg')
    pf = float(trace_full.get('overhead', {}).get('pixel_ft', .2))
    for g in trace_full.get('groups', []):
        pg = geom.union([geom.poly(p['polygon']) for p in g.get('parts', [])])
        if pg.is_empty:
            continue
        gx0, gy0, gx1, gy1 = [int(v) for v in pg.buffer(25. / pf).bounds]
        gx0, gy0 = max(0, gx0), max(0, gy0)
        s = 900. / max(1, gx1 - gx0)
        one = dict(trace_full, rows=trace_full.get('rows', []), zones=[], groups=[g])
        shape = (int((gy1 - gy0) * s), int((gx1 - gx0) * s), 3)
        gv = draw(np.full(shape, 30, np.uint8), [gx0, gy0], s, one)
        p = out / f"group_{g['id']}_vectors.jpg"; cv.imwrite(str(p), gv, [cv.IMWRITE_JPEG_QUALITY, 90]); files.append(p)
        if review is not None:
            gc = np.ascontiguousarray(image[gy0:gy1, gx0:gx1])
            gi = draw(cv.resize(gc, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC), [gx0, gy0], s, one)
            p = review / f"group_{g['id']}.jpg"; cv.imwrite(str(p), gi, [cv.IMWRITE_JPEG_QUALITY, 88]); files.append(p)
    return files


def write(out, layout, groups, overhead_meta, extra=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    trace, full = build(layout, groups, overhead_meta, extra)
    (out / 'trace.json').write_text(json.dumps(trace, indent=1))
    (out / 'trace_v22method.json').write_text(json.dumps(full, indent=1))
    return trace, full
