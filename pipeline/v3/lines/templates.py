"""Whole ground-plane parking markings. Coordinates are east/north feet."""
import math

import numpy as np


def axis(deg):
    a = math.radians(deg)
    return np.array([math.cos(a), math.sin(a)])


def heading(v):
    return math.degrees(math.atan2(v[1], v[0]))


def stripes(outline, angle, spacing, phase=0):
    """Clip a periodic set of parallel lines to an outline (including concave outlines)."""
    p = np.asarray(outline, float)
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    if len(p) < 3 or spacing <= 0:
        raise ValueError('Invalid striped zone polygon or spacing')
    d = axis(angle)
    n = d[::-1] * [-1, 1]
    offset = p @ n
    levels = np.arange(math.floor((offset.min()-phase)/spacing)+1,
                       math.ceil((offset.max()-phase)/spacing)) * spacing + phase
    for level in levels:
        intersections = []
        for a, b, va, vb in zip(p, np.roll(p, -1, axis=0), offset, np.roll(offset, -1)):
            if min(va, vb) <= level < max(va, vb):
                intersections.append((a+(b-a)*(level-va)/(vb-va)) @ d)
        intersections.sort()
        for a, b in zip(intersections[::2], intersections[1::2]):
            if b-a > .05:
                yield [a*d+level*n, b*d+level*n]


def geometry(template):
    """Return named paths, in ground feet, with stable anchor addresses."""
    s = template['settings']
    kind = template['type']
    result = {}

    def add(key, points, color=None, fill=False):
        p = np.asarray(points, float)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < (3 if fill else 2) or not np.isfinite(p).all():
            raise ValueError(f"Invalid path {template['id']}/{key}")
        result[key] = dict(feet=p, color=color or template['color'], fill=fill, width_ft=1/3)

    def outline(key, points, color=None):
        p = np.asarray(points, float)
        if not np.allclose(p[0], p[-1]):
            p = np.vstack([p, p[0]])
        add(key, p, color)

    def hatch(key, settings, color=None):
        outline(key, settings['outline_ft'], color)
        for i, path in enumerate(stripes(settings['outline_ft'], settings['stripe_angle_deg'],
                                         settings['stripe_spacing_ft'], settings.get('stripe_phase_ft', 0))):
            add(f'{key}:stripe:{i}', path, color)

    if kind == 'stall_row':
        def half(r, prefix):
            start = np.asarray(r['start_ft'])
            step = axis(r['heading_deg']) * r['step_ft']
            span = axis(r['heading_deg']+r['stall_angle_deg']) * r['length_ft']
            count = r['stall_count']
            if not isinstance(count, int) or not 1 <= count <= 500 or min(r['step_ft'], r['length_ft']) <= 0:
                raise ValueError(f"Invalid row settings: {template['id']}")
            for i in range(count+1):
                a = start+i*step
                add(f'{prefix}{i}', [a, a+span])
        half(s, 'boundary:')
        if 'opposite' in s:
            half(s['opposite'], 'opposite:')
            add('center_divider', s['divider_ft'])
    elif kind == 'striped_zone':
        hatch('outline', s)
    elif kind == 'ada_stall':
        outline('stall', s['outline_ft'])
        if s.get('aisle'):
            hatch('aisle', s['aisle'], s['aisle'].get('color'))
        for i, points in enumerate(s.get('symbol_ft', [])):
            add(f'symbol:{i}', points, s.get('symbol_color'))
    elif kind == 'direction_arrow':
        shape = s.get('shape', 'straight')
        polygons = {
            'straight': [(0,-.08),(.63,-.08),(.63,-.22),(1,0),(.63,.22),(.63,.08),(0,.08)],
            'turn': [(0,-.08),(.55,-.08),(.55,.23),(.39,.23),(.63,.59),(.87,.23),(.71,.23),(.71,.08),(0,.08)],
        }
        q = np.asarray(polygons[shape], float) * s['length_ft']
        if s.get('mirror'):
            q[:,1] *= -1
        d = axis(s['heading_deg'])
        add('arrow', np.asarray(s['start_ft'])+q@np.stack([d,d[::-1]*[-1,1]]), fill=True)
    elif kind == 'single_line':
        add('line', s['endpoints_ft'])
    else:
        raise ValueError(f'Unknown template type: {kind}')
    return result


def row_settings(row):
    """Compress ordered, traced stripe segments into one evenly spaced row."""
    q = np.array(row['lines_ft'], float)
    count = row['stall_count']
    if len(q) != count+1:
        raise ValueError(f"Boundary count mismatch for {row['id']}")
    spans = q[:,1]-q[:,0]
    spans[spans @ spans[0] < 0] *= -1
    d = np.median(np.diff(q.mean(axis=1), axis=0), axis=0)
    v = np.median(spans, axis=0)
    start = np.median(q.mean(axis=1)-np.arange(len(q))[:,None]*d, axis=0)-v/2
    return dict(start_ft=start.tolist(), heading_deg=heading(d), stall_count=count,
                step_ft=float(np.linalg.norm(d)), stall_angle_deg=(heading(v)-heading(d)+180)%360-180,
                length_ft=float(np.linalg.norm(v)))


def instantiate(inventory, extras=()):
    """Build parametric row instances and append reviewed typed overhead reads."""
    rows = [dict(id=r['id'], type='stall_row', settings=row_settings(r), color=r['color'],
                 confidence=r['confidence'], overhead_source=inventory['source']) for r in inventory['rows']]
    items = rows + [dict(t, overhead_source=inventory['source']) for t in extras]
    if len({t['id'] for t in items}) != len(items):
        raise ValueError('Duplicate template IDs')
    for t in items:
        geometry(t)
    return items
