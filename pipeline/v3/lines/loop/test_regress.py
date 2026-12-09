"""The regression scorer on a synthetic lot: it must place a reference by itself, mirror and one-stall ambiguity included."""
import json

import numpy as np

from . import regress
from .test_rules import FT, make_row, px


def _lot(tmp_path):
    """Three parallel angled rows with an end wedge each, as a loop trace."""
    rows, zones = [], []
    for n, (dx, dy, count) in enumerate(((0, 0, 8), (15, 60, 11), (-20, 120, 6))):
        r = make_row(60, count); move = lambda pts: [[x + dx / .25, y - dy / .25] for x, y in pts]
        r.update(id=f'R{n}', divider=move(r['divider']), stall_lines=[move(l) for l in r['stall_lines']]); rows.append(r)
        k = 1 / np.tan(np.radians(60)); end = 10 + (count - 1) * 9
        wedge = [[end + dx, dy], [end + k * 18 + dx, 18 + dy], [end + 14 + dx, dy]]
        zones.append(dict(id=f'Z{n}', type='end_triangle', row=f'R{n}', outline=px(wedge)))
    path = tmp_path / 'trace.json'
    path.write_text(json.dumps(dict(overhead=dict(to_feet=FT), rows=rows, zones=zones)))
    return path


def _reference(trace, tmp_path, drop=0):
    """The same lot as a geometry export in its own mirrored, rotated, scaled pixels."""
    t = np.radians(17.); rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    to_px = lambda pts: ((np.asarray(pts, float) @ rot.T) * [1, -1] / .44 + [300, 500]).round(1).tolist()
    stroke = lambda i, cls, pts: dict(id=f's{i}', **{'class': cls}, row_id='r', geometry=dict(type='LineString', coordinates=to_px(pts)))
    stalls = trace['stalls'][drop:]
    g = dict(strokes=[stroke(i, 'stall_separator', s) for i, s in enumerate(stalls)] +
                     [stroke(100 + i, 'row_divider', d) for i, d in enumerate(trace['dividers'])],
             areas=[{'id': z['id'], 'class': 'exclusion_area', 'geometry': dict(type='Polygon', coordinates=[to_px(z['ring'])])} for z in trace['zones']])
    path = tmp_path / 'geometry.json'; path.write_text(json.dumps(g)); return path


def test_reference_is_placed_without_being_told_where_it_is(tmp_path):
    trace = regress.load_trace(_lot(tmp_path))
    s = regress.score(regress.load_reference(_reference(trace, tmp_path)), trace)
    assert s['registration']['mirrored'] and s['stall_lines']['found'] == s['stall_lines']['reference'] == 25
    assert s['stall_lines']['median_ft'] < .2 and s['dividers']['found'] == 3 and s['dividers']['ends_found'] == 6
    assert s['areas']['found'] == 3 and s['areas']['type_agrees'] == 3      # not one stall along: the wedges overlap


def test_lines_missing_from_the_reference_are_counted_on_the_trace_side(tmp_path):
    trace = regress.load_trace(_lot(tmp_path))
    s = regress.score(regress.load_reference(_reference(trace, tmp_path, drop=3)), trace)
    assert s['stall_lines']['found'] == s['stall_lines']['reference'] == 22
    assert s['trace']['stall_lines'] == 25 and s['trace']['with_a_reference_line'] == 22
