import numpy as np
from shapely.geometry import box

from pipeline.v3.lines.replay.extend import agreement, extend, marks_of, matches


def stroke(ident, pts, group, kind='stall_line'):
    return dict(id=ident, type=kind, ground_ft=[list(map(float, p)) for p in pts], group=group, row=group)


def row(prefix, group, xs, y0=0., y1=18., dx=0.):
    return [stroke(f'{prefix}{i}', [(x+dx, y0), (x+dx, y1)], group) for i, x in enumerate(xs)]


def test_base_is_untouched_and_added_fills_outside_only():
    covered = box(-1, -5, 50, 30)
    base = row('b', 'R', np.arange(0, 50, 9))
    added = row('a', 'A', np.arange(0, 100, 9), dx=.3)          # same row, seen past the edge
    merged, ledger = extend(base, covered, [(added, box(20, -10, 120, 40))])
    assert merged[:len(base)] == base
    new = merged[len(base):]
    assert all(min(p[0] for p in m['ground_ft']) > 50 for m in new)
    # The continuation joins the base row instead of starting a second half.
    assert {m['group'] for m in new} == {'R'}
    assert ledger['joins'][0]['joined'] == 'R'


def test_stroke_crossing_the_edge_is_clipped_at_the_edge():
    covered = box(0, 0, 10, 10)
    added = [stroke('x', [(5, 5), (25, 5)], 'Z', 'zone_edge')]
    merged, _ = extend([], covered, [(added, box(-5, -5, 40, 20))])
    (m,) = merged
    assert abs(m['ground_ft'][0][0] - 10) <= .25 and m['ground_ft'][-1] == [25., 5.]
    assert m['clipped']


def test_two_added_frames_draw_their_overlap_once():
    covered = box(-100, -100, -90, -90)
    a = row('a', 'A', np.arange(0, 60, 9))
    b = row('b', 'B', np.arange(0, 60, 9), dx=.2)
    merged, ledger = extend([], covered, [(a, box(-10, -10, 40, 30)), (b, box(20, -10, 70, 30))])
    xs = sorted(round(m['ground_ft'][0][0]) for m in merged)
    assert len(xs) == len(set(xs)) == 7
    assert {m['group'] for m in merged} == {'A'}


def test_agreement_counts_lines_within_tolerance():
    base = row('b', 'R', np.arange(0, 45, 9))
    good = row('g', 'G', np.arange(0, 45, 9), dx=.6)
    tilted = [stroke('t', [(0, 0), (18 * np.tan(np.radians(9)), 18)], 'T')]
    far = row('f', 'F', [4.5])
    region = box(-5, -5, 50, 25)
    r = agreement(good + tilted + far, base, region)
    assert r['added'] == 7 and r['added_matched'] == 5 and r['base_matched'] == 5
    assert set(r['unmatched_added']) == {'t', 'f0'}
    assert not matches(row('x', 'X', [0], dx=1.2), base, region)


def test_marks_of_prefixes_ids_and_groups():
    trace = dict(lines=[dict(id='s1', kind='stall_line', color='yellow', points=[[0, 0], [0, 10]], row='r1')],
                 zones=[dict(id='w', kind='wedge', color='yellow', polygon=[[0, 0], [10, 0], [10, 10]])],
                 grids=[dict(id='g', zones=['w'], angle_deg=45, pitch_px=2, phase_px=0)])
    marks = marks_of(trace, np.diag([.5, .5, 1.]), 'f0/')
    assert marks[0]['id'] == 'f0/s1' and marks[0]['group'] == 'f0/r1' and marks[0]['ground_ft'][1] == [0., 5.]
    assert all(m['group'] == 'f0/w' for m in marks[1:]) and len(marks) > 2
