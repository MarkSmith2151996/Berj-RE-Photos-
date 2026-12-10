"""Synthetic tests for the RE-061 additions to autotrace (no photo needed).

  PYTHONPATH=. .venv/bin/python -m pytest -q pipeline/v3/lines/autotrace/test_autotrace.py
"""
import json

import numpy as np

from pipeline.v3.lines.autotrace import lot, paint, shape as sh, trace as tr


def test_known_lines_match_only_their_own_line():
    known = dict(segs=[[[0., 0.], [0., 20.]]], tol_ft=2.5, ang_deg=5.)
    on = sh.Line([0.4, 2.], [0., 1.], 0, 10)
    beside = sh.Line([4., 2.], [0., 1.], 0, 10)
    across = sh.Line([-5., 10.], [1., 0.], 0, 10)
    beyond = sh.Line([0., 40.], [0., 1.], 0, 10)
    assert tr.is_known(on, known)
    assert not tr.is_known(beside, known)
    assert not tr.is_known(across, known)
    assert not tr.is_known(beyond, known)


def test_hidden_end_rule_uses_the_last_stretch():
    st = np.array([0, 0, 0, 2, 2, 2, 2, 2, 2, 2])
    blk = np.zeros(len(st), bool); blk[1] = True              # a pole over the bare stretch before the paint
    saved = set(tr.FIXES)
    try:
        tr.FIXES.clear(); tr.FIXES.update({'hidden_ends'})
        assert tr._end_status(st, blk) == 'hidden'
        assert tr._end_status(st, np.zeros(len(st), bool)) == 'visible'
        tr.FIXES.clear()
        assert tr._end_status(st, blk) == 'visible'               # the RE-059 rule alone
    finally:
        tr.FIXES.clear(); tr.FIXES.update(saved)


def test_dark_lines_find_a_thin_dark_line_only():
    img = np.full((80, 80), 120, np.float32)
    img[40:42, 5:75] = 60                                          # a wire seen from above
    widths = [(th, 3.0) for th in np.arange(8) * np.pi / 8]
    bg = np.full_like(img, 120)
    m = paint.dark_lines(img, widths, bg)
    assert m[38:44, 20:60].any() and not m[:30].any()
    assert not paint.dark_lines(np.full((80, 80), 120, np.float32), widths, bg).any()


def test_rows_give_pitch_and_double_row_depth():
    # aerial px == feet (identity overhead) for the test
    stall = lambda x, side: [[x, 0.], [x, 18. * side]]
    trace = dict(overhead=dict(to_feet=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
                 rows=[dict(id='R1', kind='double', divider=[[0, 0], [40, 0]],
                            stall_lines=[stall(x, s) for x in (0, 10, 20, 30, 40) for s in (1, -1)])],
                 zones=[dict(id='Z1', type='end_triangle', outline=[[0, 0], [-12, 0], [0, 18]], color='yellow'),
                        dict(id='Z2', type='arrow', outline=[[0, 0], [1, 0], [0, 1]], color='yellow')])
    M = lot.measure_rows(trace)
    assert abs(M['stall_pitch_ft'] - 10) < 1e-6
    assert abs(M['double_row_ft'] - 36) < 1e-6
    assert [z['id'] for z in M['zones']] == ['Z1']                 # arrows are not striped zones
    assert abs(M['zone_max_ft'] - np.hypot(12, 18)) < 1e-2


def test_marks_leave_hidden_spans_and_flagged_zones_out(tmp_path):
    src = dict(frame='ground feet', ground_to_photo=np.eye(3).tolist(), marks=[
        dict(id='R1/s0', type='stall', kind='line', pts=[[0, 0], [0, 18]], color='yellow'),
        dict(id='Z1/h0', type='stripe', kind='stripe', pts=[[1, 1], [2, 2]], color='yellow'),
        dict(id='Z9', type='arrow', kind='fill', pts=[[5, 5], [6, 5], [5, 6]], color='yellow')])
    (tmp_path / 'm.json').write_text(json.dumps(src))
    stripe = dict(kind='stripe', drawn=True, pts=[[0, 0], [10, 0]],
                  spans=[dict(status='paint', t=[0, .4]), dict(status='hidden', t=[.4, .6]), dict(status='bare', t=[.6, 1])])
    zones = [dict(id='J000', decision='kept', aerial=['Z1'], colour='yellow', marks=[stripe]),
             dict(id='J001', decision='flagged', aerial=['Z5'], colour='blue', marks=[stripe])]

    class A: marks = tmp_path / 'm.json'; out = tmp_path
    doc = lot.build_marks(A, zones, log=lambda *x: None)
    types = [m['type'] for m in doc['marks']]
    assert 'stall' in types and 'arrow' in types                    # RE-058 lines and arrows unchanged
    auto = [m for m in doc['marks'] if m.get('source') == 'autotrace']
    assert len(auto) == 2 and all(m['zone'] == 'Z1' for m in auto)  # hidden middle left out; flagged zone left out
    assert doc['dropped_from_re058'] == ['Z1/h0']


def test_pick_zones_prefers_stripe_families_and_keeps_neighbours():
    from shapely.geometry import box
    from pipeline.v3.lines.autotrace.lot import pick_zones

    def cand(F, n_stripes, x):
        marks = [dict(kind='stripe', drawn=True)] * n_stripes + [dict(kind='edge', drawn=True)]
        return dict(f=dict(self=dict(F=F), marks=marks), fp=box(x, 0, x + 10, 10))
    a, b, c, d = cand(.90, 4, 0), cand(.95, 1, 1), cand(.70, 3, 20), cand(.50, 5, 40)
    taken = pick_zones([b, d, c, a], candidate_f=.6, min_stripes=3)
    # the 1-stripe fragment with the higher F loses to the full family it overlaps; the neighbour is added;
    # the family below the candidate line is not
    assert taken == [a, c]
    e = cand(.80, 2, 60)
    only = pick_zones([e, b], candidate_f=.6, min_stripes=3)
    assert only == [b] and not b['full']        # no stripe family at all: the single best, to be flagged
