"""The drone-trace correction and the older-trace reader. Run: python -m pytest pipeline/v3/lines/onetoone/test_follow.py"""
import numpy as np
import pytest

from pipeline.v3.lines.magnet.io import read_lines
from pipeline.v3.lines.onetoone.convert import one_to_one
from pipeline.v3.lines.onetoone.follow import Settings, doubles, follow, without_returns
from pipeline.v3.lines.onetoone.paint import Photo, length
from pipeline.v3.lines.onetoone.place import read_trace
from pipeline.v3.lines.onetoone.test_onetoone import lot

DIP = [[10, 40], [35, 40], [41, 40.25], [48, 40.5], [58, 40.5], [65, 40.25], [71, 40], [110, 40]]      # 6 in off for part of its length
STROKE = [[41, 40.25], [48, 40.5], [58, 40.5], [65, 40.25]]


def photo_of(paths, **kw):
    im, g = lot([(a, b) for p in paths for a, b in zip(p[:-1], p[1:])], **kw)
    return Photo(im, np.linalg.inv(g), np.ones(im.shape[:2], np.uint8))


def run(paint, lines, strokes, share=.8, covers=None, photo=None):
    """``lines``: {id: (kind, points)} placed lines of one marking; ``strokes``: the same for the drone."""
    photo = photo or photo_of(paint)
    marks = [dict(id=i, kind=k, marking='m', color='yellow', pts=np.array(p, float)) for i, (k, p) in lines.items()]
    final = {m['id']: dict(id=m['id'], pts=m['pts'], share=share.get(m['id'], 1.) if isinstance(share, dict) else share) for m in marks}
    drone = read_lines(dict(marks=[dict(id=i, type=k, ground_ft=p, color='yellow') for i, (k, p) in strokes.items()]), 'drone')
    covers = np.zeros(photo.im.shape[:2], np.uint8) if covers is None else covers
    return follow(marks, final, set(lines), drone, photo, covers)


def verdicts(log):
    return [r['verdict'] for r in log['stretches']]


LONG = {'a': ('stall_line', [[10, 40], [110, 40]])}


def test_a_dip_is_followed_with_a_smooth_bend():
    new, log = run([DIP], LONG, {'d': ('stall_line', STROKE)})
    p = new['a']
    assert verdicts(log) == ['moved']
    on = np.interp([49, 53, 57], p[:, 0], p[:, 1])
    assert np.abs(on-40.5).max() < .1                                           # on the paint in the dip
    assert np.abs(p[[0, -1]]-[[10, 40], [110, 40]]).max() < .05                 # and back on its old course at both ends
    x = np.linspace(p[0, 0], p[-1, 0], 400)
    slope = np.degrees(np.arctan(np.gradient(np.interp(x, p[:, 0], p[:, 1]), x)))
    heading = np.degrees(np.arctan2(*np.diff(p, axis=0).T[::-1]))
    assert np.abs(slope).max() < 4 and np.abs(np.diff(heading)).max() < 1.5     # no kink
    assert np.linalg.norm(np.diff(p, axis=0), axis=1).max() < 2 and length(p) == pytest.approx(100, abs=.2)     # no step, no gap


def test_a_whole_offset_keeps_a_straight_line_straight():
    new, _ = run([[[20, 40.4], [50, 40.4]]], {'a': ('stall_line', [[20, 40], [50, 40]])}, {'d': ('stall_line', [[20, 40.4], [50, 40.4]])})
    assert len(new['a']) == 2 and np.abs(new['a'][:, 1]-40.4).max() < .03


@pytest.mark.parametrize('share, stroke, why', [
    (.97, STROKE, 'left alone'), (.8, [[35, 41], [70, 41]], 'more than 9 in'), (None, STROKE, 'moved')])
def test_score_and_distance_limits(share, stroke, why):
    new, log = run([DIP], LONG, {'d': ('stall_line', stroke)}, share)
    assert why in verdicts(log)[0] and bool(new) == (why == 'moved')


def test_another_kind_of_mark_is_not_the_same_line():
    assert run([DIP], LONG, {'d': ('stripe', STROKE)})[0] == {}


def test_the_neighbours_stroke_is_refused():
    lines = {'a': ('stall_line', [[20, 40], [60, 40]]), 'b': ('stall_line', [[20, 40.9], [60, 40.9]])}
    new, log = run([[[20, 40.5], [60, 40.5]]], lines, {'d': ('stall_line', [[20, 40.5], [60, 40.5]])}, {'a': .5, 'b': .99})
    row = next(r for r in log['stretches'] if r['id'] == 'a')
    assert new == {} and 'another parallel line' in row['verdict'] and row['rival'] == 'b' and row['rival_off_in'] > 0


@pytest.mark.parametrize('beyond_in, refused', [(1.6, True), (2.4, False), (-1.6, True)])
def test_the_rival_margin_is_two_inches_either_side_of_it(beyond_in, refused):
    """Our line is 6 in from the stroke; the rival line is that far plus or minus a little on the other side."""
    far = .5+beyond_in/12
    lines = {'a': ('stall_line', [[20, 40], [60, 40]]), 'b': ('stall_line', [[20, 40.5+far], [60, 40.5+far]])}
    new, log = run([[[20, 40.5], [60, 40.5]]], lines, {'d': ('stall_line', [[20, 40.5], [60, 40.5]])}, {'a': .5, 'b': .99})
    row = next(r for r in log['stretches'] if r['id'] == 'a')
    assert ('another parallel line' in row['verdict'], 'a' in new) == (refused, not refused)
    if refused:
        assert row['rival'] == 'b' and row['rival_off_in'] == pytest.approx(6+beyond_in, abs=.2) and row['margin_in'] == pytest.approx(2)


@pytest.mark.parametrize('beyond_in, refused', [(1.6, True), (2.4, False)])
def test_the_same_margin_holds_for_a_second_drone_stroke(beyond_in, refused):
    other = 40-.5-beyond_in/12
    strokes = {'d': ('stall_line', [[20, 40.5], [60, 40.5]]), 'e': ('divider', [[20, other], [60, other]])}
    new, log = run([[[20, 40.5], [60, 40.5]]], {'a': ('stall_line', [[20, 40], [60, 40]])}, strokes)
    assert ('drone stroke matches' in verdicts(log)[0], 'a' in new) == (refused, not refused)


@pytest.mark.parametrize('beside, refused', [(24, True), (16, False)])
def test_a_rival_must_run_beside_half_the_stretch(beside, refused):
    lines = {'a': ('stall_line', [[20, 40], [60, 40]]), 'b': ('stall_line', [[20, 40.9], [20+beside, 40.9]])}
    new, _ = run([[[20, 40.5], [60, 40.5]]], lines, {'d': ('stall_line', [[20, 40.5], [60, 40.5]])}, {'a': .5, 'b': .99})
    assert ('a' in new) == (not refused)


def test_two_drone_strokes_as_close_as_each_other_are_refused():
    strokes = {'d': ('stall_line', [[20, 40.4], [60, 40.4]]), 'e': ('divider', [[20, 39.6], [60, 39.6]])}
    new, log = run([[[20, 40.4], [60, 40.4]], [[20, 39.6], [60, 39.6]]], {'a': ('stall_line', [[20, 40], [60, 40]])}, strokes)
    assert new == {} and 'drone stroke matches' in verdicts(log)[0]


def test_a_stroke_under_a_car_is_refused_and_a_wire_across_it_is_not():
    photo = photo_of([DIP])
    car = np.zeros(photo.im.shape[:2], np.uint8)
    car[:, 380:680] = 1
    assert 'under a car, pole or wire' in verdicts(run(None, LONG, {'d': ('stall_line', STROKE)}, covers=car, photo=photo)[1])[0]
    wire = np.zeros_like(car)
    wire[:, 525:530] = 1
    assert verdicts(run(None, LONG, {'d': ('stall_line', STROKE)}, covers=wire, photo=photo)[1]) == ['moved']


def test_no_paint_at_the_stroke_is_refused():
    assert 'no readable paint' in verdicts(run([[[10, 40], [110, 40]]], LONG, {'d': ('stall_line', STROKE)})[1])[0]


def test_a_far_line_is_refused():
    photo = photo_of([DIP])
    photo.footprint = lambda q, v: np.full(len(q), .4)
    new, log = run(None, LONG, {'d': ('stall_line', [[35, 40.5], [70, 40.5]])}, photo=photo)
    assert new == {} and 'too far' in verdicts(log)[0]


def test_a_shared_corner_moves_together():
    lines = {'a': ('stall_line', [[20, 40], [50, 40]]), 'b': ('divider', [[20, 40], [20, 60]])}
    new, log = run([[[20, 40.4], [50, 40.4]], [[20, 40.4], [20, 60]]], lines, {'d': ('stall_line', [[20, 40.4], [50, 40.4]])}, {'a': .5})
    assert np.allclose(new['a'][0], [20, 40.4], atol=.05) and np.allclose(new['b'], [[20, 40.4], [20, 60]], atol=.05)
    assert log['ends_followed'] == ['b'] and log['lines_moved'] == ['a']


def test_half_a_line_is_not_moved_away_from_the_other_half():
    lines = {'a': ('stall_line', [[20, 40], [50, 40]]), 'b': ('stall_line', [[50, 40], [80, 40]])}
    new, log = run([[[20, 40.4], [50, 40.4]]], lines, {'d': ('stall_line', [[20, 40.4], [50, 40.4]])}, {'a': .5})
    assert new == {} and 'step' in verdicts(log)[0]


def test_an_even_hatch_stays_even():
    lines = {f's{i}': ('stripe', [[20, 20+3*i], [40, 20+3*i]]) for i in range(5)}
    paint = [[[20, 20+3*i+.4*(i == 2)], [40, 20+3*i+.4*(i == 2)]] for i in range(5)]
    new, log = run(paint, lines, {'d': ('stripe', paint[2])}, {'s2': .5})
    assert new == {} and 'uneven' in verdicts(log)[0]


def test_an_old_copy_cannot_come_back():
    old, new = [np.array([[20., 40], [60, 40]])], [np.array([[20., 40.6], [60, 40.6]])]
    copy = dict(id='t', kind='stall_line', tag='both', ground_ft=[[20, 39.7], [70, 39.7]])
    kept, gone = without_returns([copy], old, new)
    assert [length(m['ground_ft']) for m in kept] == pytest.approx([10], abs=.7) and gone[0]['id'] == 't'       # only the part past its end
    assert without_returns([dict(copy, ground_ft=[[20, 50], [60, 50]])], old, new)[1] == []
    back = dict(copy, kept='photo-supported uncovered portion', ground_ft=[[25, 39.7], [55, 39.7]], sources=[dict(id='x')])
    assert [d['id'] for d in doubles([back, dict(back, id='own', sources=[dict(id='a')])], old, {'a'})] == ['t']


def test_an_older_trace_is_read_without_moving_anything():
    old = dict(marks=[dict(id='s1', type='stall_line', kind='line', row='R1', color='white', ground_ft=[[1.1, 2.2], [3.3, 20.4]]),
                      dict(id='s2', type='stripe', zone='Z', color='unknown', aerial_visibility='inferred', ground_ft=[[5., 5.], [9., 5.]])])
    doc, note = one_to_one(old)
    marks = read_trace(doc)
    assert [m['marking'] for m in marks] == ['R1', 'Z'] and [m['aerial'] for m in marks] == [True, False] and marks[1]['color'] is None
    assert all(np.array_equal(m['pts'], r['ground_ft']) for m, r in zip(marks, old['marks'])) and note['positions'] == 'unchanged'
    again, note = one_to_one(doc)
    assert again is doc and note is None
    grid = dict(lines=[dict(id='l', kind='line', color='yellow', points=[[0, 0], [0, 18]], visibility='clear')], zones=[], grids=[])
    assert read_trace(one_to_one(grid)[0])[0]['kind'] == 'stall_line'
    words = dict(marks=[dict(m, visibility=v) for m, v in zip(doc['marks'], ('faint', 'inferred'))])
    assert [m['aerial'] for m in read_trace(one_to_one(words)[0])] == [True, False]       # complete marks, an older trace's words
    with pytest.raises(ValueError, match='neither'):
        one_to_one(dict(units='feet'))


def test_the_limits_are_the_ones_asked_for():
    s = Settings()
    assert (s.least_ft*12, s.most_ft*12, s.score, s.pixel_ft*12) == (2, 9, .95, 4)


# --- cases a blind code review found (RE-118) ---

H = lambda y, a=20, b=60: [[a, y], [b, y]]


def test_a_second_stroke_of_the_same_kind_is_a_rival_too():
    strokes = {'d': ('stall_line', H(40.6, 18, 62)), 'e': ('stall_line', H(39.75))}
    new, log = run([H(40.6), H(39.75)], {'a': ('stall_line', H(40))}, strokes)
    assert new == {} and 'drone stroke matches' in verdicts(log)[0]


def test_a_line_of_a_refused_group_is_a_rival_but_never_moves():
    photo = photo_of([H(40.5)])
    marks = [dict(id=i, kind='stall_line', marking=i, color='yellow', pts=np.array(H(y), float)) for i, y in (('a', 40), ('b', 40.6))]
    final = {m['id']: dict(pts=m['pts'], share=.5) for m in marks}
    drone = read_lines(dict(marks=[dict(id='d', type='stall_line', ground_ft=H(40.5))]), 'drone')
    new, log = follow(marks, final, {'a'}, drone, photo, np.zeros(photo.im.shape[:2], np.uint8))
    assert new == {} and log['stretches'][0]['rival'] == 'b' and log['lines_judged'] == 1


def test_a_rival_on_the_far_side_of_the_stroke_counts():
    lines = {'a': ('stall_line', H(40)), 'b': ('stall_line', H(40.7+7.5/12))}
    assert 'another parallel line' in verdicts(run([H(40.7)], lines, {'d': ('stall_line', H(40.7))}, {'a': .5})[1])[0]


def moved_by(p, x):
    return float(np.interp(x, p[:, 0], p[:, 1])-40)


@pytest.mark.parametrize('least', [40, 65])
def test_far_ground_stays_put_when_the_near_part_moves(least):
    photo = photo_of([H(40.6, 10, 80)])
    real = photo.footprint
    photo.footprint = lambda q, v: np.where(np.asarray(q)[:, 0] > least, .4, real(q, v))
    new, log = run(None, {'a': ('stall_line', H(40, 10, 80))}, {'d': ('stall_line', H(40.6, 10, 80))}, photo=photo)
    assert any('too far' in v for v in verdicts(log)) and all(abs(moved_by(p, x)) <= .4 for p in new.values() for x in np.arange(least+.6, 80, .5))


def test_a_refused_stretch_of_the_same_line_stays_put():
    paint, strokes = [H(40.55, 10, 40)], {'d': ('stall_line', H(40.55, 10, 40)), 'e': ('stall_line', H(40.55, 42, 80))}
    new, log = run(paint, {'a': ('stall_line', H(40, 10, 80))}, strokes)
    assert any('no readable paint' in v for v in verdicts(log)) and all(abs(moved_by(p, x)) < 1/6+.01 for p in new.values() for x in np.arange(42, 80, .5))


def test_where_the_stroke_comes_back_to_the_line_so_does_the_line():
    path = [[10, 40.6], [50, 40.6], [55, 40], [90, 40]]
    new, _ = run([path], {'a': ('stall_line', H(40, 10, 90))}, {'d': ('stall_line', path)})
    assert abs(moved_by(new['a'], 30)-.6) < .05 and max(abs(moved_by(new['a'], x)) for x in np.arange(57, 90, .5)) < 1/6


def test_each_leg_of_a_cornered_stroke_moves_on_its_own():
    edge = [[20, 40], [50, 40], [50, 60]]
    new, log = run([[[20, 40.5], [50, 40.5]], [[50, 40.5], [50, 60]]], {'a': ('zone_edge', edge)},
                   {'d': ('zone_edge', [[20, 40.5], [50, 40.5]]), 'e': ('zone_edge', [[50, 40.5], [50, 60]])})
    p = new['a']
    assert log['lines_moved'] == ['a'] and np.abs(p-[50, 40.5]).max(1).min() < .05 and np.allclose(p[[0, -1]], [[20, 40.5], [50, 60]], atol=.05)
    assert np.abs(p[p[:, 1] > 41][:, 0]-50).max() < .03                         # the upright leg did not budge


HATCH = {f's{i}': ('stripe', H(20+3*i, 20, 40)) for i in range(5)}


def test_an_even_hatch_is_checked_again_after_a_stripe_is_dropped():
    lines = {**HATCH, 'z': ('stripe', H(26, 40, 60))}                           # carries on from s2, so s2 may not move
    paint = [H(20.5+3*i, 20, 40) for i in range(5)]
    marks_group = run(paint, lines, {f'd{i}': ('stripe', p) for i, p in enumerate(paint)}, {f's{i}': .5 for i in range(5)})
    assert marks_group[0] == {} and any('uneven' in v for v in verdicts(marks_group[1]))


def test_a_whole_even_hatch_may_move_together():
    paint = [H(20.5+3*i, 20, 40) for i in range(5)]
    assert len(run(paint, HATCH, {f'd{i}': ('stripe', p) for i, p in enumerate(paint)}, .5)[0]) == 5


def test_each_direction_of_a_hatch_is_checked_by_itself():
    c = np.sqrt(.5)
    arm = lambda sx: [np.array([[60+sx*(4+4*i), 30], [60+sx*(4+4*i)+sx*14*c, 30+14*c]]) for i in range(4)]
    lines = {f'{n}{i}': ('stripe', p.tolist()) for n, sx in (('r', 1), ('l', -1)) for i, p in enumerate(arm(sx))}
    there = (arm(1)[2]+.5*np.array([c, -c])).tolist()
    new, log = run([there], lines, {'d': ('stripe', there)}, {'r2': .5})
    assert new == {} and any('uneven' in v for v in verdicts(log))


def test_three_lines_at_one_corner_stay_together_or_stay_put():
    lines = {'a': ('stall_line', H(40, 20, 50)), 'b': ('divider', [[20, 40], [20, 60]]), 'c': ('divider', [[20, 40], [34, 54]])}
    new, _ = run([H(40.5, 20, 50)], lines, {'d': ('stall_line', H(40.5, 20, 50))}, {'a': .5})
    at = [np.array(new.get(i, lines[i][1]))[0] for i in 'abc']
    assert max(np.linalg.norm(x-y) for x in at for y in at) < .1 or new == {}


def test_an_end_that_slides_back_past_a_point_does_not_fold():
    lines = {'a': ('divider', [[40.3, 20], [40.3, 60]]), 'b': ('stall_line', [[20, 40], [30, 40], [40, 40], [40.3, 40]])}
    new, _ = run([[[39.7, 20], [39.7, 60]]], lines, {'d': ('divider', [[39.7, 20], [39.7, 60]])}, {'a': .5})
    assert np.all(np.diff(new['b'][:, 0]) > 0) and new['b'][-1, 0] == pytest.approx(39.7, abs=.05)


@pytest.mark.parametrize('rival', [[[60, 30], [20, 30], [20, 39.75], [60, 39.75], [60, 30]], [[20, 39.75], [60, 39.75], [60, 30], [20, 30]]])
def test_the_near_side_of_an_outline_is_a_rival_however_it_is_drawn(rival):
    strokes = {'d': ('stall_line', H(40.6)), 'e': ('zone_edge', rival)}
    new, log = run([H(40.6), H(39.75)], {'a': ('stall_line', H(40))}, strokes)
    assert new == {} and 'drone stroke matches' in verdicts(log)[0]


def test_pieces_of_one_line_are_one_rival():
    lines = {'a': ('stall_line', H(40)), **{f'b{i}': ('stall_line', H(40.9, 20+14*i, 32+14*i)) for i in range(3)}}
    new, log = run([H(40.5)], lines, {'d': ('stall_line', H(40.5))}, {'a': .5})
    assert new == {} and 'another parallel line' in next(r['verdict'] for r in log['stretches'] if r['id'] == 'a')


def test_an_even_hatch_drawn_in_pieces_is_still_even():
    lines = {f's{i}{h}': ('stripe', H(20+3*i, a, a+14)) for i in range(5) for h, a in (('L', 20), ('R', 37))}
    there = {f'd{h}': ('stripe', H(26.5, a, a+14)) for h, a in (('L', 20), ('R', 37))}
    new, log = run([p for _, p in there.values()], lines, there, {'s2L': .5, 's2R': .5})
    assert new == {} and any('uneven' in v for v in verdicts(log))


def test_a_bump_anywhere_along_a_long_stripe_counts():
    lines = {f's{i}': ('stripe', H(20+3*i, 20, 70)) for i in range(5)}
    new, log = run([H(26.35, 30.5, 36.5)], lines, {'d': ('stripe', H(26.35, 30.5, 36.5))}, {'s2': .5})
    assert new == {} and any('uneven' in v for v in verdicts(log))


def test_a_cornered_drone_stroke_moves_both_legs():
    there = [[20, 40.5], [49.5, 40.5], [49.5, 70]]
    new, _ = run([there], {'a': ('zone_edge', [[20, 40], [50, 40], [50, 70]])}, {'d': ('zone_edge', there)})
    assert np.abs(new['a']-[49.5, 40.5]).max(1).min() < .06 and np.allclose(new['a'][[0, -1]], [[20, 40.5], [49.5, 70]], atol=.06)
