"""Synthetic checks for the finish chain (no client pixels)."""
import copy
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from pipeline.v3.lines.loop import rules
from pipeline.v3.lines.finish import fixes, marks as mk, paint, review, visibility, zones
from pipeline.v3.lines.finish.evidence import Evidence, measure
from pipeline.v3.lines.finish.scene import Scene


def pavement(h=420, w=640, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 96, np.float32) + rng.normal(0, 3., (h, w, 1))
    return np.clip(img, 0, 255).astype(np.uint8)


def test_self_crossing_ring_gives_two_pieces_and_both_are_striped():
    ring = np.array([[0, 0], [20, 12], [20, 0], [0, 12.]])          # a bow tie: the two halves meet in the middle
    parts = rules.pieces(ring, 1.)
    assert len(parts) == 2 and abs(parts[0].area - parts[1].area) < 1e-6
    z = dict(ring=ring, stripes=True, spacing=2., dir=np.array([0., 1.]), phase=1.)
    rules.LARGEST_PIECE_ONLY = False
    both = rules.stripes(z)
    xs = np.array([np.asarray(s)[:, 0].mean() for s in both])
    assert (xs < 10).sum() >= 2 and (xs > 10).sum() >= 2, 'both halves carry stripes'
    rules.LARGEST_PIECE_ONLY = True
    try: assert len(rules.stripes(z)) < len(both)                    # the old rule striped one half only
    finally: rules.LARGEST_PIECE_ONLY = False


def test_thin_kept_things_do_not_block_the_view():
    img = pavement(); lot = np.ones(img.shape[:2], bool); cars = np.zeros_like(lot); keep = np.zeros_like(lot)
    cars[150:230, 100:220] = True
    cv.line(keep.view(np.uint8), (0, 40), (639, 300), 1, 2)          # a wire
    keep[300:380, 500:560] = True                                    # a sign base
    vis, rep = visibility.build(img, lot, cars, keep)
    assert vis[190, 160] == visibility.BLOCKED and vis[340, 530] == visibility.BLOCKED
    assert vis[170, 320] != visibility.BLOCKED, 'under the wire the ground still counts as seen'
    assert vis[60, 500] == visibility.CLEAR and abs(rep['clear'] + rep['partly'] + rep['blocked'] - 1) < 1e-3


def test_measure_reads_each_line_at_its_own_length_and_flags_a_hidden_end():
    img = pavement(); lot = np.ones(img.shape[:2], bool); cars = np.zeros_like(lot); keep = np.zeros_like(lot)
    cv.line(img, (100, 60), (100, 180), (215, 215, 215), 3, cv.LINE_AA)       # short line
    cv.line(img, (220, 60), (220, 300), (215, 215, 215), 3, cv.LINE_AA)       # long line
    cv.line(img, (340, 60), (340, 300), (215, 215, 215), 3, cv.LINE_AA)       # long line, far end under a car
    cars[220:330, 300:380] = True; img[220:330, 300:380] = (40, 40, 60)
    vis, _ = visibility.build(img, lot, cars, keep); ev = Evidence(img, vis)
    kw = dict(along=8., across=8., reach_ft=3., ext_ft=(3., 10.))
    short = measure(ev, (104, 60), (104, 240), **kw); full = measure(ev, (224, 70), (224, 240), **kw); hid = measure(ev, (343, 60), (343, 300), **kw)
    assert short['status'] == 'found' and abs(short['ends'][1][1] - 180) < 8 and abs(short['ends'][0][0] - 100) < 2.5
    assert full['status'] == 'found' and abs(full['ends'][1][1] - 300) < 8 and abs(full['ends'][0][1] - 60) < 8
    cut = measure(ev, (224, 70), (224, 240), **dict(kw, ext_ft=(3., 4.)))
    assert cut['at_limit_end'] and not cut['at_limit_start'], 'paint still running at the edge of the search is reported'
    assert hid['status'] == 'found' and hid['hidden_end'] and not hid['hidden_start']
    none = measure(ev, (480, 60), (480, 240), **kw)
    assert none['status'] == 'none' and none['clear'] > .9


def fake_scene(img, lot, keep, cars=None):
    state = SimpleNamespace(hg=np.diag([8., 8., 1.]), model=dict(rows={}, zones={}), delta={})
    site = SimpleNamespace(base=img, lot=lot, cars=np.zeros_like(lot) if cars is None else cars)
    sc = Scene(site, img.copy(), keep, state, log=lambda *_: None); sc.see()
    return sc


def line(i, a, b, **kw):
    return dict(dict(id=f'L{i}', kind='line', type='stall', color='white', ends=np.array([a, b], float), row=None, index=i, side='a',
                     evidence='photo', visible=True, end_evidence=['photo', 'photo'], length_ft=np.linalg.norm(np.subtract(b, a)) / 8.), **kw)


def test_paint_never_leaves_the_lot_or_covers_a_kept_object():
    img = pavement(); lot = np.zeros(img.shape[:2], bool); lot[40:400, 40:600] = True; keep = np.zeros_like(lot); keep[150:200, 280:360] = True
    sc = fake_scene(img, lot, keep)
    sc.marks = [line(1, (10, 100), (630, 100)), line(2, (300, 20), (300, 415)), line(3, (320, 120), (320, 330))]; sc.index(); sc.clip()
    fresh, worn, info = paint.render(sc, sc.live())
    changed = (cv.absdiff(fresh[0], sc.slab).max(axis=2) > 0) | (cv.absdiff(worn[0], sc.slab).max(axis=2) > 0)
    assert changed.any() and not changed[~lot].any() and not changed[keep].any()
    assert (fresh[1][..., 3] > 0).sum() >= (worn[1][..., 3] > 200).sum()
    lay = mk.layer(sc.live(), img.shape, sc.allowed)
    assert not (lay[..., 3] > 0)[~sc.allowed].any()


def test_numeric_checks_catch_a_long_line_and_a_line_through_a_zone_and_fix_them():
    img = pavement(); lot = np.ones(img.shape[:2], bool); keep = np.zeros_like(lot)
    for x in (100, 180, 260, 340): cv.line(img, (x, 80), (x, 240), (215, 215, 215), 3, cv.LINE_AA)
    sc = fake_scene(img, lot, keep)
    good = [line(i, (x, 80), (x, 240)) for i, x in enumerate((100, 180, 260))]
    long_ = line(9, (340, 80), (340, 330))                                      # drawn 90 px past its paint
    wedge = dict(id='Z1', kind='wedge', type='end_triangle', color='yellow', outline=np.array([[60, 200], [140, 200], [140, 300], [60, 300.]]), row=None,
                 pieces=[dict(outline=np.array([[60, 200], [140, 200], [140, 300], [60, 300.]]), stripes=[])], evidence='aerial', visible=True, group=None)
    through = line(8, (100, 80), (100, 290), evidence='neighbours', visible=False)   # an inferred line that runs on through the zone
    sc.marks = good[1:] + [long_, wedge, through]; sc.index()
    for m in sc.marks: m['sector'] = 'A1'
    rep = review.numeric(sc, dict(id='A1'), sc.marks)
    assert [b[0] for b in rep['ends']['bad']] == ['L9'] and [b[0] for b in rep['lines_in_zones']['bad']] == ['L8'] and not rep['ok']
    done = review.auto_fix(sc, sc.marks, rep)
    assert {d['fix'] for d in done} >= {'extend_to_paint', 'trim_at_wedge'}
    assert abs(long_['ends'][1][1] - 240) < 8 and through['ends'][1][1] <= 203
    assert review.numeric(sc, dict(id='A1'), sc.marks)['ok']


def test_fixer_moves_one_end_only_and_refuses_what_the_photo_contradicts():
    img = pavement(); lot = np.ones(img.shape[:2], bool); keep = np.zeros_like(lot)
    cv.line(img, (200, 80), (200, 240), (215, 215, 215), 3, cv.LINE_AA)
    sc = fake_scene(img, lot, keep)
    m = line(1, (200, 80), (200, 240)); other = line(2, (280, 80), (280, 240), evidence='neighbours', visible=False)
    sc.marks = [m, other]; sc.index()
    r = fixes.apply(sc, dict(problem='too_short'), m, np.array([200., 300.]), sc.marks)
    assert 'skipped' in r and np.allclose(m['ends'], [[200, 80], [200, 240]]), 'the paint stops where the line stops: no change'
    r = fixes.apply(sc, dict(problem='extra_line'), m, None, sc.marks)
    assert 'skipped' in r and not m.get('dropped')
    r = fixes.apply(sc, dict(problem='extra_line'), other, None, sc.marks)
    assert r.get('fix') == 'remove' and other.get('dropped'), 'no paint under it in clear view'
    before = copy.deepcopy(m['ends']); r = fixes.move_end(m, 1, (230., 200.))
    assert r and np.allclose(m['ends'][0], before[0]) and np.allclose(m['ends'][1], [200, 200])


def test_planted_mistakes_change_the_copy_not_the_marks():
    rng = np.random.default_rng(0)
    marks = [line(i, (100 + 40 * i, 80), (100 + 40 * i, 240), row='R1') for i in range(5)]
    snap = copy.deepcopy(marks)
    for kind in ('half_stall_shift', 'long_lines'):
        planted, ids = review.plant(marks, kind, rng)
        assert ids and any(not np.allclose(a['ends'], b['ends']) for a, b in zip(planted, marks))
        assert all(np.allclose(a['ends'], b['ends']) for a, b in zip(snap, marks))
    assert review.plant(marks, 'missing_zone_piece', rng) is None
    labels = review.labels_for(marks + [dict(id='D', kind='line', type='divider', ends=np.zeros((2, 2)))])
    assert set(labels) == {'L1', 'L2', 'L3', 'L4', 'L5', 'D1'}


def test_a_zone_is_cut_at_a_building_inside_the_lot_and_dropped_when_it_lies_on_it():
    img = pavement(); lot = np.ones(img.shape[:2], bool); lot[150:330, 250:450] = False; keep = np.zeros_like(lot)      # a building stands inside the lot
    sc = fake_scene(img, lot, keep)
    def zone(i, ring):
        ring = np.array(ring, float); return dict(id=f'Z{i}', kind='wedge', type='access_aisle', color='yellow', outline=ring, row=None, group=None,
                                                  pieces=[dict(outline=ring.copy(), stripes=[])], evidence='aerial', visible=False)
    on_it = zone(1, [[280, 180], [400, 180], [400, 300], [280, 300]]); partly = zone(2, [[180, 200], [300, 200], [300, 280], [180, 280]]); free = zone(3, [[40, 40], [120, 40], [120, 100], [40, 100]])
    sc.marks = [on_it, partly, free]; sc.index(); sc.clip()
    assert on_it.get('dropped') == 'outside the lot' and not partly.get('dropped') and not free.get('dropped')
    assert np.asarray(partly['outline'])[:, 0].max() <= 251 and np.asarray(partly['pieces'][0]['outline'])[:, 0].max() <= 251
    for m in sc.marks: m['sector'] = 'A1'
    assert review.numeric(sc, dict(id='A1'), sc.marks)['inside_lot']['ok'], 'a zone cut at the lot edge counts as inside'


def test_an_added_line_that_repeats_a_line_is_found_and_removed():
    img = pavement(); lot = np.ones(img.shape[:2], bool); keep = np.zeros_like(lot)
    cv.line(img, (100, 60), (100, 300), (215, 215, 215), 3, cv.LINE_AA); cv.line(img, (200, 60), (200, 300), (215, 215, 215), 3, cv.LINE_AA)
    sc = fake_scene(img, lot, keep)
    a = line(1, (100, 60), (100, 300)); b = line(2, (200, 60), (200, 300)); twin = line(3, (101, 120), (101, 220), added=True); cross = line(4, (60, 150), (140, 150), added=True)
    sc.marks = [a, b, twin, cross]; sc.index()
    for m in sc.marks: m['sector'] = 'A1'
    assert fixes.duplicate_of(sc, twin) is a and fixes.duplicate_of(sc, cross) is None and fixes.duplicate_of(sc, b) is None
    rep = review.numeric(sc, dict(id='A1'), sc.marks)
    assert rep['duplicates']['bad'] == [['L3', 'L1']]
    review.auto_fix(sc, sc.marks, rep)
    assert twin.get('dropped') and not cross.get('dropped') and not a.get('dropped')


def test_a_hidden_line_takes_its_rows_measured_colour_and_blue_stays():
    img = pavement(); lot = np.ones(img.shape[:2], bool); keep = np.zeros_like(lot)
    sc = fake_scene(img, lot, keep)
    seen = [line(i, (80 + 40 * i, 60), (80 + 40 * i, 200), row='R1', color='yellow', color_measured='white') for i in range(4)]
    hidden = line(7, (300, 60), (300, 200), row='R1', color='yellow', evidence='neighbours', visible=False)
    blue = line(8, (340, 60), (340, 200), row='R1', color='blue', evidence='neighbours', visible=False)
    other = line(9, (500, 60), (500, 200), row='R2', color='yellow', evidence='neighbours', visible=False)      # a row with nothing measured keeps its traced colour
    sc.marks = seen + [hidden, blue, other]; sc.index(); rep = sc.colours()
    assert hidden['color_measured'] == 'white' and hidden['color_source'] == 'row' and rep['lines'] == 1
    assert 'color_measured' not in blue and 'color_measured' not in other
    assert sc.colours()['lines'] == 0, 'a second pass changes nothing'


def test_a_pointed_bar_across_a_line_end_is_added_at_its_own_angle_and_length():
    img = pavement(); lot = np.ones(img.shape[:2], bool); keep = np.zeros_like(lot)
    cv.line(img, (200, 60), (200, 240), (215, 215, 215), 3, cv.LINE_AA)       # a stall line
    cv.line(img, (170, 240), (230, 240), (215, 215, 215), 3, cv.LINE_AA)      # the bar across its end (a T)
    sc = fake_scene(img, lot, keep); stall = line(1, (200, 60), (200, 240)); sc.marks = [stall]; sc.index()
    assert fixes.add_line(sc, stall, (215, 240), pointed=True) is None, 'no line parallel to the row there'
    r = fixes.add_free_line(sc, stall, (215, 240)); bar = sc.marks[-1]
    assert r and bar['type'] == 'cap' and abs(bar['ends'][0][1] - 240) < 3 and abs(bar['ends'][1][1] - 240) < 3
    xs = sorted(bar['ends'][:, 0]); assert abs(xs[0] - 170) < 9 and abs(xs[1] - 230) < 9
    assert fixes.add_free_line(sc, stall, (400, 300)) is None, 'bare pavement gets nothing'


def test_line_ends_reach_their_paint_tips_but_never_run_into_another_marks_paint():
    img = pavement(); lot = np.ones(img.shape[:2], bool); keep = np.zeros_like(lot)
    cv.line(img, (200, 60), (200, 240), (215, 215, 215), 3, cv.LINE_AA)       # a stall line that meets a bar at its lower end
    cv.line(img, (140, 242), (260, 242), (215, 215, 215), 3, cv.LINE_AA)
    cv.line(img, (400, 60), (400, 240), (215, 215, 215), 3, cv.LINE_AA)       # a plain stall line
    sc = fake_scene(img, lot, keep)
    a = line(1, (200, 66), (200, 232)); b = line(2, (400, 67), (400, 233)); bar = line(3, (140, 242), (260, 242))    # both stall lines drawn a little short
    sc.marks = [a, b, bar]; sc.index(); rep = sc.refine()
    assert abs(b['ends'][0][1] - 60) <= 2 and abs(b['ends'][1][1] - 240) <= 2 and abs(a['ends'][0][1] - 60) <= 2, 'ends moved out to the paint tips'
    assert a['ends'][1][1] <= 241, "the bar's paint is not the stall line's tip"
    assert rep['tips'] >= 2 and sc.refine()['tips'] == 0, 'a second pass changes nothing'


def test_one_line_reading_blue_in_a_row_of_another_colour_takes_the_rows_colour():
    img = pavement(); lot = np.ones(img.shape[:2], bool); keep = np.zeros_like(lot)
    sc = fake_scene(img, lot, keep)
    row = [line(i, (80 + 40 * i, 60), (80 + 40 * i, 200), row='R1', color='white', color_measured=c) for i, c in enumerate(('white', 'white', 'yellow', 'yellow', 'yellow', 'blue'))]
    pair = [line(10 + i, (80 + 40 * i, 260), (80 + 40 * i, 400), row='R2', color='white', color_measured=c) for i, c in enumerate(('white', 'white', 'white', 'blue', 'blue'))]
    sc.marks = row + pair; sc.index(); sc.colours()
    assert row[5]['color_measured'] == 'yellow' and row[0]['color_measured'] == 'white', 'the lone blue follows the row; a measured white in a mixed row stays'
    assert [m['color_measured'] for m in pair[3:]] == ['blue', 'blue'], 'two blue lines are an accessible stall and stay blue'


def test_unpainted_curb_edges_survive_a_rebuild_with_a_new_start_corner_and_direction():
    # a curb zone: the top edge runs along the curb and is not painted
    ring = np.array([(100., 100.), (300., 100.), (300., 200.), (100., 200.)])
    z = dict(kind='wedge', outline=ring, pieces=[dict(outline=ring, stripes=[], painted=[False, True, True, True])])
    fe = mk.flag_edges(z)
    assert len(fe) == 4 and sum(not f for _, _, f in fe) == 1
    # rebuilt outline: slid 3 px, starts at another corner and turns the other way
    new = np.array([(103., 203.), (303., 203.), (303., 103.), (103., 103.)])
    fl = mk.carry_flags(fe, new)
    k = [i for i in range(4) if not fl[i]]
    assert k == [2], f'only the edge along the curb (303,103)-(103,103) is unpainted, got {fl}'
    runs = rules.painted_runs(new, fl)
    assert all(not (abs(r[:, 1] - 103) < 1).all() for r in runs), 'the curb edge is never drawn'
    z['pieces'] = [dict(outline=new, stripes=[], painted=fl)]
    assert all(c[0] != 'wedge' or c[2] is False for c in mk.segments(z)), 'drawn as open runs, not a closed ring'
    assert mk.carry_flags([], new) is None, 'nothing to carry when every edge is painted'
