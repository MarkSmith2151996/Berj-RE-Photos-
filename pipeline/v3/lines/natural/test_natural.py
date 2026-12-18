"""Unit tests for the general rules of the natural-paint tools (synthetic images, no Fraser data).

Run: PYTHONPATH=. .venv/bin/python -m pytest -q pipeline/v3/lines/natural/test_natural.py
"""
import numpy as np
import cv2 as cv

from pipeline.v3.lines.natural import arrows, lengths, review, slabfix
from pipeline.v3.lines.natural.ground import Frame, Ground
from pipeline.v3.lines.natural.render import paint_pavement
from pipeline.v3.lines.natural.zones import grid_fit


def test_frame_round_trip_and_reflection_free_mapping():
    g = Ground([[8., 1., 100.], [.5, 6., 50.], [0., .001, 1.]])
    f = Frame([0., 0.], .1, (400, 300), rot=[[0., 1.], [-1., 0.]])
    pts = np.array([[3., 4.], [10., 2.5], [7.2, 9.9]])
    assert np.allclose(f.to_ground(f.to_px(pts)), pts, atol=1e-9)
    ph = g.to_photo(pts)
    assert np.allclose(g.to_ground(ph), pts, atol=1e-9)


def test_grid_fit_finds_the_even_spacing_and_ignores_strays():
    offs = [40 + 25 * k for k in range(6)] + [52., 118.]          # 2.5 ft grid (top-down px) plus two strays
    sp, ph = grid_fit(offs)
    assert abs(sp - 25) < .6, sp


def test_grid_fit_never_fits_texture_finer_than_1_8_ft():
    offs = [10 + 12.5 * k for k in range(10)]                       # a 1.25 ft "grid" is texture, not paint
    g = grid_fit(offs)
    assert g is None or g[0] >= 18


def test_arrow_moves_onto_its_own_paint_but_not_onto_a_long_line():
    P = np.zeros((400, 400), np.float32)
    arrow = np.array([[0, 0], [30, 0], [30, -6], [42, 4], [30, 14], [30, 8], [0, 8]], float)
    cv.fillPoly(P, [np.round(arrow + [200 + 12, 200 - 7]).astype(np.int32)], 1.)
    sh, rec = arrows.fit_one(P, arrow + [200, 200], reach=40)
    assert sh is not None and abs(sh[0] - 12) <= 1 and abs(sh[1] + 7) <= 1, rec
    Q = np.zeros_like(P); cv.line(Q, (40, 230), (380, 230), 1., 9)  # only a long stall line nearby
    sh2, rec2 = arrows.fit_one(Q, arrow + [200, 200], reach=40)
    assert sh2 is None, rec2


class _Frame:          # identity top-down frame at 0.1 ft per px
    def to_px(self, g): return np.asarray(g, float) * 10.


def test_walk_finds_the_visible_end_and_calls_the_rest_bare():
    td = np.full((60, 400, 3), 90, np.uint8)
    cv.line(td, (20, 30), (120, 30), (200, 200, 200), 3)            # 10 ft of paint on a 25 ft layout line
    rng = np.random.default_rng(1); td = np.clip(td.astype(int) + rng.integers(-3, 4, td.shape), 0, 255).astype(np.uint8)
    blocked = np.zeros(td.shape[:2], bool); inside = np.ones(td.shape[:2], bool)
    st, vis, L, ev = lengths.walk(td, blocked, inside, _Frame(), [2., 3.], [27., 3.])
    assert st == 'paint' and abs(vis - 10) < .6 and ev['bare'], (st, vis, ev)


def test_walk_does_not_shorten_a_line_whose_rest_is_hidden():
    td = np.full((60, 400, 3), 90, np.uint8); cv.line(td, (20, 30), (120, 30), (200, 200, 200), 3)
    blocked = np.zeros(td.shape[:2], bool); blocked[:, 125:300] = True          # a car over the rest
    st, vis, L, ev = lengths.walk(td, blocked, np.ones(td.shape[:2], bool), _Frame(), [2., 3.], [27., 3.])
    assert st == 'blocked'


def test_retexture_gives_a_smooth_tile_its_grain_back_and_leaves_normal_pavement():
    rng = np.random.default_rng(3)
    img = np.clip(140 + rng.normal(0, 7, (200, 200)), 0, 255).astype(np.uint8)
    img[60:120, 80:150] = 142                                          # a smooth invented tile
    img = cv.merge([img, img, img]); cleared = np.full(img.shape[:2], 255, np.uint8)
    out, n, touched = slabfix.retexture(img, cleared)
    lum = lambda a: a[..., 0].astype(float)
    assert n >= 1 and lum(out)[70:110, 90:140].std() > 4, 'the tile has grain again'
    assert np.abs(lum(out)[10:40, 10:40] - lum(img)[10:40, 10:40]).mean() < .5, 'normal pavement is untouched'
    assert abs(lum(out)[70:110, 90:140].mean() - 142) < 1.5, 'brightness unchanged'


def test_paint_pavement_refuses_paint_on_a_bright_curb_and_keeps_paint_on_asphalt():
    slab = np.full((200, 300, 3), 110, np.uint8); slab[:, 200:] = (225, 225, 225)       # asphalt | concrete curb
    lot = np.zeros((200, 300), np.uint8); lot[:, :150] = 255
    det = np.zeros((200, 300), np.uint8)
    cv.line(det, (140, 100), (175, 100), 255, 2)                     # paint running on past the lot edge (asphalt)
    cv.line(det, (215, 60), (240, 60), 255, 2)                       # a detector hit on the curb
    pp = paint_pavement(det, lot, slab, reach_px=100)
    assert pp[100, 170] > 0 and pp[60, 230] == 0


def test_review_score_needs_a_matching_problem_type_near_the_plant():
    plants = [dict(region='A01', region_label='A14', type='missing', photo_point=[100, 100])]
    near_wrong = {'A14': dict(verdict='problems', problems=[dict(type='colour', point=[105, 100], description='x')])}
    near_right = {'A14': dict(verdict='problems', problems=[dict(type='missing', point=[150, 120], description='x')])}
    assert not review.score(plants, near_wrong)[0]['caught']
    assert review.score(plants, near_right)[0]['caught']


def test_review_score_counts_a_finding_anywhere_along_the_planted_line():
    plants = [dict(region='A01', region_label='A14', type='missing', photo_point=[200, 100], photo_seg=[[50, 100], [350, 100]])]
    at_end = {'A14': dict(verdict='problems', problems=[dict(type='missing', point=[330, 110], description='x')])}
    r = review.score(plants, at_end)[0]
    assert r['caught'] and not r['caught_midpoint']
    off_line = {'A14': dict(verdict='problems', problems=[dict(type='missing', point=[330, 230], description='x')])}
    assert not review.score(plants, off_line)[0]['caught']


def test_an_edge_inside_a_hatch_is_not_turned_onto_the_stripes():
    from pipeline.v3.lines.natural.zones import Snapper
    det = np.zeros((200, 300), np.uint8)
    cv.line(det, (120, 40), (150, 160), 255, 3)                      # one steep stripe crosses a short unpainted edge
    a, b, sup = Snapper(det).line([110, 100], [160, 100], tol=8.)
    assert np.allclose(a, [110, 100]) and np.allclose(b, [160, 100]) and sup == 0.


def test_a_part_keeps_its_picked_outline_when_snapping_would_fold_it():
    from pipeline.v3.lines.natural.zones import Snapper, fit_part
    det = np.zeros((200, 300), np.uint8); cv.line(det, (50, 60), (250, 60), 255, 3)   # only the top edge is painted
    sq = [[50, 60], [250, 60], [250, 140], [50, 140]]
    part = dict(edges=[dict(points=[sq[i], sq[(i + 1) % 4]], shape='line', painted=True, seen=True) for i in range(4)])
    f = fit_part(part, Snapper(det))
    assert f is not None and abs(f['poly'].area - 200 * 80) < 0.1 * 200 * 80


def test_an_unmeasured_aisle_takes_the_hatch_of_the_measured_aisles():
    from shapely.geometry import Polygon
    from pipeline.v3.lines.natural.zones import neighbour_hatch
    d = np.array([np.cos(np.radians(45)), np.sin(np.radians(45))])
    seen = dict(poly=Polygon([(0, 0), (180, 0), (180, 60), (0, 60)]), aisle=True, stripes=[[0]],
                measure=dict(dir=d, spacing=25., phase=0., n_picked=4))
    faded = dict(poly=Polygon([(300, 0), (480, 0), (480, 60), (300, 60)]), aisle=True, stripes=[], measure=None)
    out = neighbour_hatch([dict(id='A', parts=[seen]), dict(id='B', parts=[faded])])
    assert out == ['B'] and faded['measure']['neighbour'] and abs(faded['measure']['spacing'] - 25) < 1e-6
    assert 5 <= len(faded['stripes']) <= 12


def test_arrow_takes_its_own_paint_close_by_over_a_brighter_arrow_further_away():
    P = np.zeros((400, 400), np.float32)
    arrow = np.array([[0, 0], [30, 0], [30, -6], [42, 4], [30, 14], [30, 8], [0, 8]], float)
    cv.fillPoly(P, [np.round(arrow + [200 + 6, 200 - 10]).astype(np.int32)], .8)       # its own faded paint, 12 px off
    cv.fillPoly(P, [np.round(arrow + [200 + 52, 200 + 3]).astype(np.int32)], .9)       # the next arrow, brighter
    sh, rec = arrows.fit_one(P, arrow + [200, 200], reach=60)
    assert sh is not None and abs(sh[0] - 6) <= 1 and abs(sh[1] + 10) <= 1, rec


def test_three_picked_stripes_set_the_spacing_even_with_dense_texture_inside():
    from shapely.geometry import Polygon
    from pipeline.v3.lines.natural.zones import Snapper, measure_stripes
    det = np.zeros((200, 300), np.uint8)
    for x in (60, 120, 180, 240): cv.line(det, (x, 40), (x, 160), 255, 3)             # real stripes every 60 px
    for x in range(70, 240, 15): cv.line(det, (x, 60), (x, 140), 255, 1)              # texture between them
    picks = [[[60, 50], [60, 150]], [[120, 50], [120, 150]], [[180, 50], [180, 150]]]
    m = measure_stripes(picks, Polygon([(40, 30), (260, 30), (260, 170), (40, 170)]), Snapper(det))
    assert m is not None and abs(m['spacing'] - 60) < 2, m


def test_a_faded_tip_past_the_overlay_end_extends_the_line_and_a_crossing_line_does_not():
    td = np.full((80, 400, 3), 90, np.uint8)
    cv.line(td, (20, 30), (180, 30), (200, 200, 200), 3)             # bright paint to 18 ft
    cv.line(td, (180, 30), (200, 30), (130, 130, 130), 3)            # faded tip to 20 ft
    blocked = np.zeros(td.shape[:2], bool); inside = np.ones(td.shape[:2], bool)
    ext = lengths.probe_end(td, blocked, inside, _Frame(), [2., 3.], [18., 3.])
    assert 1.6 <= ext <= 2.6, ext
    assert lengths.probe_end(td, blocked, inside, _Frame(), [2., 3.], [22.5, 3.]) == 0.      # no paint at the end itself
    td2 = np.full((80, 400, 3), 90, np.uint8); cv.line(td2, (20, 30), (390, 30), (200, 200, 200), 3)
    assert lengths.probe_end(td2, blocked, inside, _Frame(), [2., 3.], [18., 3.]) == 0.      # paint runs on: not its tip


# RE-087: magnet result.json -> renderer marks (natural/magnet.py). Synthetic results only.

def _magnet_mark(i, kind, pts, tag='both', sources=(), group='R'):
    pts = np.asarray(pts, float)
    return dict(id=f'line-{i:04d}', kind=kind, group=group, tag=tag, sources=[dict(id=s, layer=l, source=l) for l, s in sources],
                ground_ft=pts.tolist(), photo_px=(pts*10).tolist())


def test_magnet_marks_keep_the_overlay_geometry_and_draw_every_kind():
    from pipeline.v3.lines.natural import magnet
    arrow = [(0, 0), (2, 0), (2, 1), (3, 1), (1, 3), (-1, 1), (0, 1), (0, 0)]
    result = dict(marks=[
        _magnet_mark(1, 'stall_line', [(0, 0), (0, 18)], sources=[('aerial', 'a1'), ('drone', 'd1')]),
        _magnet_mark(2, 'divider', [(0, 0), (40, 0.5)], tag='aerial-only', sources=[('aerial', 'a2')]),
        _magnet_mark(3, 'zone_edge', [(0, 0), (5, 0), (5, 5)], sources=[('aerial', 'a3')], group='Z'),
        _magnet_mark(4, 'stripe', [(1, 1), (4, 4)], tag='drone-only', sources=[('drone', 'g/stroke-1')], group='Z'),
        _magnet_mark(5, 'arrow', arrow, tag='drone-only', sources=[('drone', 'arr')], group='arr'),
        _magnet_mark(6, 'arrow', [(0, 0), (3, 0), (2.5, .5)], tag='drone-only', sources=[('drone', 'arr2')], group='arr2'),
        _magnet_mark(7, 'symbol', [(0, 0), (1, 1), (2, 0), (1, -1)], tag='drone-only', sources=[('drone', 'sym')], group='sym'),
        _magnet_mark(8, 'other', [(0, 0), (6, 0)], tag='drone-only', sources=[('drone', 'retrace/strip/x')], group='strip/x')])
    colours = {m['id']: ('blue' if m['group'] == 'Z' else 'yellow') for m in result['marks']}
    out = magnet.from_magnet(result, colours)
    assert [m['kind'] for m in out] == ['line', 'line', 'line', 'stripe', 'fill', 'line', 'line', 'line']
    assert [m['type'] for m in out[:4]] == ['stall', 'divider', 'zone_edge', 'stripe']
    for m, src in zip(out, result['marks']):
        assert m['pts'] == src['ground_ft']                                  # the overlay's own points: no length change
        assert magnet.length_ft(m['pts']) == magnet.length_ft(src['ground_ft'])
        assert m['color'] == colours[src['id']] and m['width_in'] == 4.
    assert [m['source'] for m in out[:4]] == ['paint', 'aerial', 'paint', 'paint']


def test_magnet_marks_refuse_a_colour_the_renderer_cannot_draw():
    from pipeline.v3.lines.natural import magnet
    result = dict(marks=[_magnet_mark(1, 'stall_line', [(0, 0), (0, 18)], sources=[('aerial', 'a1')])])
    try:
        magnet.from_magnet(result, {'line-0001': 'white'})
    except ValueError as err:
        assert 'white' in str(err)
    else:
        raise AssertionError('white was accepted')


def test_magnet_sources_inherit_colour_row_and_zone_aerial_first():
    from pipeline.v3.lines.natural import magnet
    index = magnet.source_index(
        drone=dict(marks=[dict(id='d1', color='yellow', row='3/east'), dict(id='d2', color='blue', zone='3/z')]),
        aerial=dict(marks=[dict(id='a1', color='white', row='R')]),
        coarse=dict(marks=[dict(id='c1', color='yellow', row='C')]),
        retraces=dict(marks=[dict(id='strip/x', color=None)]))
    both = _magnet_mark(1, 'stall_line', [(0, 0), (0, 18)], sources=[('drone', 'd1'), ('aerial', 'a1')])
    drone = _magnet_mark(2, 'zone_edge', [(0, 0), (5, 0)], tag='drone-only', sources=[('drone', 'd2')])
    coarse = _magnet_mark(3, 'stall_line', [(0, 0), (0, 18)], tag='aerial-only', sources=[('aerial', 'coarse/c1')])
    strip = _magnet_mark(4, 'other', [(0, 0), (6, 0)], tag='drone-only', sources=[('drone', 'retrace/strip/x')])
    assert magnet.inherited(both, index)['color'] == 'white' and magnet.inherited(both, index)['row'] == 'R'
    assert magnet.inherited(drone, index)['zone'] == '3/z'
    assert magnet.inherited(coarse, index)['row'] == 'C'
    assert magnet.inherited(strip, index)['source'] == 'drone:retrace/strip/x'
    doc = magnet.colour_doc(dict(marks=[both, drone, coarse, strip]), index)
    assert [l['points'] for l in doc['lines']][0] == both['photo_px']
    assert doc['lines'][0]['row'] == 'R' and 'row' not in doc['lines'][1] and doc['zones'] == [dict(id='3/z', color='blue')]


def test_measured_palette_takes_the_photo_s_poles_and_white_only_without_one():
    from pipeline.v3.lines.natural import magnet
    meas = lambda clusters, lines: dict(clusters_delta_ab=clusters, lines={i: dict(measured_color=c) for i, c in enumerate(lines)}, zones={})
    both = meas({'white': [0, 0], 'yellow': [0, 6], 'blue': [0, -7]}, ['white', 'yellow', 'blue'])
    assert magnet.measured_palette(both, {}) == ['yellow', 'blue']
    unmeasured_blue = meas({'white': [0, 0], 'yellow': [0, 6], 'blue': [0, -7]}, ['white', 'yellow', 'unclear'])
    assert magnet.measured_palette(unmeasured_blue, {}) == ['yellow']
    assert magnet.measured_palette(meas({'white': [0, 0]}, ['white', 'white']), {}) == ['white']


def test_magnet_colour_gives_one_colour_per_row_from_the_photo():
    """A row of four stall lines painted yellow (inherited white) and a blue zone of two edges on grey pavement: the
    palette is measured (yellow, blue), the row is one colour, and the zone edges keep their measured blue."""
    from pipeline.v3.lines.natural import magnet
    img = np.full((400, 700, 3), 90, np.uint8)
    marks, index = [], {}
    for i, x in enumerate((60, 140, 220, 300)):
        cv.line(img, (x, 60), (x, 180), (60, 190, 220), 5)
        p = [(x, 60), (x, 180)]
        marks.append(dict(id=f'line-{i:04d}', kind='stall_line', group='R', tag='both', sources=[dict(id=f'a{i}', layer='aerial', source='aerial')],
                          ground_ft=(np.asarray(p, float)/10).tolist(), photo_px=p))
        index[('aerial', f'a{i}')] = dict(color='white', row='R', zone=None)
    for j, (a, b) in enumerate((((420, 60), (620, 60)), ((420, 160), (620, 160)), ((420, 60), (420, 160)))):
        cv.line(img, a, b, (180, 110, 50), 5)
        marks.append(dict(id=f'line-{10+j:04d}', kind='zone_edge', group='Z', tag='both', sources=[dict(id=f'z{j}', layer='aerial', source='aerial')],
                          ground_ft=(np.asarray([a, b], float)/10).tolist(), photo_px=[a, b]))
        index[('aerial', f'z{j}')] = dict(color='white', row=None, zone='Z')
    colours, ledger = magnet.colour_marks(img, dict(marks=marks), index)
    assert ledger['palette'] == ['yellow', 'blue']
    assert {colours[f'line-{i:04d}'] for i in range(4)} == {'yellow'}
    assert {colours[f'line-{10+j:04d}'] for j in range(3)} == {'blue'}
    row = next(r for r in ledger['rows'] if r['row'] == 'R')
    assert row['changed'] and row['colour'] == 'yellow' and row['before'] == {'white': 4}


def test_neutral_paint_takes_the_colour_of_the_clearly_measured_rows():
    from pipeline.v3.lines.natural import magnet
    row = lambda measured, n, why='measured on the best-visible stall lines': dict(measured=measured, samples=n, why=why)
    rows = {'a': row('yellow', 300), 'b': row('yellow', 120), 'c': row('blue', 90), 'd': row('white', 900),
            'e': row('blue', 5000, 'best-visible paint unclear; kept the row majority')}
    assert magnet.measured_neutral(rows, ['yellow', 'blue']) == 'yellow'
    assert magnet.measured_neutral({'a': row('yellow', 100), 'c': row('blue', 100)}, ['yellow', 'blue']) is None
    assert magnet.measured_neutral({'d': row('white', 900)}, ['yellow', 'blue']) is None
    assert magnet.measured_neutral({'c': row('blue', 50)}, ['yellow', 'blue']) == 'blue'


def test_conflicting_low_support_stroke_uses_its_measured_zone_colour():
    from pipeline.v3.lines.natural import magnet
    doc = dict(lines=[dict(id='short', zone='access', kind='stripe'),
                      dict(id='strong', zone='access', kind='stripe'),
                      dict(id='unmapped', zone='unknown', kind='stripe')])
    meas = dict(lines={'short': dict(measured_color='blue', samples=4),
                       'strong': dict(measured_color='blue', samples=40),
                       'unmapped': dict(measured_color='blue', samples=2)},
                zones={'access': dict(measured_color='yellow', samples=20),
                       'unknown': dict(measured_color='white', samples=50)})
    overrides = magnet.zone_colour_overrides(doc, meas, ['yellow', 'blue'])
    assert overrides == {
        'short': ('yellow', 'conflicting stroke reading (blue, 4 samples) yields to measured zone access '
                             '(yellow, 20 samples)')
    }


def test_a_neutral_stripe_or_symbol_takes_the_measured_paint_around_it_and_a_line_does_not():
    from pipeline.v3.lines.natural import magnet
    mark = lambda i, kind, pts: dict(id=i, kind=kind, ground_ft=pts)
    result = dict(marks=[mark('edge', 'zone_edge', [(0, 0), (10, 0)]), mark('edge2', 'zone_edge', [(0, 0), (0, 10)]),
                         mark('far', 'stall_line', [(40, 0), (40, 18)]), mark('stripe', 'stripe', [(2, 2), (5, 5)]),
                         mark('glyph', 'symbol', [(4, 3), (5, 4), (4, 5)]), mark('line', 'stall_line', [(3, 1), (3, 8)]),
                         mark('lonely', 'symbol', [(80, 80), (81, 81)]), mark('piece', 'other', [(1, 1), (6, 1)])])
    meas = dict(lines={'edge': dict(measured_color='blue'), 'edge2': dict(measured_color='blue'),
                       'far': dict(measured_color='yellow'), 'stripe': dict(measured_color='white'),
                       'glyph': dict(measured_color='white'), 'line': dict(measured_color='white'),
                       'lonely': dict(measured_color='white'), 'piece': dict(measured_color='white')})
    rule_b = dict(outside_rows={k: dict(before='white', after='yellow') for k in ('stripe', 'glyph', 'line', 'lonely', 'piece')})
    out = magnet.part_colours(result, meas, rule_b, ['yellow', 'blue'])
    assert set(out) == {'stripe', 'glyph'} and {c for c, _ in out.values()} == {'blue'}


# ------------------------------------------------------------------------------------------- RE-090 visibility

from pipeline.v3.lines.natural import sheet, visibility as vis


def _persp():
    """A camera map with strong perspective: near (large y) ground is ~8x the far scale."""
    return Ground([[10., 0., 400.], [0., 4., 40.], [0., .012, 1.]])


def test_the_renderer_merges_same_colour_doubles_into_one_sheet_so_a_double_is_wider_not_darker():
    """RE-090 finding: same-colour marks go onto one coverage sheet before compositing. A doubled line's interior
    stays at full coverage (never painted twice), but the anti-aliased edges are blended again, and an offset double
    widens the line; once() paints it once."""
    f = Frame([0., 0.], .05, (400, 200))
    one = [dict(id='a', kind='line', type='stall', color='yellow', pts=[[2., 5.], [18., 5.]])]
    for off, more in ((0., .02), (.2, .3)):
        two = one + [dict(id='b', kind='line', type='stall', color='yellow', pts=[[2., 5. + off], [18., 5. + off]])]
        s1, s2 = sheet.draw(f, one)['yellow'].astype(int), sheet.draw(f, two)['yellow'].astype(int)
        assert s2.max() == s1.max() == 255 and (s2 >= s1).all()              # one sheet: never over full coverage
        assert s2.sum() > s1.sum() * (1 + more)                             # but heavier edges / a wider line
        once, _ = vis.once(two)
        assert np.array_equal(sheet.draw(f, once)['yellow'], sheet.draw(f, one)['yellow'])


def test_once_paints_a_doubled_line_once_and_leaves_distinct_lines():
    marks = [dict(id='long', kind='line', type='stall', color='yellow', pts=[[0., 0.], [20., 0.]]),
             dict(id='dup', kind='line', type='stall', color='yellow', pts=[[5., .2], [12., .2]]),
             dict(id='tail', kind='line', type='stall', color='yellow', pts=[[15., .25], [26., .25]]),
             dict(id='apart', kind='line', type='stall', color='yellow', pts=[[0., 3.], [20., 3.]]),
             dict(id='stripe', kind='stripe', type='stripe', color='yellow', pts=[[5., .1], [12., .1]])]
    out, led = vis.once(marks)
    ids = {m['id'] for m in out}
    assert 'dup' not in ids and {'long', 'apart', 'stripe'} <= ids, ids
    tail = [m for m in out if m.get('once_of') == 'tail']
    assert len(tail) == 1 and min(p[0] for p in tail[0]['pts']) >= 19.5, tail       # only its part past `long`
    assert {m['id'] for m in led['merged']} == {'dup', 'tail'}
    assert not vis.duplicates(out)                       # nothing doubled is left


def test_min_width_keeps_4_in_where_visible_and_widens_only_where_thin():
    g = _persp()
    near, far = [[0., 60.], [0., 70.]], [[0., 0.], [0., 10.]]
    for pts in (near, far):
        px = vis.photo_width_px(g.h, np.mean(pts, 0)[None], [np.subtract(pts[1], pts[0])], 1 / 3)[0]
        pieces, w = vis.ground_widths(g.h, pts, 1 / 3, 2.)
        if px >= 2.:
            assert np.allclose(w, 1 / 3), (px, w)
        else:
            assert (w > 1 / 3).all()
            mid = np.array([p.mean(0) for p in pieces])
            got = vis.photo_width_px(g.h, mid, [p[1] - p[0] for p in pieces], w)
            assert np.allclose(got, 2., atol=1e-6), got


def test_min_width_is_the_same_photo_width_for_a_line_seen_end_on_or_across():
    g = _persp()
    for d in ([1., 0.], [0., 1.], [1., 1.]):
        pts = [[0., 5.], (np.array([0., 5.]) + 4 * np.array(d) / np.linalg.norm(d)).tolist()]
        pieces, w = vis.ground_widths(g.h, pts, 1 / 3, 3.)
        got = vis.photo_width_px(g.h, np.array([p.mean(0) for p in pieces]), [p[1] - p[0] for p in pieces], w)
        assert (got >= 3. - 1e-6).all(), (d, got)


def test_min_width_comes_from_the_measured_blur():
    bands = [dict(ppf_mid=4., sigma_px=.8), dict(ppf_mid=16., sigma_px=1.2), dict(ppf_mid=30., sigma_px=None)]
    f = vis.min_width_px(bands)
    assert abs(float(f(4.)) - 2.355 * .8) < 1e-6 and abs(float(f(16.)) - 2.355 * 1.2) < 1e-6
    assert abs(float(f(1.)) - 2.355 * .8) < 1e-6                         # held flat past the ends
    assert abs(float(vis.min_width_px(bands, 1.25)(16.)) - 1.25 * 2.355 * 1.2) < 1e-6


def _stepped(sigma, ang=0., shape=(240, 240), S=8):
    """A camera-like edge pair: a step blurred by `sigma` px and integrated over each pixel (8x supersampled)."""
    yy, xx = np.mgrid[:shape[0] * S, :shape[1] * S].astype(np.float32) / S
    a = np.radians(ang)
    big = np.where((xx - shape[1] / 2) * np.cos(a) + (yy - shape[0] / 2) * np.sin(a) > 0, 160., 60.).astype(np.float32)
    big[yy > shape[0] * .75] += 40.
    big = cv.GaussianBlur(big, (0, 0), sigma * S)
    return cv.resize(big, (shape[1], shape[0]), interpolation=cv.INTER_AREA)


def test_edge_softness_measures_a_known_blur():
    for sigma, ang in ((.7, 0.), (1.5, 30.)):
        img = _stepped(sigma, ang); ppf = np.full(img.shape, 10., np.float32)
        b = vis.edge_softness(img, np.ones(img.shape, bool), ppf, bands=1)
        want = np.sqrt(sigma ** 2 + 1 / 12)                     # the blur plus the pixel aperture
        assert b[0]['sigma_px'] is not None and abs(b[0]['sigma_px'] - want) < .12, (sigma, b)


def test_softening_adds_only_the_missing_blur_and_reaches_the_photo_softness():
    photo = [dict(ppf_mid=5., sigma_px=1.5), dict(ppf_mid=20., sigma_px=.6)]
    paint = [dict(ppf_mid=5., sigma_px=.7), dict(ppf_mid=20., sigma_px=.9)]
    t = dict(vis.added_blur(photo, paint))
    assert abs(t[5.] - np.sqrt(1.5 ** 2 - .7 ** 2)) < 1e-9 and t[20.] == 0.     # never sharpened
    a = _stepped(.7) / 255.
    m = lambda img: vis.edge_softness(img * 255., np.ones(a.shape, bool), np.full(a.shape, 5., np.float32), bands=1)[0]['sigma_px']
    before = m(a)
    add = np.sqrt(1.5 ** 2 - before ** 2)
    soft = vis.soften(a.astype(np.float32), np.full(a.shape, add, np.float32))
    assert abs(m(soft) - 1.5) < .15, (before, m(soft))


def test_compensation_lifts_only_where_the_render_falls_off_faster_than_the_real_paint():
    bands = [dict(ppf_mid=m, ppf_lo=m * .8, ppf_hi=m * 1.2) for m in (4., 8., 16.)]
    band = np.repeat([0, 1, 2], 200)
    rng = np.random.default_rng(0)
    photo = np.r_[rng.normal(1., .05, 600)]
    render = np.r_[np.full(200, .25), np.full(200, .35), np.full(200, .5)] * (1 + rng.normal(0, .02, 600))
    table, led = vis.compensation(photo, render, band, bands)
    lift = dict(table)
    assert lift[16.] == 1. and lift[4.] > 1.6 and lift[4.] > lift[8.] > 1., table
    table2, _ = vis.compensation(photo, render[::-1].copy(), band, bands)      # render far brighter: no lift
    assert all(v == 1. for _, v in table2)
    table3, _ = vis.compensation(photo, render * np.where(band == 0, .2, 1.), band, bands, max_lift=2.)
    assert max(v for _, v in table3) <= 2.


def test_contrast_at_reads_a_bright_line_against_its_pavement():
    img = np.full((80, 200, 3), 70, np.uint8); img[38:42, :] = 200
    g = Ground([[2., 0., 0.], [0., 2., 0.], [0., 0., 1.]])
    marks = [dict(id='l', kind='line', type='stall', color='yellow', pts=[[10., 20.], [90., 20.]])]
    smp = vis.contrast_samples(marks, g, img.shape)
    c = vis.contrast_at(img, smp, np.full(len(smp['p']), .5))
    lum = lambda v: (v / 255.) ** 2.2
    assert len(c) > 50 and np.allclose(np.nanmedian(c), (lum(200) - lum(70)) / lum(70), rtol=.05), np.nanmedian(c)


def test_every_kind_gets_the_same_treatment():
    g = _persp(); f = Frame([-20., -5.], .05, (800, 600))
    sheets = []
    for t in ('stall', 'divider', 'zone_edge', 'stripe'):
        kind = 'stripe' if t == 'stripe' else 'line'
        sheets.append(sheet.draw(f, [dict(id=t, kind=kind, type=t, color='yellow', pts=[[-10., 2.], [10., 6.]])],
                                 ground=g, min_px=2.5)['yellow'])
    assert all(np.array_equal(sheets[0], s) for s in sheets[1:])


def test_presets_fresh_is_the_default_and_visibility_off_is_re087():
    assert vis.DEFAULT == 'fresh' and vis.look() == vis.PRESETS['fresh']
    off = vis.look('fresh', visibility=False)
    assert not off.wear and not off.visibility and not off.once and not off.soften and off.opacity == .92
    assert vis.look('worn', visibility=False).wear
    assert vis.PRESETS['enhanced'].boost > vis.PRESETS['fresh'].boost > vis.PRESETS['worn'].boost
    try:
        vis.look('enhanced', visibility=False); assert False
    except ValueError:
        pass


def test_visibility_off_draws_exactly_the_re087_sheets():
    g = _persp(); f = Frame([-20., -5.], .05, (800, 600))
    marks = [dict(id='a', kind='line', color='yellow', pts=[[-10., 2.], [10., 6.]]),
             dict(id='b', kind='outline', color='blue', pts=[[-5., 0.], [5., 0.], [5., 3.]], painted=[True, False, True])]
    old = sheet.draw(f, marks)
    shape = (400, 600)
    a1 = sheet.alphas(f, g, marks, shape, worn=False)
    a2 = sheet.alphas(f, g, marks, shape, look=vis.look('fresh', visibility=False))
    assert all(np.array_equal(a1[c], a2[c]) for c in a1) and set(old) == {'yellow', 'blue'}


# ---------------------------------------------------------------------------------------- RE-090 stray strokes

from pipeline.v3.lines.natural import stray


def test_stray_decision_deletes_only_when_all_five_are_no():
    no = {c: 'no' for c in stray.CHECKS}
    assert stray.decide(no) == 'delete'
    for c in stray.CHECKS:
        assert stray.decide(dict(no, **{c: 'yes'})) == 'keep'
        assert stray.decide(dict(no, **{c: 'unclear'})) == 'flag'
    assert stray.decide(dict(no, occlusion='unclear', visible_paint='yes')) == 'keep'


class _Cfg:
    min_samples, no_paint_share = 5, .15


def test_visible_paint_answers_from_the_audit_detector():
    s = stray.Settings()
    base = dict(samples=20, eligible_samples=20, open_sharp_fraction=1., paint_fraction=0., on_paint=False)
    assert stray.visible_paint(dict(base, on_paint=True, paint_fraction=.9), _Cfg, s)[0] == 'yes'
    assert stray.visible_paint(base, _Cfg, s)[0] == 'no'
    assert stray.visible_paint(dict(base, eligible_samples=3), _Cfg, s)[0] == 'unclear'          # pavement hidden
    assert stray.visible_paint(dict(base, open_sharp_fraction=.2), _Cfg, s)[0] == 'unclear'      # too blurry to say
    assert stray.visible_paint(dict(base, paint_fraction=.4), _Cfg, s)[0] == 'unclear'           # some paint


def test_aerial_support_along_near_and_none():
    s = stray.Settings()
    q = stray.dens([[0., 0.], [3., 0.]], s.sample_ft); t = stray.directions(q)
    along = {'a': (stray.dens([[-1., .3], [5., .3]], s.sample_ft), np.zeros(25))}
    across = {'a': (stray.dens([[1.5, -2.], [1.5, 2.]], s.sample_ft), np.full(17, 90.))}
    aside = {'a': (stray.dens([[0., 2.], [3., 2.]], s.sample_ft), np.zeros(13))}
    away = {'a': (stray.dens([[0., 9.], [3., 9.]], s.sample_ft), np.zeros(13))}
    assert stray.aerial_support(q, t, [], along, s)[0] == 'yes'
    assert stray.aerial_support(q, t, [], aside, s)[0] == 'unclear'
    assert stray.aerial_support(q, t, [], away, s)[0] == 'no'
    assert stray.aerial_support(q, t, ['a'], aside, s)[0] == 'yes'          # its own aerial source, 2 ft off
    assert stray.aerial_support(q, t, [], across, s)[0] != 'yes'


def test_part_of_marking_piece_touch_and_alone():
    s = stray.Settings()
    line = ('L', 'stall_line', np.array([[0., 0.], [18., 0.]]), True)
    m = lambda p: dict(id='m', kind='other', ground_ft=p)
    assert stray.part_of_marking(m([[19.5, .2], [21., .2]]), {}, [line], s)[0] == 'yes'          # a piece of L
    assert stray.part_of_marking(m([[9., .5], [9., 3.]]), {}, [line], s)[0] == 'yes'             # square to L
    assert stray.part_of_marking(m([[9., .5], [11., 2.5]]), {}, [line], s)[0] == 'unclear'       # odd angle
    assert stray.part_of_marking(m([[9., 5.], [11., 7.]]), {}, [line], s)[0] == 'no'
    assert stray.part_of_marking(m([[9., 5.], [11., 7.]]), {'row': 'r1'}, [line], s)[0] == 'yes'


def test_occlusion_share_and_touch():
    s = stray.Settings()
    cls = np.ones((100, 100), np.uint8)
    from pipeline.v3.slab.common import CODE
    cls[40:60, 40:60] = CODE['vehicle']
    occ = stray.occluders(cls)
    pts = lambda x0, x1: np.c_[np.linspace(x0, x1, 20), np.full(20, 50.)]
    ends = lambda x0, x1: np.array([[x0, 50.], [x1, 50.]])
    assert stray.occlusion(pts(42, 58), ends(42, 58), [2, 2], occ, s)[0] == 'yes'
    assert stray.occlusion(pts(20, 37), ends(20, 37), [3, 3], occ, s)[0] == 'unclear'           # touches the car
    assert stray.occlusion(pts(5, 20), ends(5, 20), [2, 2], occ, s)[0] == 'no'


def test_purpose_by_kind_and_near_a_glyph():
    s = stray.Settings()
    for k in ('arrow', 'symbol', 'zone_edge', 'divider'):
        assert stray.purpose(dict(id='x', kind=k, ground_ft=[[0., 0.], [1., 0.]]), [], s)[0] == 'yes'
    glyph = [('g', np.array([[0., 1.], [2., 1.]]))]
    assert stray.purpose(dict(id='x', kind='other', ground_ft=[[0., 0.], [1., 0.]]), glyph, s)[0] == 'unclear'
    assert stray.purpose(dict(id='x', kind='other', ground_ft=[[0., 9.], [1., 9.]]), glyph, s)[0] == 'no'


def test_stray_apply_removes_only_deleted_marks():
    led = dict(rows=[dict(id='a', decision='delete'), dict(id='b', decision='flag'), dict(id='c', decision='keep')])
    marks = [dict(id=i) for i in 'abcd']
    assert [m['id'] for m in stray.apply(marks, led)] == ['b', 'c', 'd']


# --------------------------------------------------------------------------------------- RE-090 pavement_ground

from pipeline.v3.lines.natural import surface


def _ground_scene():
    """10 px/ft. The lot is x < 150 px (open pavement). Asphalt continues past it under faint old blue paint, then a
    light concrete curb (x 250-269), then a roof the colour of asphalt (x >= 270). One placed line crosses them all."""
    rng = np.random.default_rng(3)
    H, W = 200, 400
    photo = np.clip(rng.normal(90, 3, (H, W, 3)), 0, 255).astype(np.uint8)
    photo[:, 250:270] = 200
    photo[99:102, 150:250] = (160, 110, 60)
    lot = np.zeros((H, W), np.uint8); lot[:, :150] = 255
    from pipeline.v3.slab.common import CODE
    cls = np.where(lot > 0, CODE['pavement'], CODE['outside']).astype(np.uint8)
    footprint = np.zeros((H, W), bool); footprint[98:103, 50:391] = True
    g = Ground([[10., 0., 0.], [0., 10., 0.], [0., 0., 1.]])
    mark = dict(id='m', kind='line', type='stall', color='blue', pts=[[5., 10.], [39., 10.]])
    return photo, lot, cls, footprint, g, mark


def test_base_ground_is_the_lot_plus_the_maps_ground_classes():
    from pipeline.v3.slab.common import CODE
    lot = np.zeros((4, 4), np.uint8); lot[0] = 255
    cls = np.zeros((4, 4), np.uint8); cls[1] = CODE['pavement']; cls[2] = CODE['fixture']; cls[3, :2] = CODE['vehicle']
    b = surface.base_ground(lot, cls)
    assert b[0].all() and b[1].all() and not b[2].any() and b[3, :2].all() and not b[3, 2:].any()
    assert np.array_equal(surface.base_ground(lot), lot > 0)


def test_ground_extends_over_asphalt_past_the_outline_but_not_over_a_curb_or_a_roof_behind_it():
    photo, lot, cls, fp, g, mark = _ground_scene()
    base = surface.base_ground(lot, cls)
    mask, info, kind = surface.extend(fp, base, photo, cls, np.full(lot.shape, 10., np.float32))
    row = mask[100]
    assert row[150:240].all()                      # asphalt past the outline, old paint under the line included
    assert not row[255:265].any()                  # the concrete curb
    assert not row[275:400].any()                  # asphalt-coloured roof, reached only across the curb
    assert (kind[100, 255:265] == 2).all() and (kind[100, 300:380] == 4).all()
    rows = surface.refused([mark], g, mask, photo.shape, kind=kind)
    why = {r['reason']: r['length_ft'] for r in rows}
    assert set(why) == {'curb or sidewalk', 'not connected'} and why['not connected'] >= 10, why
    assert surface.summary(rows)['by_reason']['curb or sidewalk']['pieces'] == 1


def test_refused_names_standing_objects_and_off_map_first():
    photo, lot, cls, fp, g, mark = _ground_scene()
    base = surface.base_ground(lot, cls)
    obj = np.zeros(lot.shape, np.float32); obj[90:110, 60:90] = 1.
    far = dict(mark, id='far', pts=[[30., 10.], [60., 10.]])          # runs off the photo
    rows = surface.refused([mark, far], g, base, photo.shape, objects=obj)
    got = {(r['id'], r['reason']) for r in rows}
    assert ('m', 'standing object') in got and ('far', 'off-map') in got
    assert all(r['length_ft'] >= 1 for r in rows)
