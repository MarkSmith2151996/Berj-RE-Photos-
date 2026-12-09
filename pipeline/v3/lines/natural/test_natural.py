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
