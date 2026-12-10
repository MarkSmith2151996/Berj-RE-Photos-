"""Unit tests for the RE-060 grader on synthetic data (no aerial, no v22 export needed).

Run: PYTHONPATH=. .venv/bin/python -m pytest -q pipeline/v3/lines/v22method/grade/test_grade.py
Set V22_EXPORT_DIR to the v22 export folder to also check the category mapping on the real export.
"""
import math
import os
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest
from shapely.geometry import Point, box

from pipeline.v3.lines.v22method.grade import bluepaint, register, score, v22
from pipeline.v3.lines.v22method.grade.__main__ import REPO, outside_repo


def seg(a, b):
    return np.array([a, b], np.float64)


def ring(b):
    return np.asarray(b.exterior.coords, np.float64)[:-1]


def empty_ref(**kw):
    d = dict(stall_lines=[], yellow_wedges=[], handicap_groups=[], sign_zones=[])
    d.update(kw)
    return d


# ----------------------------------------------------------------------------- stall lines

def test_lines_match_on_the_same_paint_whatever_their_extent():
    ft = .2                                               # 1 ft = 5 px; neighbouring lines 9 ft = 45 px apart
    ref = [dict(id='a', seg=seg((0, 0), (0, 50))), dict(id='b', seg=seg((45, 0), (45, 50))),
           dict(id='c', seg=seg((90, 0), (90, 50)))]
    tr = [dict(id='A', seg=seg((2, 50), (2, 0))),          # reversed, 0.4 ft to the side
          dict(id='B', seg=seg((45, -20), (45, 70))),      # runs 4 ft past both ends
          dict(id='C', seg=seg((91, 0), (91, 25))),        # stops half way (the old ends/midpoint rule missed it)
          dict(id='F', seg=seg((15, 0), (15, 50))),        # parallel, 3 ft from a: a different line
          dict(id='X', seg=seg((300, 0), (300, 50)))]
    out = score.score_lines(ref, tr, ft)
    assert (out['matched'], out['missing'], out['extra']) == (3, 0, 2)
    assert out['_extra_ids'] == ['F', 'X']
    pairs = {(p[0], p[1]): p for p in out['_pairs']}
    assert pairs['a', 'A'][2] == pytest.approx(.4)                  # lateral ft
    assert (pairs['b', 'B'][5], pairs['b', 'B'][6]) == (-4., 4.)    # extent differences at both ends, ft
    assert (pairs['c', 'C'][5], pairs['c', 'C'][6]) == (0., -5.)
    assert out['end_err_ft']['median'] == pytest.approx(2.)         # ends 0,0 / 4,4 / 0,5
    assert out['matched_within_1ft_5deg'] == 3


def test_lines_split_and_merge():
    ft = .2
    ref = [dict(id='d', seg=seg((0, 0), (0, 50))),
           dict(id='e1', seg=seg((45, 0), (45, 24))), dict(id='e2', seg=seg((45, 26), (45, 50)))]
    tr = [dict(id='D1', seg=seg((.5, 0), (.5, 24))), dict(id='D2', seg=seg((.5, 26), (.5, 50))),
          dict(id='E', seg=seg((45.5, 0), (45.5, 50)))]
    out = score.score_lines(ref, tr, ft)
    assert (out['matched'], out['missing'], out['extra'], out['splits'], out['merges']) == (3, 0, 0, 1, 1)
    assert out['v22_length_covered']['median'] == pytest.approx(1.)


def test_lines_reject_wrong_angle_and_neighbours():
    ref = [dict(id='a', seg=seg((0, 0), (0, 50)))]
    assert score.match_lines(ref, [dict(id='A', seg=seg((-25, 25), (25, 25)))], .2)['pairs'] == []   # perpendicular
    tilt = 12. * math.pi / 180                                                                     # 12 deg off
    assert score.match_lines(ref, [dict(id='T', seg=seg((0, 0), (50 * math.sin(tilt), 50 * math.cos(tilt))))], .2)['pairs'] == []


def test_trace_line_on_a_v22_wedge_edge_is_covered_not_extra():
    ft = .2
    ref = empty_ref(yellow_wedges=[dict(id='w', polygon=np.array([[0, 0], [100, 0], [50, 60.]]), marks=[], stripes=[])])
    tr = [dict(id='on_edge', seg=seg((5, 1), (95, 1))),                 # along the wedge's long edge
          dict(id='crossing', seg=seg((30, -5), (30 + 50 * math.cos(math.radians(30)), -5 + 25))),
          dict(id='far', seg=seg((600, 600), (600, 650)))]                # outside v22 coverage (10 ft)
    out = score.score_lines([], tr, ft, ref, score.v22_coverage(ref, ft))
    assert out['_covered_ids'] == ['on_edge'] and out['covered_by_kind'] == {'yellow_wedges ring': 1}
    assert out['_extra_ids'] == ['crossing'] and out['_extra_outside_coverage_ids'] == ['far']
    assert (out['extra'], out['extra_outside_coverage']) == (1, 1)


# ----------------------------------------------------------------------------- zones and groups

def test_zone_coverage_matching_split_merge_and_centroid_needs_overlap():
    zone = lambda i, b: dict(id=i, polygon=ring(b))
    R = [zone('a', box(0, 0, 10, 10)), zone('c', box(20, 0, 30, 10)), zone('d', box(30, 0, 40, 10)),
         zone('f', box(100, 0, 104, 4))]
    T = [zone('b1', box(0, 0, 5, 10)), zone('b2', box(5, 0, 10, 10)),          # a split in two
         zone('e', box(20, 0, 40, 10)),                                         # c and d merged
         zone('g', box(104.5, 0, 108, 4))]                                      # centroid 4.25 ft from f, no overlap
    out = score.score_category('yellow_wedges', empty_ref(yellow_wedges=R), empty_ref(yellow_wedges=T), 1., None, None)
    assert (out['matched'], out['missing'], out['extra'], out['splits'], out['merges']) == (3, 1, 1, 1, 1)
    assert out['_missing_ids'] == ['f'] and out['_extra_ids'] == ['g']
    assert out['iou_matched']['median'] == pytest.approx(.5)                     # a: 1.0, c: .5, d: .5


def test_zone_iou_and_matching():
    a = dict(id='a', polygon=np.array([[0, 0], [10, 0], [10, 10], [0, 10.]]))
    b = dict(id='b', polygon=np.array([[5, 0], [15, 0], [15, 10], [5, 10.]]))
    far = dict(id='f', polygon=np.array([[100, 0], [110, 0], [110, 10], [100, 10.]]))
    out = score.score_category('yellow_wedges', dict(yellow_wedges=[a]), dict(yellow_wedges=[far, b]), 1., None, None)
    assert (out['matched'], out['missing'], out['extra']) == (1, 0, 1)
    assert out['iou_matched']['median'] == pytest.approx(1 / 3)
    assert out['union_iou'] == pytest.approx(50 / 250)


def test_boundary_distance_of_concentric_circles():
    c1 = Point(0, 0).buffer(50, 128); c2 = Point(0, 0).buffer(55, 128)
    assert score.boundary_distance(c1, c2, .5) == pytest.approx(5., abs=.05)


def _grp(gid, b, stripes=()):
    return dict(id=gid, row=None, parts=[dict(kind='aisle', polygon=ring(b), zone_id=None)], stripes=list(stripes))


def test_handicap_groups_need_iou_not_a_touch():
    ft = .2
    R = [_grp('g0', box(0, 0, 100, 100)), _grp('g1', box(500, 0, 600, 100)), _grp('g2', box(1000, 0, 1100, 100))]
    tiny = [_grp(f't{i}', box(x + 40, 40, x + 46, 46)) for i, x in enumerate((0, 500, 1000))]
    out = score.score_category('handicap_groups', empty_ref(handicap_groups=R), empty_ref(handicap_groups=tiny), ft, None, None)
    assert (out['matched'], out['missing'], out['extra']) == (0, 3, 3)
    hull = [_grp('hull', box(0, 0, 1100, 100))]
    out = score.score_category('handicap_groups', empty_ref(handicap_groups=R), empty_ref(handicap_groups=hull), ft, None, None)
    assert (out['matched'], out['missing'], out['extra']) == (0, 3, 1)
    halves = [_grp('h0', box(0, 0, 50, 100)), _grp('h1', box(50, 0, 100, 100)), _grp('s1', box(510, 0, 610, 100))]
    out = score.score_category('handicap_groups', empty_ref(handicap_groups=R), empty_ref(handicap_groups=halves), ft, None, None)
    assert (out['matched'], out['missing'], out['extra'], out['splits']) == (2, 1, 0, 1)
    assert out['groups'][0]['trace_ids'] == ['h0', 'h1'] and out['groups'][0]['iou'] == pytest.approx(1.)


def test_group_stripe_differences_and_missing_stripes():
    ref = [_grp('g', box(0, 0, 100, 100), v22.hatch_segments(box(0, 0, 100, 100), 45., 10., 0.)),
           _grp('k', box(400, 0, 500, 100), v22.hatch_segments(box(400, 0, 500, 100), 45., 10., 0.))]
    tr = [_grp('t', box(10, 0, 110, 100), v22.hatch_segments(box(10, 0, 110, 100), 50., 11., 3.)),
          _grp('u', box(400, 0, 500, 100)),                                     # matched but drew no stripes
          _grp('x', box(900, 0, 1000, 100))]
    out = score.score_category('handicap_groups', empty_ref(handicap_groups=ref), empty_ref(handicap_groups=tr), .5, None, None)
    g, k = out['groups']
    assert (out['matched'], out['missing'], out['extra']) == (2, 0, 1)
    assert g['angle_diff_deg'] == pytest.approx(5., abs=1e-6)
    assert g['spacing_diff_abs_pct'] == pytest.approx(10., abs=1e-6) and g['stripes_missing'] == 0
    assert g['iou'] == pytest.approx(90 / 110)
    assert k['stripes_missing'] == 1 and k['trace_stripes'] == 0 and 'angle_diff_deg' not in k
    assert (out['stripes_missing_groups'], out['stripe_pass'], out['stripe_fail']) == (1, 1, 1)


# ----------------------------------------------------------------------------- stripes

def test_hatch_and_stripe_stats_recover_angle_and_spacing():
    poly = box(0, 0, 200, 120)
    segs = v22.hatch_segments(poly, 35., 10., 3.)
    st = score.stripe_stats([segs])
    assert st['angle_deg'] == pytest.approx(35., abs=1e-6)
    assert st['spacing_px'] == pytest.approx(10., abs=1e-6)
    n = np.array([-math.sin(math.radians(35)), math.cos(math.radians(35))])
    offs = np.array([((s[0] + s[1]) / 2) @ n for s in segs])
    assert np.allclose((offs - 3.) / 10., np.round((offs - 3.) / 10.), atol=1e-6)   # lines n.p = phase + k*pitch


def test_stripe_stats_merges_pieces_of_one_line():
    a = v22.hatch_segments(box(0, 0, 50, 50), 90., 8., 0.)
    b = v22.hatch_segments(box(60, 0, 110, 50), 90., 8., 0.)       # same lines, second piece
    assert score.stripe_stats([a + b])['spacing_px'] == pytest.approx(8.)


def _stripe_mask(shape, angle, pitch, phase, width=2):
    m = np.zeros(shape, np.uint8)
    for s in v22.hatch_segments(box(0, 0, shape[1] - 1, shape[0] - 1), angle, pitch, phase):
        cv.line(m, tuple(np.round(s[0]).astype(int)), tuple(np.round(s[1]).astype(int)), 1, width)
    return m.astype(bool)


def test_best_phase_finds_painted_stripes():
    pitch, phase = 12., 5.
    paint = _stripe_mask((300, 300), 60., pitch, phase)
    field = score.PaintField.from_masks(dict(any=paint, blue=np.zeros_like(paint)), pixel_ft=.18)
    segs, ph, fit = score.best_phase_stripes(box(40, 40, 260, 260), 60., pitch, field, 'any')
    d = (ph - phase + pitch / 2) % pitch - pitch / 2
    assert abs(d) <= pitch / score.PHASE_STEPS + 1e-9
    assert fit > field.fit(v22.hatch_segments(box(40, 40, 260, 260), 60., pitch, phase + pitch / 2), 'any')


def _two_wedges(explicit_phase):
    e_box, g_box = box(30, 30, 140, 270), box(160, 30, 270, 270)
    explicit = [s.tolist() for s in v22.hatch_segments(e_box, 60., 12., explicit_phase)]
    return dict(rows=[], zones=[
        dict(id='E', type='end_triangle', row='R1', outline=ring(e_box).tolist(), stripes=explicit, color='yellow'),
        dict(id='G', type='end_triangle', row='R1', outline=ring(g_box).tolist(), stripe_angle_deg=60.,
             stripe_spacing_px=12., color='yellow')])


def test_explicit_and_generated_stripes_both_get_their_best_phase():
    paint = _stripe_mask((300, 300), 60., 12., 5.)
    field = score.PaintField.from_masks(dict(any=paint, blue=np.zeros_like(paint)), pixel_ft=.18)
    f = score.trace_features(_two_wedges(11.), 't', None, field)      # explicit stripes half a pitch off the paint
    E, G = f['yellow_wedges']
    share = lambda segs: (lambda c: c[0] / c[1])(field.on_counts(segs, 'any'))
    assert share(E['stripes']) < .3 and share(E['stripes_best']) > .9    # as drawn vs best phase, same angle/pitch
    assert share(G['stripes_best']) > .9                                 # no drawn phase: generated at best ...
    assert np.allclose(np.array(G['stripes']), np.array(G['stripes_best']))     # ... and that is also 'as drawn'
    region = score.region_masks(field, [f])
    p = score.paint_shares(field, f, 'yellow_wedges', region['yellow_wedges'])
    assert p['stripe_on_paint'] > p['as_drawn']['stripe_on_paint'] + .3
    assert p['explained'] > p['as_drawn']['explained']
    assert p['stripe_families'] == 2 and p['stripe_families_without_drawn_phase'] == 1
    assert 0 < p['stripe_on_paint_phase_avg'] < p['stripe_on_paint']


def test_flat_fit_curve_keeps_drawn_stripes_or_phase_zero():
    paint = np.ones((300, 300), bool)                                    # no stripe signal at all
    field = score.PaintField.from_masks(dict(any=paint, blue=np.zeros_like(paint)), pixel_ft=.18)
    f = score.trace_features(_two_wedges(11.), 't', None, field)
    E, G = f['yellow_wedges']
    assert E['families'][0]['flat'] and G['families'][0]['flat']
    assert E['stripes_best'] == E['stripes'] and 'as drawn' in E['families'][0]['phase_note']
    assert 'fixed phase 0' in G['families'][0]['phase_note']


def test_paint_shares_on_and_off_paint():
    paint = np.zeros((200, 200), bool); paint[100, 20:180] = True
    field = score.PaintField.from_masks(dict(any=paint, blue=np.zeros_like(paint)), pixel_ft=.1)
    on = empty_ref(stall_lines=[dict(id='on', seg=seg((20, 100), (179, 100)))])
    off = empty_ref(stall_lines=[dict(id='off', seg=seg((20, 150), (179, 150)))])   # 5 ft away
    region = score.region_masks(field, [on, off])
    a = score.paint_shares(field, on, 'stall_lines', region['stall_lines'])
    b = score.paint_shares(field, off, 'stall_lines', region['stall_lines'])
    assert a['on_paint'] == pytest.approx(1.) and a['explained'] == pytest.approx(1.)
    assert b['on_paint'] == 0. and b['explained'] == 0.


def test_handicap_paint_uses_the_handicap_mask_and_skips_occluded_samples():
    z = np.zeros((200, 200), bool)
    white = z.copy(); white[100, 20:180] = True                          # a white row line through the group
    occ = z.copy(); occ[:, 100:] = True                                  # a car over the right half
    field = score.PaintField.from_masks(dict(any=white, white=white, faint_blue=z, occluded=occ), pixel_ft=.1)
    n_on, n = field.on_counts([seg((20, 100), (179, 100))], 'hc')
    assert n_on == n and n == pytest.approx(80 / (score.SAMPLE_FT / .1), abs=2)   # white counts; only the left half counts


# ----------------------------------------------------------------------------- faint blue

def test_faint_blue_detector_sees_pale_band_and_masks_a_blue_car():
    rng = np.random.default_rng(1)
    img = np.empty((600, 600, 3), np.float32)
    img[:] = (150, 160, 165)
    img += rng.normal(0, 2.5, img.shape)
    img[100:400, 100:140] += (9, 0, -9)                                 # pale blue band, 7 x 54 ft
    img[200:280, 400:435] = (120, 60, 40)                               # dark blue car, 6 x 14 ft
    img = np.clip(img, 0, 255).astype(np.uint8)
    d = bluepaint.detect(img, .18)
    band = np.zeros((600, 600), bool); band[105:395, 105:135] = True
    car = np.zeros((600, 600), bool); car[200:280, 400:435] = True
    rest = np.ones((600, 600), bool); rest[80:420, 80:160] = False; rest[180:300, 380:455] = False
    assert d['faint_blue'][band].mean() > .6
    assert d['occluded'][car].mean() > .95 and not d['faint_blue'][car].any()
    assert d['faint_blue'][rest].mean() < .02 and not d['occluded'][band].any()


def test_handicap_group_without_blue_is_unreliable():
    z = np.zeros((300, 300), bool)
    blue = z.copy(); blue[100:150, 100:200] = True
    field = score.PaintField.from_masks(dict(any=z, faint_blue=blue), pixel_ft=.1)
    good = score.group_reliability(field, _grp('g', box(100, 100, 200, 150)))
    empty = score.group_reliability(field, _grp('e', box(10, 10, 60, 60)))
    assert good['reliable'] and good['blue_px'] >= score.HC_MIN_BLUE_PX
    assert not empty['reliable'] and 'fewer than' in empty['why']


# ----------------------------------------------------------------------------- trace -> categories

def test_trace_categories():
    trace = dict(rows=[
        dict(id='R1', kind='double', divider=[[100, 100], [100, 300]],
             stall_lines=[[[60, 120], [140, 120]], [[60, 160], [140, 160]]]),
        dict(id='R2', kind='single', divider=[[300, 100], [300, 300]], stall_lines=[[[260, 120], [300, 120]]])],
        zones=[
        dict(id='Z1', type='end_triangle', row='R1', end='start', outline=[[60, 100], [140, 100], [100, 60]],
             stripe_angle_deg=45, stripe_spacing_px=10, color='yellow'),
        dict(id='Z2', type='curb_zone', row=None, outline=[[400, 100], [450, 100], [450, 150], [400, 150]],
             edges=[dict(painted=True), dict(painted=False, against='curb'), dict(painted=True), dict(painted=True)],
             stripe_angle_deg=0, stripe_spacing_px=10, color='yellow'),
        dict(id='Z3', type='access_aisle', row='R1', end='end', outline=[[60, 300], [100, 300], [100, 340], [60, 340]],
             stripe_angle_deg=135, stripe_spacing_px=8, color='blue'),
        dict(id='Z4', type='access_aisle', row='R1', end='end', outline=[[101, 300], [140, 300], [140, 340], [101, 340]],
             stripe_angle_deg=135, stripe_spacing_px=8, color='blue'),
        dict(id='Z5', type='arrow', row=None, outline=[[0, 0], [5, 0], [5, 5]], color='yellow')])
    f = score.trace_features(trace, 't')
    assert len(f['stall_lines']) == 3 + 1                  # R1 lines + its divider, R2 line (no single divider)
    assert [z['id'] for z in f['yellow_wedges']] == ['Z1']
    assert [z['id'] for z in f['sign_zones']] == ['Z2']
    assert [g['id'] for g in f['handicap_groups']] == ['Z3+Z4']
    assert len(f['sign_zones'][0]['marks']) == 2           # the unpainted curb edge is not drawn
    st = score.stripe_stats(f['handicap_groups'][0]['stripe_sets'])
    assert st['angle_deg'] == pytest.approx(135.) and st['spacing_px'] == pytest.approx(8.)


def test_classification_by_type_with_and_without_groups():
    sq = lambda x: [[x, 0], [x + 10, 0], [x + 10, 10], [x, 10]]
    zones = [dict(id='C', type='curb_zone', row='R1', outline=sq(0), color='yellow', stripe_angle_deg=0, stripe_spacing_px=3),
             dict(id='E', type='end_triangle', row=None, outline=sq(20), color='yellow', stripe_angle_deg=0, stripe_spacing_px=3),
             dict(id='A', type='access_aisle', row=None, outline=sq(40), color='blue', stripe_angle_deg=0, stripe_spacing_px=3),
             dict(id='B', type='band', row='R2', outline=sq(60), color='blue', stripe_angle_deg=0, stripe_spacing_px=3),
             dict(id='H', type='access_aisle', row='R3', outline=sq(200), color='blue', stripe_angle_deg=0, stripe_spacing_px=3),
             dict(id='U', type='unrecognised', row='R4', outline=sq(400), color='yellow'),
             dict(id='V', type='unrecognised', row=None, outline=sq(600), color='blue')]
    got = []
    for groups in (None, [dict(id='G', row='R9', parts=[dict(kind='aisle', polygon=sq(800), zone_id=None)],
                                stripes=[[[800, 5], [810, 5]]])]):
        t = dict(rows=[], zones=zones) if groups is None else dict(rows=[], zones=zones, groups=groups)
        f = score.trace_features(t, 'x')
        got.append(([z['id'] for z in f['yellow_wedges']], [z['id'] for z in f['sign_zones']],
                    [g['id'] for g in f['handicap_groups'] if g['id'] != 'G']))
    assert got[0] == got[1] == (['E', 'B', 'U'], ['C', 'A', 'V'], ['H'])


def test_trace_groups_from_grid():
    trace = dict(rows=[], zones=[], groups=[dict(
        id='G1', row='R1', color='blue', parts=[dict(kind='aisle', polygon=[[0, 0], [40, 0], [40, 20], [0, 20]], zone_id='Z9')],
        grid=dict(angle_deg=30, pitch_px=6, phase_px=1.5))])
    f = score.trace_features(trace, 'new')
    g = f['handicap_groups'][0]
    st = score.stripe_stats([g['stripes']])
    assert st['angle_deg'] == pytest.approx(30.) and st['spacing_px'] == pytest.approx(6.)
    assert g['stripe_source'] == 'grid with phase'


def test_trace_frame_mapping():
    meta = dict(to_feet=[[.2, 0, -10], [0, -.2, 10], [0, 0, 1]])
    same = dict(overhead=dict(to_feet=meta['to_feet']))
    M, _ = score.trace_to_overhead(same, meta)
    assert np.allclose(M, np.eye(3))
    other = dict(overhead=dict(to_feet=[[.4, 0, -10], [0, -.4, 10], [0, 0, 1]]))
    M, note = score.trace_to_overhead(other, meta)
    assert np.allclose(register.apply_h(M, [[10, 10]]), [[20, 20]]) and 'feet' in note


def test_scores_only_strips_ids_geometry_and_signed_differences():
    d = dict(count=3, matched=2, _pairs=[('a', 'b')], _extra_ids=['x'],
             groups=[dict(v22_id='g', trace_ids=['t'], v22_angle_deg=40., v22_spacing_ft=3.5, trace_spacing_ft=3.2,
                          angle_diff_deg=2.5, spacing_diff_ft=-.3, spacing_diff_pct=-8.6, spacing_diff_abs_pct=8.6,
                          iou=.5, paint=dict(mask='hc', on_paint=.5)), dict(v22_id='h', density_ring=.1, matched=False)])
    assert score._numbers(d) == dict(count=3., matched=2., groups=[
        dict(iou=.5, angle_diff_deg=2.5, spacing_diff_abs_pct=8.6, paint=dict(on_paint=.5)), dict(matched=False)])


# ----------------------------------------------------------------------------- registration

def _texture(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    img = cv.GaussianBlur(rng.normal(128, 40, (n, n)).astype(np.float32), (0, 0), 4)
    img = cv.normalize(img, None, 40, 200, cv.NORM_MINMAX).astype(np.uint8)
    for _ in range(600):
        x, y = rng.integers(0, n, 2); w, h = rng.integers(8, 70, 2); c = int(rng.integers(0, 256))
        if rng.random() < .5:
            cv.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), c, -1)
        else:
            cv.circle(img, (int(x), int(y)), int(w // 2), c, -1)
    return cv.cvtColor(img, cv.COLOR_GRAY2BGR)


def test_registration_on_synthetic_warp():
    aerial = _texture()
    s, rot = 2.41, math.radians(-60)
    H_true = np.array([[s * math.cos(rot), -s * math.sin(rot), 900], [s * math.sin(rot), s * math.cos(rot), 1300],
                       [2e-6, -1e-6, 1.]])
    blurred = cv.GaussianBlur(aerial, (0, 0), 1.0)
    shot = cv.warpPerspective(blurred, np.linalg.inv(H_true), (520, 320), flags=cv.INTER_LINEAR)
    reg = register.register(shot, aerial, pixel_ft=.18)
    H = np.asarray(reg['H_v22_to_aerial'])
    g = np.stack(np.meshgrid(np.linspace(0, 519, 9), np.linspace(0, 319, 6)), -1).reshape(-1, 2)
    err = np.linalg.norm(register.apply_h(H, g) - register.apply_h(H_true, g), axis=1)
    assert np.percentile(err, 90) < 1.5, err
    assert reg['scale_aerial_px_per_native_px'] == pytest.approx(s, rel=.01)
    assert reg['rotation_deg'] == pytest.approx(-60., abs=.5)
    assert reg['inliers'] >= 20
    assert reg['held_out']['within'] > 0 and reg['held_out']['aerial_px']['median'] < register.HELD_OUT_PX
    ic = register.independent_check(H, shot, aerial, .18)
    assert ic['inliers'] >= 20 and ic['H_vs_independent_H_over_screenshot_aerial_px']['p90'] < 2.


def test_footprint_is_mapped_border():
    H = np.diag([2., 2., 1.])
    fp = register.footprint(H, (10, 5))
    assert np.allclose(fp.min(0), [-1, -1]) and np.allclose(fp.max(0), [19, 9])


def test_outputs_must_stay_outside_repo(tmp_path):
    with pytest.raises(SystemExit):
        outside_repo(REPO / 'pipeline')
    assert outside_repo(tmp_path) == tmp_path.resolve()


# ----------------------------------------------------------------------------- the real export (optional)

@pytest.mark.skipif(not os.environ.get('V22_EXPORT_DIR'), reason='set V22_EXPORT_DIR to the v22 export folder')
def test_v22_category_mapping_on_export():
    doc = v22.load_geometry(Path(os.environ['V22_EXPORT_DIR']))
    f = v22.native_features(doc)
    assert len(f['stall_lines']) == 99
    assert [z['id'] for z in f['yellow_wedges']] == [f'area_{i:04d}' for i in (1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 19)]
    assert [z['id'] for z in f['sign_zones']] == ['area_0005', 'area_0012', 'area_0013', 'area_0014']
    areas = {a['id']: a for a in doc['areas']}
    assert [areas[i]['class'] for i in ('area_0012', 'area_0013', 'area_0014')] == ['access_aisle_area'] * 3
    assert all(areas[i]['row_id'] is None for i in ('area_0012', 'area_0013', 'area_0014'))
    assert [g['id'] for g in f['handicap_groups']] == ['v22_left', 'v22_center', 'v22_right']
    assert all(sorted(set(g['mark_classes'])) == ['access_aisle_boundary', 'row_divider', 'stall_endline']
               for g in f['handicap_groups'])
    assert sum(len(z['stripes']) for z in f['yellow_wedges'] + f['sign_zones']) == 129 + 9   # every rendered stripe
    assert sorted(e['id'] for e in f['excluded_rendered']) == ['stroke_0084', 'stroke_0085', 'stroke_0086', 'symbol_0001']
    assert not f['notes']
