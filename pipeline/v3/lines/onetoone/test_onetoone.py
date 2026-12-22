import json

import numpy as np
import cv2 as cv
import pytest

from .fit import ends_to_paint, fit_line, held_out
from .paint import Photo, Sheet, length, visible
from .place import Settings, better_symbols, evidence_kind, groups, in_view, judge_group, place, read_trace, stands_for
from .surface import Surface, arrow_outline, camera_foot

FT = .1


def lot(lines=(), arrows=(), size=(120, 90), paint=205, seed=0, blocks=()):
    """Speckled pavement with 4 in stripes; ground feet x right, y up, origin bottom-left."""
    w, h = (int(v/FT) for v in size)
    im = np.random.default_rng(seed).normal(120, 5, (h, w, 1)).repeat(3, 2)
    im = cv.GaussianBlur(im, (0, 0), .8)
    px = lambda p: np.int32(np.rint(np.c_[np.asarray(p)[:, 0]/FT-.5, h-np.asarray(p)[:, 1]/FT-.5]*16))
    m = np.zeros((h, w), np.uint8)
    for a, b in lines:
        d = (np.array(b)-a)/np.linalg.norm(np.array(b)-a)
        n = np.array([-d[1], d[0]])/6
        cv.fillPoly(m, [px([a+n, b+n, b-n, a-n])], 255, cv.LINE_AA, 4)
    for a in arrows:
        cv.fillPoly(m, [px(arrow_outline(a))], 255, cv.LINE_AA, 4)
    k = cv.GaussianBlur(m, (0, 0), .8)[..., None]/255.
    im = im*(1-k)+paint*k
    for (x0, y0, x1, y1), v in blocks:
        im[h-int(y1/FT):h-int(y0/FT), int(x0/FT):int(x1/FT)] = v
    to_ground = np.array([[FT, 0, FT/2], [0, -FT, size[1]-FT/2], [0, 0, 1.]])
    return np.clip(im, 0, 255).astype(np.uint8), to_ground


def test_shifted_line_returns_to_its_paint():
    im, g = lot([((20, 20), (60, 32))])
    sheet = Sheet(im, g)
    p = np.array([[20.3, 20.4], [60.1, 31.4]])
    x = sheet.scan(p, 'yellow')
    assert visible(x) and held_out(p, x, lambda p, x, use=None: p) < .92 <= held_out(p, x)
    fit = ends_to_paint(fit_line(p, x), x)
    assert np.abs(fit-[[20, 20], [60, 32]]).max() < .25


def test_bare_pavement_and_dark_cracks_are_not_paint():
    im, g = lot([((20, 20), (60, 20))], paint=60)
    sheet = Sheet(im, g)
    assert not visible(sheet.scan([[20, 20], [60, 20]], 'white'))
    assert not visible(sheet.scan([[20, 60], [60, 70]], 'white'))


def test_line_beside_a_vehicle_is_flagged_not_dragged():
    im, g = lot([((20, 40), (70, 40))], blocks=[((30, 40.1, 50, 46), 25)])       # covers half the stripe's width
    x = Sheet(im, g).scan([[20, 40], [70, 40]], 'white')
    clear = x['seen'] & ~x['beside']
    assert clear.sum()*x['s'] > 20 and np.abs(x['offset'][clear]).max() < 1/6


def tilted(points, foot, height, slope):
    d = points-foot
    return points+d/height*(points@slope)[:, None]


def scene():
    """An oblique photo of a graded lot: plane homography plus height slope the homography does not know."""
    rows = [((x, 60.), (x, 78.)) for x in np.arange(20, 101, 9.)]+[((x, 100.), (x, 118.)) for x in np.arange(20, 101, 9.)]
    rows += [((20., 60.), (92., 60.)), ((20., 118.), (92., 118.))]
    arrows = [np.array([[x, 88.], [x+5, 88.], [x+3, 89.4], [x+5, 88.], [x+3, 86.6]]) for x in (30., 60., 85.)]
    im, g = lot(rows, arrows, (130, 150))
    size, focal, height = (2000, 1200), 1400., 60.
    pitch = np.deg2rad(32)
    r = np.array([[1, 0, 0], [0, -np.sin(pitch), -np.cos(pitch)], [0, np.cos(pitch), -np.sin(pitch)]])
    k = np.array([[focal, 0, size[0]/2], [0, focal, size[1]/2], [0, 0, 1.]])
    c = np.array([60., 0., height])
    h = k@np.c_[r[:, 0], r[:, 1], -r@c]
    slope = np.array([.002, -.006])
    yy, xx = np.mgrid[0:size[1], 0:size[0]]
    q = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    p = (np.linalg.inv(h)@q)
    p = (p[:2]/p[2]).T
    true = p.copy()
    for _ in range(12):
        true = p-(true-c[:2])/height*(true@slope)[:, None]
    u = (np.linalg.inv(g)@np.c_[true, np.ones(len(true))].T)[:2].T.astype(np.float32).reshape(*xx.shape, 2)
    photo = cv.remap(im, u[..., 0], u[..., 1], cv.INTER_LINEAR, borderValue=(120, 120, 120))
    ahead = ((np.linalg.inv(h)@q)[2].reshape(xx.shape) > 0) & (u.min(-1) > 3) & (u[..., 0] < im.shape[1]-3) & (u[..., 1] < im.shape[0]-3)
    marks = [dict(id=f's{i}', type='stall_line' if i < 18 else 'divider', color='yellow', ground_ft=[*map(list, r)],
                  group='a' if i < 9 or i == 18 else 'b') for i, r in enumerate(rows)]
    marks += [dict(id=f'a{i}', type='arrow', color='yellow', ground_ft=a.tolist(), group='arrows') for i, a in enumerate(arrows)]
    return photo, h, ahead.astype(np.uint8), dict(marks=marks), c, focal, slope


def test_camera_foot_and_graded_lot_placement():
    im, h, mask, doc, c, focal, slope = scene()
    foot, height = camera_foot(h, focal, im.shape[1::-1])
    assert np.allclose(foot, c[:2], atol=.05) and height == pytest.approx(c[2], abs=.05)
    marks = read_trace(doc)
    photo = Photo(im, h, mask)
    out, records, summary, surface = place(marks, photo, foot, height, Settings(workers=1, left_out=0.))
    for m in out:
        src = next(x for x in marks if x['id'] == m['sources'][0]['id'])
        if src['kind'] == 'arrow':
            continue
        want = tilted(src['pts'], foot, height, slope)
        got = np.array(m['ground_ft'])
        assert np.abs(got[[0, -1]]-want).max() < .45, src['id']
        assert length(got) == pytest.approx(length(want), abs=.4)                # shape and length are the trace's own
    assert summary['at_target'] >= .92*summary['drone_visible']
    assert {g['status'] for g in records} == {'placed'}
    again = Surface.load(json.loads(json.dumps(surface.record())))
    assert np.allclose(again.push([[50., 90.]]), surface.push([[50., 90.]]))


def test_long_move_needs_two_kinds_of_paint():
    s, surface = Settings(), Surface((0, 0), 90., np.array([[100., 0], [200, 50]]))
    surface.heights[:] = 3.                                                     # moves everything by several feet
    line = dict(id='a', kind='stall_line', color='yellow', pts=np.array([[150., 0], [150, 18]]), marking='m', aerial=True)
    arrow = dict(line, id='b', kind='arrow')
    row = lambda kind, miss: dict(kind=kind, off=np.array([miss, 0.]))
    assert judge_group([line, arrow], {'a': row('line', .1)}, surface, s)['status'] == 'unproven'
    assert judge_group([line, arrow], {'a': row('line', .1), 'b': row('arrow', .3)}, surface, s)['status'] == 'placed'
    assert judge_group([line, arrow], {'a': row('line', .1), 'b': row('arrow', 2.)}, surface, s)['status'] == 'unproven'


def test_groups_join_rows_and_arrows():
    mk = lambda i, k, p: dict(id=i, kind=k, color='yellow', pts=np.array(p, float), marking=i, aerial=True)
    marks = [mk('1', 'stall_line', [[0, 0], [0, 18]]), mk('2', 'stall_line', [[9, 0], [9, 18]]),
             mk('3', 'zone_edge', [[9, 18.3], [20, 30]]), mk('4', 'arrow', [[25, 40], [29, 40], [27, 41], [29, 40], [27, 39]]),
             mk('5', 'stall_line', [[80, 0], [80, 18]])]
    assert sorted(map(sorted, groups(marks, Settings()))) == [[0, 1, 2, 3], [4]]
    assert [evidence_kind(m) for m in marks[2:4]] == ['line', 'arrow']


def test_strokes_are_cut_at_buildings_not_at_small_gaps():
    class View:
        px = staticmethod(lambda q: np.asarray(q, float)*10)
    ground = np.ones((100, 400), np.uint8)
    p = np.array([[1., 5.], [39., 5.]])
    ground[:, 100:110] = 0                                                      # a pole: 1 ft
    assert [length(x) for x in in_view(View, ground, p)] == pytest.approx([38.])
    ground[:, 200:300] = 0                                                      # a building: 10 ft
    assert [length(x) for x in in_view(View, ground, p)] == pytest.approx([19., 9.], abs=.2)
    assert in_view(View, ground*0, p) == []


def test_a_symbol_the_photo_shows_better_wins():
    class View:
        im = np.full((400, 400, 3), 120, np.uint8)
        px = staticmethod(lambda q: np.asarray(q, float)*20)
    View.im[::3, ::2] = 124                                                     # some pavement texture
    View.im[196:204, 180:220] = (230, 190, 150)                                 # one blue stroke at (9..11, 10) ft
    drawn = dict(kind='symbol', group='s', tag='aerial-only', ground_ft=[[9., 11.2], [11., 11.2]])
    photo_drawn = dict(kind='symbol', group='t', tag='drone-only', ground_ft=[[9., 10.], [11., 10.]])
    assert [m['tag'] for m in better_symbols([drawn], [photo_drawn], View)] == ['drone-only']
    on = dict(drawn, ground_ft=[[9., 10.], [11., 10.]])
    assert better_symbols([on], [photo_drawn], View) == [on]


def test_todays_mark_stands_for_the_nearest_trace_mark():
    marks = [dict(id='a', kind='stall_line', pts=np.array([[0., 0.], [0., 18.]])), dict(id='b', kind='stall_line', pts=np.array([[9., 0.], [9., 18.]]))]
    final = {m['id']: dict(pts=m['pts']+[5., 0.]) for m in marks}               # the photo shows both 5 ft further east
    line = dict(kind='stall_line', ground_ft=[[6., 1.], [6., 17.]])
    assert stands_for(dict(line, tag='aerial-only'), marks, final) == 'b'
    assert stands_for(dict(line, tag='both'), marks, final) == 'a'
    assert stands_for(dict(line, kind='arrow', tag='both'), marks, final) is None


def test_one_marking_is_one_group():
    stripe = lambda i, y, g: dict(id=i, kind='stripe', marking=g, pts=np.array([[0., y], [4., y]]), color='blue', aerial=True)
    marks = [stripe('a', 0, 'zone'), stripe('b', 6, 'zone'), stripe('c', 3, 'other')]
    assert sorted(map(len, groups(marks, Settings()))) == [1, 2]
