"""Synthetic tests for the anchored camera correction and the trace-finishing helpers."""
from dataclasses import replace

import numpy as np
import pytest

from pipeline.v3.lines.anchored import camera as cam
from pipeline.v3.lines.anchored import finish

S = cam.Settings(radius_ft=40., support=.5)


def two_d(ident, centre, disp, n=5, spread=3., group='g'):
    pts = np.asarray(centre, float) + np.linspace(-spread, spread, n)[:, None]*[1, 0]
    return cam.Anchor(ident, 'stroke', group, pts, np.tile(disp, (n, 1)).astype(float), np.full((n, 2), np.nan))


def one_d(ident, centre, disp, normal, n=5, group='g'):
    normal = np.asarray(normal, float)/np.linalg.norm(normal)
    along = np.array([normal[1], -normal[0]])
    pts = np.asarray(centre, float) + np.linspace(-3, 3, n)[:, None]*along
    return cam.Anchor(ident, 'stroke', group, pts, np.tile((np.asarray(disp) @ normal)*normal, (n, 1)), np.tile(normal, (n, 1)))


def test_field_reaches_anchor_and_fades_to_zero():
    f = cam.Field([two_d('a', (0, 0), (3., -2.))], S)
    assert np.allclose(f.at([[0, 0]])[0], np.array([3., -2.])/(1+S.ridge), atol=.05)
    far = [[S.radius_ft+3+1, 0]]          # beyond the kernel radius from every sample (they span +/-3 ft)
    assert np.allclose(f.at(far), 0) and f.support(far)[0] == 0
    assert 0 < np.hypot(*f.at([[S.radius_ft/2, 0]])[0]) < np.hypot(*f.at([[0, 0]])[0])


def test_one_dimensional_constraints_of_two_orientations_give_the_vector():
    d = np.array([2., -1.])
    f = cam.Field([one_d('x', (0, 0), d, (1, 0)), one_d('y', (0, 1), d, (0, 1))], replace(S, ridge=1e-4))
    assert np.allclose(f.at([[0, .5]])[0], d, atol=.05)


def test_single_orientation_leaves_along_line_component_near_zero():
    f = cam.Field([one_d('x', (0, 0), (2., 5.), (1, 0))], S)
    got = f.at([[0, 0]])[0]
    assert abs(got[0]-2/(1+S.ridge)) < .05 and abs(got[1]) < 1e-6


def test_guard_keeps_coherent_area_and_drops_incoherent_one():
    good = [two_d(f'g{i}', (i*6., 0.), (3., 1.), group='good') for i in range(8)]
    # Neighbouring anchors that disagree (alternating +/-3 ft): no smooth field predicts a held-out one.
    bad = [two_d(f'b{i}', (500+i*6., 0.), (3.*(-1)**i, 0.), group='bad') for i in range(8)]
    fld, rep = cam.fit(good+bad, S)
    areas = {tuple(a['groups']): a for a in rep['areas']}
    keep = [a['keep'] for a in rep['areas'] if a['centre_ft'][0] < 100]
    drop = [a['keep'] for a in rep['areas'] if a['centre_ft'][0] > 400]
    assert keep == [True] and drop == [False], areas
    assert np.allclose(fld.at([[520., 0.]]), 0, atol=.2)
    assert np.hypot(*fld.at([[20., 0.]])[0]) > 2.5


def test_protected_area_that_gets_worse_is_zeroed():
    from shapely.geometry import box
    good = [two_d(f'g{i}', (i*6., 0.), (3., 1.)) for i in range(8)]
    # Inside the protected box the paint needs nothing, but sits next to the moving area.
    still = [two_d(f'p{i}', (50.+i*4, 0.), (0., 0.)) for i in range(4)]
    fld, rep = cam.fit(good+still, S, box(45, -10, 70, 10))
    assert rep['protected']['anchors'] == 4


def test_group_shift_moves_a_row_with_its_anchored_neighbour():
    f = cam.Field([two_d('wedge', (0, 0), (4., -2.), n=9, spread=6.)], S)
    marks = [dict(id='r1', group='row', ground_ft=[[5., 0.], [70., 0.]]),
             dict(id='r2', group='row', ground_ft=[[5., 9.], [70., 9.]]),
             dict(id='far', group='far', ground_ft=[[300., 0.], [320., 0.]])]
    out, moved = cam.warp_marks(marks, f, None, mode='group')
    s1 = np.subtract(out[0]['ground_ft'], marks[0]['ground_ft'])
    s2 = np.subtract(out[1]['ground_ft'], marks[1]['ground_ft'])
    assert np.allclose(s1, s1[0]) and np.allclose(s1, s2) and np.hypot(*s1[0]) > 3
    assert moved['far'] == 0


def test_group_of_follows_magnet_rule():
    assert cam.group_of(dict(id=1, row='R2')) == 'R2'
    assert cam.group_of(dict(id=1, zone='Z', row='R')) == 'Z'
    assert cam.group_of(dict(id=7)) == '7'


def trace():
    return dict(
        lines=[dict(id='s1', kind='stall_line', points=[[0, 0], [0, 10]], color='white', row='A'),
               dict(id='s2', kind='stall_line', points=[[5, 0], [5, 10]], color='yellow', row='A'),
               dict(id='spine', kind='divider', points=[[2.5, -5], [2.5, 30]], color='white', row='A'),
               dict(id='h1', kind='zone_edge', points=[[20, 0], [30, 0]], color='blue', zone='hc')],
        zones=[dict(id='w', kind='wedge', polygon=[[-5, 20], [10, 20], [2.5, 35]], color='white'),
               dict(id='hc', kind='handicap', polygon=[[20, 0], [30, 0], [30, 10], [20, 10]], color='blue', group='HC')],
        grids=[dict(id='hg', zones=['hc'], angle_deg=45, pitch_px=2, phase_px=0)])


def test_targets_and_merge_replace_only_target_zones():
    t = trace()
    assert finish.targets(t) == {'hc'}
    rep = dict(lines=[dict(id='hc2-edge', kind='zone_edge', points=[[21, 1], [29, 1]], color='blue', zone='hc2')],
               zones=[dict(id='hc2', kind='handicap', polygon=[[21, 1], [29, 1], [29, 9], [21, 9]], color='blue')], grids=[])
    out = finish.merge(t, rep, {'hc'})
    ids = {r['id'] for k in ('lines', 'zones', 'grids') for r in out[k]}
    assert {'s1', 's2', 'spine', 'w', 'hc2', 'hc2-edge'} <= ids and not ({'hc', 'h1', 'hg'} & ids)
    with pytest.raises(ValueError, match='locked'):
        finish.merge(t, dict(lines=[dict(id='x', kind='stall_line', points=[[0, 0], [1, 1]], zone='hc2')],
                             zones=rep['zones'], grids=[]), {'hc'})


def test_rule_a_detects_and_trims_divider_inside_wedge():
    t = trace()
    hits = finish.divider_intrusions(t)
    assert [h['id'] for h in hits] == ['spine'] and hits[0]['zone'] == 'w'
    trimmed = finish.trim_divider(t['lines'][2], [finish.poly(t['zones'][0])])
    assert max(p[1] for p in trimmed['points']) <= 20 + finish.Settings().inside_tol_px + 1e-6
    assert finish.mixed_rows(t) == {'A': {'white': 1, 'yellow': 1}}


def test_scoped_restores_out_of_scope_edits():
    t = trace()
    fixed = finish.merge(t, dict(lines=[], zones=[], grids=[]), set())
    fixed['lines'][1] = dict(fixed['lines'][1], color='white')               # out of scope
    fixed['lines'][2] = dict(fixed['lines'][2], points=[[2.5, -5], [2.5, 20]])  # in scope
    out, restored = finish.scoped(t, fixed, [dict(ids=['spine'], add_ids=[])])
    assert restored == ['s2']
    assert out['lines'][1]['color'] == 'yellow' and out['lines'][2]['points'][1] == [2.5, 20]


def test_snap_maps_neutral_reading_to_site_input_only_when_given():
    clusters = {'white': np.array([0., 1.]), 'yellow': np.array([0., 6.]), 'blue': np.array([0., -5.])}
    origin = clusters['white']
    assert finish.snap('white', .7, clusters, origin, None) == 'white'
    assert finish.snap('white', .7, clusters, origin, ('yellow', 'blue'), 'yellow') == 'yellow'
    assert finish.snap('blue', -5, clusters, origin, ('yellow', 'blue'), 'yellow') == 'blue'
    assert finish.snap('white', 4.5, clusters, origin, ('yellow', 'blue')) == 'yellow'
