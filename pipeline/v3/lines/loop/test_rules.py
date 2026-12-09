"""Shape-rule checks on synthetic lots (no Fraser numbers)."""
import numpy as np

from . import rules

FT = [[.25, 0, 0], [0, -.25, 0], [0, 0, 1.]]     # 0.25 ft per pixel, y up


def px(points):
    return [[x / .25, -y / .25] for x, y in points]


def make_row(angle_deg, count, pitch=9., depth=18., single=False, herringbone=False):
    k = 1 / np.tan(np.radians(angle_deg))
    lines = []
    for i in range(count):
        u = 10 + i * pitch
        if herringbone:
            lines += [[[u, 0], [u + k * depth, depth]], [[u, 0], [u + k * depth, -depth]]]
        elif single:
            lines.append([[u, 0], [u + k * depth, depth]])
        else:
            lines.append([[u - k * depth, -depth], [u + k * depth, depth]])
    return dict(id='R', kind='single' if single else 'double', divider=px([[10, 0], [10 + (count - 1) * pitch, 0]]),
                stall_lines=[px(l) for l in lines], color='white')


def test_angled_row_is_regular():
    m = rules.fit_row(make_row(60, 8), FT)
    assert abs(m['pitch'] - 9) < 1e-6 and rules.count(m) == 8 and abs(m['stall_angle_deg'] - 60) < 1e-6
    assert abs(m['wa'] - 18) < 1e-6 and abs(m['wb'] - 18) < 1e-6


def test_perpendicular_single_row():
    m = rules.fit_row(make_row(90, 12, single=True), FT)
    assert m['kind'] == 'single' and m['wb'] == 0 and abs(m['ka']) < 1e-9 and rules.count(m) == 12
    prims = rules.primitives(dict(rows={'R': m}, zones=[]))
    assert all(p['cls'] == 'stall' for p in prims) and len(prims) == 12      # no divider on a single row


def test_herringbone_row_has_two_slopes():
    m = rules.fit_row(make_row(60, 6, herringbone=True), FT)
    assert m['ka'] * m['kb'] < 0 and rules.count(m) == 6


def test_wedge_corners_are_row_nodes():
    row = make_row(60, 8)
    m = rules.fit_row(row, FT)
    k = m['ka']
    # a sloppy trace of the end triangle: each corner up to 2 ft off
    traced = [[10 - k * 18 + 1.5, -18 - 1], [10 + k * 18 - 1, 18 + 1.2], [10 - k * 18 - 2, 18 + .5]]
    z = rules.build_zone(dict(id='Z', type='end_triangle', row='R', end='start', outline=px(traced),
                              stripe_angle_deg=45, stripe_spacing_px=10), {'R': m}, FT)
    assert 'undrawn' not in z and z['row'] == 'R'
    kinds = [(v['kind'], v.get('s')) for v in z['params']['verts']]
    assert ('node', 'b') in kinds and ('node', 'a') in kinds
    ring = rules.to_row(m, z['ring'])
    ends = np.array([rules.node(m, 0, 'a'), rules.node(m, 0, 'b')])
    assert min(np.linalg.norm(ring - e, axis=1).min() for e in ends) < 1e-6      # shared corner, exactly
    # trimming the row leaves the wedge tied to the same lattice nodes
    stripes = rules.stripes(z)
    assert len(stripes) >= 3
    d = np.array([s[-1] - s[0] for s in stripes]); d /= np.linalg.norm(d, axis=1)[:, None]
    assert np.abs(np.abs(d @ d[0]) - 1).max() < 1e-6                               # one angle


def test_unrecognised_and_detached_are_left_blank():
    m = rules.fit_row(make_row(60, 8), FT)
    odd = rules.build_zone(dict(id='Q', type='unrecognised', row='R', outline=px([[0, 0], [5, 0], [5, 5]])), {'R': m}, FT)
    assert 'undrawn' in odd
    far = rules.build_zone(dict(id='W', type='end_triangle', row=None, outline=px([[300, 300], [320, 300], [320, 320]])), {'R': m}, FT)
    assert 'undrawn' in far
    model = dict(rows={'R': m}, zones=[odd, far])
    assert not [p for p in rules.primitives(model) if p['cls'] == 'wedge']


def _painted_lot(extra_depth):
    """A synthetic photo of an angled row whose first stall line is painted `extra_depth` ft longer
    than the regular lattice says, with the end triangle painted to that real corner."""
    import cv2 as cv
    from types import SimpleNamespace
    from scipy.ndimage import distance_transform_edt
    from importlib import import_module      # the loop reaches sibling packages, so load it by its full name
    run = import_module('pipeline.v3.lines.loop.run'); Placer = import_module('pipeline.v3.lines.loop.place').Placer
    m = rules.fit_row(make_row(60, 8), FT); k = m['ka']
    z = rules.build_zone(dict(id='Z', type='end_triangle', row='R', end='start', stripe_angle_deg=45, stripe_spacing_px=10,
                              outline=px([[10 - k * 18, -18], [10 + k * 18, 18], [10 - k * 18, 18]])), {'R': m}, FT)
    hg = np.array([[8., 0, 300], [0, -8., 360], [0, 0, 1]])                  # 8 px per ft
    def to_px(uv):
        x, y = rules.pt(m, uv)[0]; return int(round(8 * x + 300)), int(round(360 - 8 * y))
    extra = extra_depth or 0.
    corner = rules.node(m, 0, 'a'); real = [corner[0] + k * extra, corner[1] + extra]
    ring = [real if np.allclose(v, corner) else list(v) for v in rules.snapped_ring(m, z['params']['verts'])]
    paint = np.zeros((720, 1300), np.uint8)
    if extra_depth is not None:
        for i in range(1, 8):
            cv.line(paint, to_px(rules.node(m, i, 'b')), to_px(rules.node(m, i, 'a')), 255, 3)
        cv.line(paint, to_px(rules.node(m, 0, '0')), to_px(rules.node(m, 7, '0')), 255, 3)
        cv.line(paint, to_px(rules.node(m, 0, 'b')), to_px(real), 255, 3)
        for a, b in zip(ring, ring[1:] + ring[:1]):
            cv.line(paint, to_px(a), to_px(b), 255, 3)
    site = SimpleNamespace(base=np.zeros(paint.shape + (3,), np.uint8), valid=np.ones(paint.shape, bool),
                           dt=distance_transform_edt(paint == 0).astype(np.float32))
    state = run.State(dict(rows={'R': m}, zones=[z]), hg)
    return run.snap_corners(Placer(site), state, 'R'), state, m, real


def test_corner_snaps_to_painted_corner_and_shared_ends_follow():
    report, state, m, real = _painted_lot(1.5)
    assert [mv['corner'] for mv in report['moves']] == [['node', 0, 'a']] and report['paint_after'] > report['paint_before']
    prims = {p['id']: p['pts'] for p in rules.primitives(state.model)}
    line_end = prims['R/s0'][-1]
    assert np.linalg.norm(line_end - rules.pt(m, real)[0]) < .5              # within half a foot of the painted corner
    assert np.linalg.norm(prims['Z'] - line_end, axis=1).min() < 1e-9          # the wedge corner is the same point
    assert np.linalg.norm(prims['R/s1'][-1] - rules.pt(m, rules.node(m, 1, 'a'))[0]) < 1e-9   # neighbours untouched


def test_corner_stays_put_without_paint():
    report, state, m, _ = _painted_lot(None)
    assert not m.get('shift') and (report is None or report['moved'] == 0)


def test_access_aisle_is_a_slot_between_stall_line_directions():
    m = rules.fit_row(make_row(60, 8), FT); k = m['ka']
    # aisle on one side: one edge is stall line 3, the other lies 5 ft further, between lattice lines; sloppy trace
    ua, ub = 10 + 3 * 9, 10 + 3 * 9 + 5
    traced = [[ua + .5, .4], [ub - .5, -.3], [ub + k * 18 + .4, 18.5], [ua + k * 18 - .6, 17.6]]
    z = rules.build_zone(dict(id='A', type='access_aisle', row='R', outline=px(traced), stripe_angle_deg=45,
                              stripe_spacing_px=10, color='blue'), {'R': m}, FT)
    assert 'undrawn' not in z and z['type'] == 'access_aisle' and z['params']['sides'] == 'a'
    on = m['u0'] + 3 * m['pitch']                             # stall line 3 in row coordinates (the row starts at its divider)
    assert abs(z['params']['ua'] - on) < 1e-6                 # the edge next to stall line 3 IS stall line 3
    assert abs(z['params']['ub'] - (on + 5)) < .8             # the other edge stays where it was traced
    ring = rules.to_row(m, z['ring'])
    for a, b in ((ring[-2], ring[1]), (ring[-1], ring[0])):   # both long edges run in the stall-line direction
        d = np.asarray(a) - np.asarray(b); assert abs(d[0] - k * d[1]) < 1e-6
    assert len(rules.stripes(z)) >= 2


def test_curved_curb_outline_becomes_an_arc_between_its_corners():
    rng = np.random.default_rng(3)
    ang = np.radians(np.linspace(0, 90, 8)); r = 20 + rng.uniform(-.35, .35, len(ang)); r[[0, -1]] = 20
    traced = [[40, 40]] + [[40 + a * np.cos(t), 40 + a * np.sin(t)] for a, t in zip(r, ang)]     # a quarter-circle island
    z = rules.build_zone(dict(id='C', type='curb_zone', outline=px(traced), color='yellow'), {}, FT)
    ring = np.asarray(z['ring']); rad = np.linalg.norm(ring - [40, 40], axis=1)
    on_arc = rad > 1
    assert 'undrawn' not in z and on_arc.sum() >= 8 and np.abs(rad[on_arc] - 20).max() < .2    # smoother than the trace (0.35 ft)
    for corner in ([40, 40], [60, 40], [40, 60]):                                             # the three real corners survive
        assert np.linalg.norm(ring - corner, axis=1).min() < 1e-6
    straight = rules.build_zone(dict(id='S', type='curb_zone', outline=px([[0, 0], [10, .1], [20, 0], [20, 8], [10, 8.1], [0, 8]])), {}, FT)
    assert len(straight['ring']) == 4                                                          # extra points on straight edges go


def test_raised_island_is_never_drawn():
    m = rules.fit_row(make_row(60, 8), FT)
    z = rules.build_zone(dict(id='I', type='island', row='R', outline=px([[82, 0], [92, 18], [100, 0]])), {'R': m}, FT)
    assert 'island' in z['undrawn']
    model = dict(rows={'R': m}, zones=[z])
    assert not [p for p in rules.primitives(model) if p['id'].startswith('I')]


def test_tapered_aisle_keeps_its_traced_corners():
    m = rules.fit_row(make_row(60, 8), FT); k = m['ka']
    ua = 10 + 3 * 9                                           # a blue zone that narrows to a point: not a slot
    traced = [[ua, 0], [ua + 9, 0], [ua + k * 18 + 1, 18]]
    z = rules.build_zone(dict(id='A', type='access_aisle', row='R', outline=px(traced), color='blue'), {'R': m}, FT)
    assert 'undrawn' in z or z['type'] == 'snapped'


def test_single_row_whose_end_lines_overshoot_the_divider():
    row = make_row(90, 30, single=True)
    for i in (0, -1):                                         # the two end lines run 3 ft past the divider, as curb returns do
        (x0, y0), (x1, y1) = row['stall_lines'][i]; row['stall_lines'][i] = [[x0, y0 + 3 / .25], [x1, y1]]
    m = rules.fit_row(row, FT)
    assert rules.count(m) == 30 and abs(m['pitch'] - 9) < 1e-6 and m['lattice_rms_ft'] < .01


def test_uneven_row_keeps_the_traced_spacing():
    row = make_row(90, 12, single=True)
    at = [10 + 9 * i for i in range(12)]
    for i in range(5, 12): at[i] -= 4                          # a 5 ft access aisle after the fifth stall ...
    at[11] += 2.5                                              # ... and a wide last stall
    for i, x in enumerate(at):
        row['stall_lines'][i] = [[x / .25, y] for _, y in row['stall_lines'][i]]
    m = rules.fit_row(row, FT)
    assert rules.count(m) == 12 and 'du' in m
    lo, hi = rules.span(m)
    drawn = sorted(float(rules.pt(m, rules.stall_uv(m, i))[0, 0]) for i in range(lo, hi + 1))
    assert np.abs(np.array(drawn) - at).max() < 1e-6           # every line is where it was traced, not on an even grid
    aisle = [[at[4], 0], [at[5], 0], [at[5], 18], [at[4], 18]]
    z = rules.build_zone(dict(id='A', type='access_aisle', row='R', outline=px(aisle), color='blue'), {'R': m}, FT)
    assert z['type'] == 'access_aisle' and abs(z['params']['ua'] - rules.line_u(m, 4)) < 1e-6 and abs(z['params']['ub'] - rules.line_u(m, 5)) < 1e-6
    even = rules.fit_row(make_row(90, 12, single=True), FT)
    assert 'du' not in even                                    # an even row stays a plain lattice


def test_lines_closer_than_a_walkway_are_not_a_row():
    row = make_row(90, 6, single=True)
    for i, dx in enumerate((0, 3.5, -3, 4, -3.5, 3)):          # nothing like stall spacing
        row['stall_lines'][i] = [[x + dx / .25, y] for x, y in row['stall_lines'][i]]
    try:
        rules.fit_row(row, FT); assert False, 'lines 1.5 ft apart must be refused'
    except ValueError as exc:
        assert 'stall-spaced' in str(exc)


def test_passed_only_overlay_leaves_other_regions_blank(tmp_path):
    from types import SimpleNamespace
    from importlib import import_module
    run = import_module('pipeline.v3.lines.loop.run')
    near = dict(make_row(90, 6, single=True), id='A'); far = dict(make_row(90, 6, single=True), id='B')      # B is 60 ft away
    far['divider'] = [[x, y + 240] for x, y in far['divider']]
    far['stall_lines'] = [[[x, y + 240] for x, y in line] for line in far['stall_lines']]
    model = dict(rows={'A': rules.fit_row(near, FT), 'B': rules.fit_row(far, FT)}, zones=[])
    state = run.State(model, np.array([[8., 0, 100], [0, -8., 300], [0, 0, 1]]))      # row A lands above pixel row 320, row B below 620
    site = SimpleNamespace(base=np.zeros((900, 700, 3), np.uint8), lot=np.ones((900, 700), bool))
    everything = run.render(site, state, tmp_path / 'all.jpg')
    assert everything[:320].any() and everything[620:].any()
    passed = run.render(site, state, tmp_path / 'passed.jpg', only={'A'})
    assert passed[:320].any() and not passed[620:].any()                     # the region that did not pass stays blank
    assert not run.render(site, state, tmp_path / 'none.jpg', only=set()).any()
