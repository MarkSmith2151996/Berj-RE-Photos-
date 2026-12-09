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


# ---- RE-058: painted edges, point rebuild flags, free zones, stripe score, lot clip, zone matches ----
def _mods():
    from importlib import import_module      # the loop reaches sibling packages, so load it by its full name
    return import_module('pipeline.v3.lines.loop.run'), import_module('pipeline.v3.lines.loop.place').Placer


def _site(paint, lot=None):
    """A synthetic photo whose only evidence is `paint` (uint8, 255 = paint)."""
    from types import SimpleNamespace
    from scipy.ndimage import distance_transform_edt
    return SimpleNamespace(base=np.zeros(paint.shape + (3,), np.uint8), valid=np.ones(paint.shape, bool), paint=paint > 0,
                           lot=np.ones(paint.shape, bool) if lot is None else lot, dt=distance_transform_edt(paint == 0).astype(np.float32))


def _segments(polylines):
    return [np.asarray(q)[k:k + 2] for q in polylines for k in range(len(q) - 1)]


def _near(seg, p, tol=.3):
    a, b = seg; t = np.clip((np.asarray(p) - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
    return np.linalg.norm(a + t * (b - a) - p) < tol


HG = np.array([[8., 0, 100], [0, -8., 300], [0, 0, 1]])      # 8 px per ft, y up
BOX = [[0, 0], [24, 0], [24, 12], [0, 12]]
CURB = [dict(painted=True, against=None), dict(painted=False, against='curb'), dict(painted=True), dict(painted=True)]


def test_unpainted_zone_edges_are_never_drawn():
    run, _ = _mods(); from pipeline.v3.lines.finish import marks as mk
    z = rules.build_zone(dict(id='C', type='curb_zone', outline=px(BOX), edges=CURB, stripe_angle_deg=45, stripe_spacing_px=10), {}, FT)
    model = dict(rows={}, zones=[z]); prims = rules.primitives(model)
    outline = [p['pts'] for p in prims if p['cls'] == 'wedge']
    segs = _segments(outline)
    assert len(segs) == 3 and not any(_near(s, [24, 6]) for s in segs)          # the curb edge x = 24 is a limit, not a line
    assert all(any(_near(s, m) for s in segs) for m in ([12, 0], [12, 12], [0, 6]))      # the painted edges are drawn
    assert max(p['pts'][:, 0].max() for p in prims if p['cls'] == 'stripe') > 23.9      # stripes still fill the whole outline
    drawn = _segments([q for m in mk.from_state(run.State(model, HG)) for c, q, _ in mk.segments(m) if c == 'wedge'])
    assert len(drawn) == 3 and not any(_near(s, [8 * 24 + 100, 300 - 8 * 6]) for s in drawn)      # lines.png leaves it out too
    plain = rules.build_zone(dict(id='C', type='curb_zone', outline=px(BOX)), {}, FT)      # no edges list: every edge, as before
    assert [p['closed'] for p in rules.primitives(dict(rows={}, zones=[plain])) if p['cls'] == 'wedge'] == [True]
    # a row wedge: its flags ride on the snapped corners, so they follow the wedge when it slides along the row
    m = rules.fit_row(make_row(60, 8), FT); k = m['ka']
    tr = [[10 - k * 18, -18], [10 + k * 18, 18], [10 - k * 18 - 2, 18]]
    w = rules.build_zone(dict(id='W', type='end_triangle', row='R', end='start', outline=px(tr),
                              edges=[True, True, dict(painted=False, against='building')]), {'R': m}, FT)
    assert w['type'] == 'snapped' and [q['painted'] for q in w['params']['verts']].count(False) == 1
    segs = _segments([p['pts'] for p in rules.primitives(dict(rows={'R': m}, zones=[w])) if p['id'].split('/')[0] == 'W' and p['cls'] == 'wedge'])
    gone = (np.array(tr[2]) + tr[0]) / 2
    assert len(segs) == 2 and not any(_near(s, gone, .5) for s in segs)
    from pipeline.v3.lines.loop import trace      # the tracer is asked for the per-edge list
    assert '"painted"' in trace.PROMPT.format(W=1, H=1, FT=.25, SV=.5, SVI=2, PW=1, PH=1, PS=.1, CX=0, CY=0, YAW=0, PY='py')


def test_trace_note_sends_zone_to_point_rebuild():
    run, _ = _mods()
    for note, word in (('outline approximate under parked cars', 'approximate'), ('Hidden by a truck', 'hidden'),
                       ('corner MASKED by a tree', 'masked'), ('ends interpolated', 'interpolated'), ('partly obscured', 'obscured'),
                       ('cars cover the curb end', 'cover'), ('unclear where it stops', 'unclear'), ('clear paint', None), ('', None)):
        assert rules.needs_point_rebuild(dict(note=note)) == word, note
    m = rules.fit_row(make_row(60, 8), FT); k = m['ka']
    tr = px([[10 - k * 18, -18], [10 + k * 18, 18], [10 - k * 18, 18]])
    z = rules.build_zone(dict(id='Z', type='end_triangle', row='R', end='start', outline=tr, note='far corner hidden under a van'), {'R': m}, FT)
    assert 'undrawn' not in z and z['rebuild'] == 'points' and "'hidden'" in z['rebuild_reason']      # still built: the rebuild is its own tool
    rep = run.zone_report(z)
    assert rep['rebuild'] == 'points' and 'hidden' in rep['rebuild_reason']
    assert 'rebuild' not in rules.build_zone(dict(id='Z', type='end_triangle', row='R', end='start', outline=tr), {'R': m}, FT)


def test_curb_zone_with_no_row_gets_corner_snap_and_report():
    import cv2 as cv
    run, Placer = _mods()
    z = rules.build_zone(dict(id='C', type='curb_zone', outline=px(BOX), stripe_angle_deg=45, stripe_spacing_px=10), {}, FT)
    assert z['type'] == 'free' and z['shape'] == 'curb_zone' and z['params'] and z['iou'] > .99
    rep = run.zone_report(z)
    assert rep['type'] == 'curb_zone' and rep['params']['verts'] and rep['iou'] is not None
    real = [25.5, 13.]                                         # the painted far corner sits 1.5 ft east and 1 ft north of the trace
    paint = np.zeros((400, 420), np.uint8); P = lambda p: (int(round(8 * p[0] + 100)), int(round(300 - 8 * p[1])))
    ring = [BOX[0], BOX[1], real, BOX[3]]
    for a, b in zip(ring, ring[1:] + ring[:1]): cv.line(paint, P(a), P(b), 255, 3)
    state = run.State(dict(rows={}, zones=[z]), HG)
    snap = run.snap_corners(Placer(_site(paint)), state, 'C')
    assert snap and ['free', 'C', 2] in [mv['corner'] for mv in snap['moves']]
    assert np.linalg.norm(np.asarray(z['ring'])[2] - real) < .5 and np.linalg.norm(np.asarray(z['ring'])[0]) < 1e-9
    drawn = next(p['pts'] for p in rules.primitives(state.model) if p['id'] == 'C')
    assert np.linalg.norm(drawn[2] - z['ring'][2]) < 1e-9      # what is drawn is the snapped outline


def test_stripe_score_prefers_the_spacing_the_paint_shows():
    import cv2 as cv
    run, Placer = _mods()
    s, hg = 2.5, np.array([[4., 0, 40], [0, -4., 200], [0, 0, 1]])       # 4 px per ft: 5 px paint stripes every 10 px
    ring = np.array([[0, 0], [30, 0], [30, 12], [0, 12]], float)
    paint = np.zeros((260, 220), np.uint8); P = lambda x, y: (int(round(4 * x + 40)), int(round(200 - 4 * y)))
    for j in range(13): cv.line(paint, P(j * s, 0), P(j * s, 12), 255, 5)
    pl = Placer(_site(paint)); inside = pl.paint_inside(hg, ring)
    z = dict(id='Z', ring=ring, stripe_dir=np.array([0., 1.]), stripe_origin=np.array([0., 6.]))
    def best(sp, i):
        return max(run.stripe_score(pl, hg, rules.stripes(dict(z, stripe_spacing=sp, stripe_phase=ph)), inside)[i]
                   for ph in np.linspace(0, sp, 40, endpoint=False))
    old_s, old_wide = best(s, 0), best(1.25 * s, 0)            # share of stripe length on paint
    new_s, new_wide = best(s, 2), best(1.25 * s, 2)            # F of that and the share of the paint the stripes explain
    assert old_wide >= old_s - .02                             # the old score cannot tell them apart (or prefers fewer stripes)
    assert new_s > new_wide + .1                               # the new one picks the spacing the paint shows
    # the whole tuner: the trace said 1.25 x the real spacing; the old score kept it, the new one finds the paint's
    zz = rules.build_zone(dict(id='C', type='curb_zone', outline=px(ring), stripe_angle_deg=90, stripe_spacing_px=1.25 * s / .25), {}, FT)
    state = run.State(dict(rows={}, zones=[zz]), hg)
    rep = run.tune_stripes(pl, state, zz)
    assert rep and abs(rep['spacing_ft'] - s) < 1e-6 and rep['recall'] > .9
    zz['stripe_spacing'] = 2 * s                               # re-tuning after a fixer move sweeps around the trace, not the last value
    assert abs(run.tune_stripes(pl, state, zz)['spacing_ft'] - s) < 1e-6


def test_lot_cut_flags_zones_the_lot_outline_cuts():
    run, _ = _mods()
    lot = np.zeros((400, 420), bool); lot[:, :200] = True       # the lot ends at photo x = 200
    assert run.lot_cut(lot, [[10, 10], [60, 10], [60, 60], [10, 60]]) == 0
    assert abs(run.lot_cut(lot, [[150, 10], [250, 10], [250, 60], [150, 60]]) - .5) < .02
    assert run.lot_cut(lot, [[900, 900], [950, 900], [950, 950]]) is None          # out of frame: nothing to say
    inside = rules.build_zone(dict(id='A', type='curb_zone', outline=px([[0, 0], [10, 0], [10, 10], [0, 10]])), {}, FT)      # px 100-180
    cut = rules.build_zone(dict(id='B', type='curb_zone', note='end approximate', outline=px([[6, 15], [18, 15], [18, 25], [6, 25]])), {}, FT)      # px 148-244
    small = rules.build_zone(dict(id='S', type='curb_zone', outline=px([[0, 30], [11, 30], [11, 40], [0, 40]])), {}, FT)      # px 100-188
    state = run.State(dict(rows={}, zones=[inside, cut, small]), HG)
    state.delta['S'] = np.array([[1, 0, 3.], [0, 1, 0], [0, 0, 1.]])              # its group fit pushes it 24 px: 13 of 89 columns past the edge
    assert .1 < run.lot_cut(lot, rules._ft(HG @ state.delta['S'], small['ring'])) < .2
    flagged = run.flag_lot_clips(lot, state)
    assert set(flagged) == {'B'} and abs(cut['lot_clip'] - 45 / 97) < .02
    assert cut['rebuild'] == 'points' and 'lot outline cuts' in cut['rebuild_reason'] and 'approximate' in cut['rebuild_reason']
    assert 'lot_clip' not in small and 'rebuild' not in small and 'rebuild' not in inside     # under 20%: as before
    assert run.zone_report(cut)['lot_clip'] == cut['lot_clip']
    state.delta['B'] = np.array([[1, 0, -10.], [0, 1, 0], [0, 0, 1.]])           # moved back inside: the lot flag goes, the note stays
    run.flag_lot_clips(lot, state)
    assert 'lot_clip' not in cut and cut['rebuild_reason'] == "trace note says 'approximate'"


def test_zone_with_no_matched_point_gets_its_own_local_fit():
    import cv2 as cv
    run, Placer = _mods()
    z = rules.build_zone(dict(id='C', type='curb_zone', outline=px(BOX), stripe_angle_deg=45, stripe_spacing_px=12), {}, FT)
    paint = np.zeros((400, 420), np.uint8); shift = np.array([2., -1.5])          # the painted zone sits 2 ft east, 1.5 ft south
    P = lambda p: (int(round(8 * (p[0] + shift[0]) + 100)), int(round(300 - 8 * (p[1] + shift[1]))))
    for a, b in zip(BOX, BOX[1:] + BOX[:1]): cv.line(paint, P(a), P(b), 255, 3)
    pl = Placer(_site(paint))
    state = run.State(dict(rows={}, zones=[z]), HG)
    far = run.zone_fits(pl, state, np.array([[90., 6.]]), ['pole 66 ft away'])
    assert 'local_fit' in far['C'] and far['C']['local_fit']['applied']
    assert np.linalg.norm(state.delta['C'][:2, 2] - shift) < .51
    assert z['match'] == far['C']
    near = run.zone_fits(pl, run.State(dict(rows={}, zones=[z]), HG), np.array([[50., 6.]]), ['pole 26 ft away'])
    assert near['C'] == dict(anchors=1, names=['pole 26 ft away'])
    m = rules.fit_row(make_row(60, 8), FT); k = m['ka']                          # a wedge tied to a row moves with its row
    w = rules.build_zone(dict(id='W', type='end_triangle', row='R', end='start', outline=px([[10 - k * 18, -18], [10 + k * 18, 18], [10 - k * 18, 18]])), {'R': m}, FT)
    tied = run.zone_fits(pl, run.State(dict(rows={'R': m}, zones=[w]), HG), np.zeros((0, 2)), [])
    assert tied['W']['local_fit']['group'] == 'R' and not tied['W']['local_fit']['applied']
