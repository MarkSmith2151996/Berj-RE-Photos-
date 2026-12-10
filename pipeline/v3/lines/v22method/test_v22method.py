"""Synthetic tests for the v22method tracer pieces (no photo, no model)."""
import numpy as np
import cv2 as cv
import pytest

from pipeline.v3.lines.v22method import geom
from pipeline.v3.lines.v22method.handicap import Group, run_group
from pipeline.v3.lines.v22method.checks import run_checks, self_score
from pipeline.v3.lines.v22method.export import build

FT = .2   # ft per px


def lot(angle=45., pitch_ft=3., swap=False, stall_stripes=False):
    """A row of white stall lines 9 ft apart (vertical, 18 ft long); stall slot 3 is a blue
    accessible stall, slot 4 a blue striped aisle (stripes at `angle`)."""
    rng = np.random.default_rng(0)
    img = np.full((400, 600, 3), 110, np.uint8)
    img = np.clip(img.astype(int) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    xs = [100 + i * 45 for i in range(9)]           # 9 ft = 45 px
    y0, y1 = 100, 190                                 # 18 ft
    lines = []
    for i, x in enumerate(xs):
        col = (200, 90, 40) if i in (3, 4, 5) else (230, 230, 230)
        cv.line(img, (x, y0), (x, y1), col, 2)
        lines.append([[x, y0], [x, y1]])
    aisle = (xs[4], xs[5]) if not swap else (xs[3], xs[4])
    t = np.radians(angle); n = np.array([-np.sin(t), np.cos(t)]); lam = pitch_ft / FT
    yy, xx = np.mgrid[0:400, 0:600]
    proj = xx * n[0] + yy * n[1]
    stripe = (np.abs(((proj - 3.) % lam)) < 1.6)
    box = (xx > aisle[0] + 2) & (xx < aisle[1] - 2) & (yy > y0 + 2) & (yy < y1 - 2)
    img[stripe & box] = (200, 90, 40)
    if stall_stripes:
        other = (xs[3], xs[4]) if not swap else (xs[4], xs[5])
        box2 = (xx > other[0] + 2) & (xx < other[1] - 2) & (yy > y0 + 2) & (yy < y1 - 2)
        t2 = np.radians(angle + 30); n2 = np.array([-np.sin(t2), np.cos(t2)])
        img[(np.abs(((xx * n2[0] + yy * n2[1]) % lam)) < 1.6) & box2] = (200, 90, 40)
    return img, lines, xs, (y0, y1)


def read(xs, y, aisle_slot=4, stall_slot=3):
    def rect(i):
        return [[xs[i], y[0]], [xs[i + 1], y[0]], [xs[i + 1], y[1]], [xs[i], y[1]]]
    return [dict(kind='aisle', polygon=rect(aisle_slot)), dict(kind='stall', polygon=rect(stall_slot))]


def test_frame_from_stall_lines():
    _, lines, xs, _ = lot()
    f = geom.row_frame(lines)
    assert geom.angle_diff(geom.angle_of(f.b), 90.) < 1
    assert abs(f.pitch - 45.) < 1


def test_periodic_fit_recovers_grid():
    rng = np.random.default_rng(1)
    P = rng.uniform(0, 200, (6000, 2))
    t = np.radians(50.); n = np.array([-np.sin(t), np.cos(t)])
    w = (np.cos(2 * np.pi * (P @ n - 4.) / 14.) > .6).astype(float)
    g = geom.periodic_fit(P, w, np.arange(0, 180, 2.), np.geomspace(6, 30, 40))
    assert geom.angle_diff(g['angle_deg'], 50.) < 2
    assert abs(g['pitch_px'] - 14.) < .7
    assert g['coherence'] > .3


def test_handicap_group_reads_structure_and_one_grid():
    img, lines, xs, y = lot(angle=45., pitch_ft=3.)
    lay = dict(rows=[dict(id='R1', stall_lines=lines)])
    spec = dict(row='R1', box=[xs[3] - 20, y[0] - 20, xs[5] + 20, y[1] + 20], read=read(xs, y))
    res = run_group(img, FT, lay, spec, 'H1')
    assert res['ok'] and res['chosen'] == 'read', res
    assert geom.angle_diff(res['grid']['angle_deg'], 45.) < 4, res['grid']
    assert abs(res['grid']['pitch_px'] * FT - 3.) < .3, res['grid']
    stall = geom.poly([p for p in res['parts'] if p['kind'] == 'stall'][0]['polygon'])
    from shapely.geometry import LineString
    assert all(LineString(s).intersection(stall).length < 1 for s in res['stripes'])
    assert len(res['hypotheses']) >= 2


def test_handicap_swapped_read_is_caught():
    img, lines, xs, y = lot(angle=45., pitch_ft=3.)
    lay = dict(rows=[dict(id='R1', stall_lines=lines)])
    spec = dict(row='R1', box=[xs[3] - 20, y[0] - 20, xs[5] + 20, y[1] + 20], read=read(xs, y, aisle_slot=3, stall_slot=4))
    res = run_group(img, FT, lay, spec, 'H1')
    assert res['chosen'] != 'read', res['hypotheses']
    assert any('prefer' in f for f in res['flags'])


def test_stripes_never_along_the_aisle():
    img, lines, xs, y = lot(angle=90., pitch_ft=3.)   # paint 'stripes' parallel to the stall lines
    lay = dict(rows=[dict(id='R1', stall_lines=lines)])
    spec = dict(row='R1', box=[xs[3] - 20, y[0] - 20, xs[5] + 20, y[1] + 20], read=read(xs, y))
    res = run_group(img, FT, lay, spec, 'H1')
    assert geom.angle_diff(res['grid']['angle_deg'], 90.) >= 20


def test_checks_flag_two_systems_and_striped_stall():
    img, lines, xs, y = lot(angle=45., pitch_ft=3.)
    lay = dict(rows=[dict(id='R1', stall_lines=lines)], zones=[], lot_box=[0, 0, 600, 400])
    spec = dict(row='R1', box=[xs[3] - 20, y[0] - 20, xs[5] + 20, y[1] + 20], read=read(xs, y))
    g = run_group(img, FT, lay, spec, 'H1')
    f = run_checks(img, FT, lay, [g])
    assert not [x for x in f if x['check'] in (2, 3, 4)], f
    bad = dict(g, stripes=g['stripes'] + [[[xs[3] + 5, y[0] + 10], [xs[4] - 5, y[0] + 30]]])
    f = run_checks(img, FT, lay, [bad])
    assert any(x['check'] == 3 for x in f)
    s = self_score(img, FT, lay, [g], [0, 0, 600, 400])
    assert 0 < s['on_paint'] <= 1 and 0 < s['explained'] <= 1


def test_erased_zone_is_flagged():
    img, lines, xs, y = lot()
    z = dict(id='Z1', type='end_triangle', outline=[[xs[4], y[0]], [xs[5], y[0]], [xs[5], y[1]]], support=.3, color='yellow')
    prev = dict(layout=dict(rows=[dict(id='R1', stall_lines=lines)], zones=[z]), groups=[])
    now = dict(rows=[dict(id='R1', stall_lines=lines)], zones=[])
    f = run_checks(img, FT, now, [], prev)
    assert any(x['check'] == 1 for x in f)


def test_export_schema():
    img, lines, xs, y = lot()
    lay = dict(rows=[dict(id='R1', kind='single', stall_lines=lines, divider=[lines[0][0], lines[-1][0]])], zones=[], lot_box=[0, 0, 600, 400])
    spec = dict(row='R1', box=[xs[3] - 20, y[0] - 20, xs[5] + 20, y[1] + 20], read=read(xs, y))
    g = run_group(img, FT, lay, spec, 'H1')
    trace, full = build(lay, [g], dict(to_feet=[[FT, 0, 0], [0, -FT, 0], [0, 0, 1]], pixel_ft=FT, size=[600, 400], source='synthetic'))
    aisles = [z for z in trace['zones'] if z['type'] == 'access_aisle']
    assert aisles and all(z['color'] == 'blue' and z['stripe_angle_deg'] is not None for z in aisles)
    assert full['groups'][0]['grid']['pitch_px'] > 0
    assert 'to_feet' in trace['overhead']
    # every aisle/triangle part names the zone exported for it, so readers score it once, through the group
    zone_ids = {z['id'] for z in full['zones'] if z.get('group') == 'H1'}
    linked = {p['zone_id'] for p in full['groups'][0]['parts'] if p['kind'] != 'stall'}
    assert zone_ids and linked == zone_ids
    assert all(p['zone_id'] is None for p in full['groups'][0]['parts'] if p['kind'] == 'stall')
    assert 'zone_id' not in g['parts'][0]   # the tracer's own group is not changed


def _stripe_read(angle, pitch_ft, through=(300., 145.)):
    t = np.radians(angle); d = np.array([np.cos(t), np.sin(t)]); n = np.array([-np.sin(t), np.cos(t)])
    p = np.asarray(through)
    return dict(on=[(p - 20 * d).tolist(), (p + 20 * d).tolist()], next=(p + n * pitch_ft / FT).tolist())


def test_read_stripe_guides_a_clear_fit():
    """Clear stripes at 45 deg, a read 7 deg off: the fit stays near the read and lands on the paint."""
    img, lines, xs, y = lot(angle=45., pitch_ft=3.)
    lay = dict(rows=[dict(id='R1', stall_lines=lines)])
    spec = dict(row='R1', box=[xs[3] - 20, y[0] - 20, xs[5] + 20, y[1] + 20], read=read(xs, y), stripe=_stripe_read(52., 3.3))
    res = run_group(img, FT, lay, spec, 'H1')
    assert geom.angle_diff(res['grid']['angle_deg'], 45.) < 3, res['grid']
    assert res['grid']['source'] == 'fit near the read stripe'


def test_read_stripe_gives_the_grid_when_the_overhead_cannot():
    """No stripes in the pixels (worn / unresolved): the read stripe gives angle and pitch."""
    img, lines, xs, y = lot(angle=45., pitch_ft=3.)
    flat = img.copy()
    x0, x1 = xs[4] + 3, xs[5] - 3
    flat[y[0] + 3:y[1] - 3, x0:x1] = cv.GaussianBlur(img, (0, 0), 6)[y[0] + 3:y[1] - 3, x0:x1]
    lay = dict(rows=[dict(id='R1', stall_lines=lines)])
    spec = dict(row='R1', box=[xs[3] - 20, y[0] - 20, xs[5] + 20, y[1] + 20], read=read(xs, y), stripe=_stripe_read(140., 3.5))
    res = run_group(flat, FT, lay, spec, 'H1')
    g = res['grid']
    assert g['source'].startswith('read stripe'), g
    assert geom.angle_diff(g['angle_deg'], 140.) < .5 and abs(g['pitch_px'] * FT - 3.5) < .05


def test_read_stripe_along_the_aisle_is_ignored():
    img, lines, xs, y = lot(angle=45., pitch_ft=3.)
    lay = dict(rows=[dict(id='R1', stall_lines=lines)])
    spec = dict(row='R1', box=[xs[3] - 20, y[0] - 20, xs[5] + 20, y[1] + 20], read=read(xs, y), stripe=_stripe_read(88., 3.))
    res = run_group(img, FT, lay, spec, 'H1')
    assert res['stripe_read'] is None and any('along the aisle' in f for f in res['flags'])


# ---- RE-060 amendment 2: pieces ported from the v2.2 method's own sources -------------------------
from pipeline.v3.lines.v22method import hatchfit
from pipeline.v3.lines.v22method.sources import Evidence


def _stripes(P, angle, pitch, phase=0., width=None):
    t = np.radians(angle); n = np.array([-np.sin(t), np.cos(t)])
    d = (P @ n - phase) % pitch
    d = np.minimum(d, pitch - d)
    return (d < (width or pitch / 6.)).astype(float)


def test_lsq_fit_shares_one_phase_across_differently_lit_parts():
    """Two disconnected parts, different pavement levels, one grid: the per-part nuisance means
    absorb the lighting and the shared phase is recovered (spec s17.4 / Appendix A)."""
    rng = np.random.default_rng(3)
    A = rng.uniform([0, 0], [80, 120], (4000, 2)); B = rng.uniform([140, 0], [220, 120], (4000, 2))
    P = np.r_[A, B]
    z = _stripes(P, 50., 15., 4.) + np.r_[np.zeros(4000), np.full(4000, 3.)] + rng.normal(0, .2, 8000)
    S = hatchfit.Samples(P, z, groups=np.r_[np.zeros(4000), np.ones(4000)], split=P[:, 0])
    c = hatchfit.search(S, np.arange(0, 180, 2.), np.geomspace(7.5, 25, 36), half_width=1.)
    assert geom.angle_diff(c['angle_deg'], 50.) < 1.5 and abs(c['pitch_px'] - 15.) < .5, c
    assert abs(((c['phase_px'] - 4.) + 7.5) % 15. - 7.5) < 1.5, c
    ok, value, why = hatchfit.rating(c, 1.5)
    assert ok and value > .2, why


def test_narrow_stripe_harmonic_is_not_taken_for_the_repeat():
    """Sharp narrow stripes in the signed B-R residual: the second harmonic is strong, the fitted
    pitch is still the real repeat (half/double alias test)."""
    rng = np.random.default_rng(4)
    P = rng.uniform(0, 200, (8000, 2))
    z = _stripes(P, 45., 16., 2., width=1.4) + rng.normal(0, .1, len(P))
    S = hatchfit.Samples(P, z, split=P[:, 0])
    c = hatchfit.search(S, np.arange(0, 180, 2.), np.geomspace(7.5, 25, 36), half_width=1.)
    assert abs(c['pitch_px'] - 16.) < .6, c


def test_band_halves_and_data_by_half():
    """Band across the row on both sides of the spine, then a striped cap on one side only: the
    per-half profiles see different extents and a per-half data hypothesis is formed."""
    img, lines, xs, y = lot(angle=45., pitch_ft=3.)
    lay = dict(rows=[dict(id='R1', stall_lines=lines)])
    # paint a second striped stretch on the upper half of slot 5 only (a cap on one side)
    t = np.radians(45.); n = np.array([-np.sin(t), np.cos(t)])
    yy, xx = np.mgrid[0:400, 0:600]
    box = (xx > xs[5] + 2) & (xx < xs[6] - 2) & (yy > y[0] + 2) & (yy < (y[0] + y[1]) // 2)
    img[(np.abs(((xx * n[0] + yy * n[1] - 3.) % 15.)) < 1.6) & box] = (200, 90, 40)
    spec = dict(row='R1', box=[xs[3] - 20, y[0] - 20, xs[6] + 20, y[1] + 20], read=read(xs, y))
    g = Group(img, FT, lines, spec['box'], spec['read'])
    b = g.band()
    assert len(b['halves']) == 2 and all(h['samples'] > 0 for h in b['halves'])
    res = run_group(img, FT, lay, spec, 'H1')
    assert res['ok'] and 'halves' in res['band']


def test_stripes_clip_full_width_and_keep_hidden_parts():
    img, lines, xs, y = lot(angle=45., pitch_ft=3.)
    lay = dict(rows=[dict(id='R1', stall_lines=lines)])
    occ = [xs[4] + 10, y[0] + 30, xs[5] - 10, y[0] + 50]
    spec = dict(row='R1', box=[xs[3] - 20, y[0] - 20, xs[5] + 20, y[1] + 20], read=read(xs, y), occluders=[occ])
    res = run_group(img, FT, lay, spec, 'H1')
    recs = res['stripe_records']
    assert recs and {r['visibility'] for r in recs} == {'exposed', 'hidden'}
    aisle = geom.poly([p for p in res['parts'] if p['kind'] == 'aisle'][0]['polygon'])
    from shapely.geometry import LineString
    half = .33 / 2 / FT
    assert all(LineString(r['points']).buffer(half * .95, cap_style='flat').within(aisle.buffer(1e-6)) for r in recs)
    ks = sorted({r['k'] for r in recs})
    assert ks == list(range(ks[0], ks[-1] + 1))


def test_clearer_source_wins_and_is_recorded():
    """The overhead blurs the hatch; a sharper source (2x finer, same ground) shows it: the group's
    grid comes from that source, and the table records both."""
    img, lines, xs, y = lot(angle=45., pitch_ft=3.)
    blurred = img.copy()
    x0, x1 = xs[4] + 3, xs[5] - 3
    blurred[y[0] + 3:y[1] - 3, x0:x1] = cv.GaussianBlur(img, (0, 0), 6)[y[0] + 3:y[1] - 3, x0:x1]
    noise = np.random.default_rng(6).normal(0, 4, blurred.shape)        # an aerial's own grain after the blur
    blurred = np.clip(blurred.astype(int) + noise, 0, 255).astype(np.uint8)
    sharp = cv.resize(img, None, fx=2, fy=2, interpolation=cv.INTER_NEAREST)

    def provider(cx0, cy0, cx1, cy1):
        return [Evidence('google', np.ascontiguousarray(sharp[2 * cy0:2 * cy1, 2 * cx0:2 * cx1]),
                         np.ones((2 * (cy1 - cy0), 2 * (cx1 - cx0)), bool), 2, cx0, cy0, {})], {}
    lay = dict(rows=[dict(id='R1', stall_lines=lines)])
    spec = dict(row='R1', box=[xs[3] - 20, y[0] - 20, xs[5] + 20, y[1] + 20], read=read(xs, y))
    res = run_group(blurred, FT, lay, spec, 'H1', sources=provider)
    assert res['evidence']['chosen'] == 'google', res['evidence']['table']
    assert {r['source'] for r in res['evidence']['table']} == {'overhead', 'google'}
    assert geom.angle_diff(res['grid']['angle_deg'], 45.) < 3 and abs(res['grid']['pitch_px'] * FT - 3.) < .3, res['grid']


def test_google_registration_moves_capture_onto_overhead(tmp_path):
    """A Google capture georeferenced 2.5 ft off: register() measures the offset and the sampled
    patch lands on the overhead's own lines (sign of the correction)."""
    from pipeline.v3.lines.v22method import sources
    rng = np.random.default_rng(5)
    over = np.full((300, 300, 3), 100, np.uint8)
    for x in np.cumsum(rng.integers(18, 40, 12)):          # irregular marks: one clear best offset
        cv.line(over, (int(x), 10), (int(x) + 30, 290), (235, 235, 235), 2)
    cv.line(over, (10, 200), (290, 170), (235, 235, 235), 2)
    over = np.clip(over.astype(int) + rng.normal(0, 3, over.shape), 0, 255).astype(np.uint8)
    meta = dict(to_feet=[[.2, 0, -30.], [0, -.2, 30.], [0, 0, 1]], pixel_ft=.2)
    # Google at 0.1 ft/px whose georeference is 2.5 ft east of the truth: content sits 2.5 ft west
    g = cv.resize(over, None, fx=2, fy=2, interpolation=cv.INTER_LINEAR)
    true_origin = (-30., 30.)
    ref = dict(ft=.1, origin=[true_origin[0] + 2.5, true_origin[1]], covers=[0, 0, 300, 300])
    dx, dy, r = sources.register(g, ref, meta, over)
    assert r > .05 and abs(dx * .2 - (-2.5)) < .3 and abs(dy) * .2 < .3, (dx, dy, r)
    patch, ok = sources._sample(g, ref, meta, 50, 50, 100, 100, 2, (dx, dy))
    a = cv.cvtColor(cv.resize(patch, (100, 100), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY).astype(float)
    b = cv.cvtColor(over[50:150, 50:150], cv.COLOR_BGR2GRAY).astype(float)
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > .8
