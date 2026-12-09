"""Synthetic checks for the clean-slab tool. No client photo is used: every scene is drawn here.

Run from the repository root: python -m pytest pipeline/v3/slab/test_slab.py
"""
import cv2 as cv
import numpy as np

from pipeline.v3.slab import common as c, compose, condition, review, sweep
from pipeline.v3.slab.common import CODE


def pavement(h, w, seed=0):
    rng = np.random.default_rng(seed)
    grain = cv.GaussianBlur(rng.normal(0, 9, (h, w)).astype(np.float32), (0, 0), 1.1)
    tone = 128 + grain + cv.GaussianBlur(rng.normal(0, 30, (h, w)).astype(np.float32), (0, 0), 40)
    return c.u8(np.dstack((tone, tone + 1, tone + 2)))


def test_lengths_follow_image_width():
    assert c.Units(5280).pm(1) == 5 and c.Units(2640).pm(1) == 3
    assert abs(c.Units(5280).pm(18) - 2 * c.Units(2640).pm(18)) <= 1     # same length on the ground, to the rounding
    assert c.Units(5280, scale=2).pm(10) == c.Units(10560).pm(10)
    assert c.Units(1000).area(4) == 4


def test_layers_and_psd_recompose_exactly(tmp_path):
    rng = np.random.default_rng(1)
    base = pavement(120, 160)
    c.write(tmp_path / 'base.png', base)
    stack = compose.Stack(base, tmp_path, stage='clear')
    for name in ('Cleared plate', 'Kept fixtures'):
        rgb = rng.integers(0, 256, base.shape, dtype=np.uint8)
        alpha = np.zeros(base.shape[:2], np.uint8)
        alpha[20:90, 30:140] = rng.integers(0, 256, (70, 110), dtype=np.uint8)   # partial opacity on purpose
        stack.add(name, rgb, alpha)
    stack.save('clear')
    c.write(tmp_path / 'slab.png', stack.frame)
    assert np.array_equal(compose.restack(base, tmp_path), stack.frame)
    proof = compose.write_psd(tmp_path / 'base.png', tmp_path, tmp_path / 'slab.png')
    assert proof['recompose_pixel_differences'] == 0
    assert proof['layers'] == ['Daylight base', 'Cleared plate', 'Kept fixtures']


def test_reviewer_reply_is_parsed_and_clipped():
    text = 'Here you go:\n{"defects": [{"kind": "paint_left", "box": [10, 20, 2000, 60], "note": "white line"},' \
           ' {"kind": "odd", "box": [5, 5, 9, 9]}, {"kind": "blur", "box": "nope"}], "clean": false}'
    rows = review.parse(text, 1024, 768)
    assert [r['kind'] for r in rows] == ['paint_left', 'smear_or_seam']
    assert rows[0]['box'] == [10, 20, 1024, 60]
    assert review.parse('no json here', 10, 10) is None


def test_planted_control_must_be_pointed_at():
    units = c.Units(5280)
    planted = [400, 300, 520, 360]
    assert review.matches([410, 305, 500, 350], planted, units)          # on it
    assert review.matches([380, 280, 560, 380], planted, units)          # a looser box around it
    assert not review.matches([20, 20, 120, 90], planted, units)         # somewhere else
    assert not review.matches([0, 0, 1024, 40], planted, units)          # a strip along the top


def test_every_control_kind_changes_the_crop_inside_its_box():
    units = c.Units(5280)
    rng = np.random.default_rng(3)
    slab = pavement(768, 1024, 2)
    daylight = slab.copy()
    cm = np.full((768, 1024), CODE['pavement'], np.uint8)
    cv.line(daylight, (200, 500), (520, 470), (235, 235, 235), 6)          # an old stripe the slab no longer has
    line = np.zeros((768, 1024), np.uint8)
    cv.line(line, (200, 500), (520, 470), 255, 6)
    cm[line > 0] = CODE['paint']
    cv.circle(slab, (700, 300), 16, (60, 60, 60), -1)                       # a cover, present in both
    cv.circle(daylight, (700, 300), 16, (60, 60, 60), -1)
    cover = np.zeros((768, 1024), np.uint8)
    cv.circle(cover, (700, 300), 16, 255, -1)
    cm[cover > 0] = CODE['ground_fixture']
    avoid = np.zeros(cm.shape, bool)
    for kind in review.PLANTS:
        out, box, what = review.plant(kind, slab, daylight, cm, avoid, units, rng, lines=line > 0)
        changed = np.any(out != slab, axis=2)
        assert changed.any(), kind
        x0, y0, x1, y1 = box
        pad = units.pm(4)
        outside = changed.copy()
        outside[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = False
        assert not outside.any(), kind
    gone, _, _ = review.plant('deleted_ground_fixture', slab, daylight, cm, avoid, units, rng)
    assert gone[300, 700].mean() > 100                                    # the dark cover is covered with pavement


def test_regions_cover_the_lot_and_carry_focus_boxes():
    lot = np.zeros((2000, 3000), bool)
    lot[300:1700, 200:2800] = True
    cm = np.where(lot, CODE['pavement'], CODE['outside']).astype(np.uint8)
    regs = review.regions(lot, cm, [('lamp', [1400, 900, 1500, 1100]), ('corner', [150, 250, 400, 500])])
    covered = np.zeros_like(lot)
    for r in regs:
        x0, y0, x1, y1 = r['box']
        assert (x1 - x0, y1 - y0) == review.REGION_PX
        covered[y0:y1, x0:x1] = True
    assert not (lot & ~covered).any()
    names = [f['name'] for r in regs for f in r['focus']]
    assert sorted(names) == ['corner', 'lamp']
    assert regs[0]['focus']                                               # focus regions are reviewed first


def test_findings_turn_into_stage_adjustments():
    units = c.Units(5280)
    shape = (1000, 1400)
    facts = dict(lot=np.ones(shape, bool), sweep_changed=np.zeros(shape, bool), structure_gone=np.zeros(shape, bool))
    facts['lot'][:, 1200:] = False
    facts['sweep_changed'][100:160, 100:160] = True
    facts['structure_gone'][110:150, 110:150] = True                       # a pole the sweep erased
    facts['structure_gone'][600:700, 600:700] = True                       # a corral the clear dropped
    adj = dict(spots=[], force=[], drop=[], keep=[], protect=[])
    found = [dict(kind='paint_left', box=[300, 300, 340, 320]),
             dict(kind='damaged_fixture', box=[100, 100, 160, 160], note='pole cut'),        # the sweep did it
             dict(kind='damaged_fixture', box=[600, 600, 700, 700], note='cart corral'),     # the clear did it
             dict(kind='damaged_fixture', box=[800, 100, 840, 140], note='nothing there'),
             dict(kind='blur', box=[400, 700, 500, 760]),
             dict(kind='vehicle_ghost', box=[1250, 100, 1390, 200])]                        # outside the lot
    stages, log = review.adjust(found, adj, facts, units, spots_room=3)
    assert stages == ['tiles', 'plate', 'condition', 'sweep', 'compose']
    assert len(adj['drop']) == 1 and len(adj['force']) == 1 and len(adj['protect']) == 1
    assert [s['keep'] for s in adj['spots']] == ['cart corral']
    actions = [row['action'] for row in log]
    assert any(x.startswith('no stage change') for x in actions) and any(x.startswith('recorded') for x in actions)
    assert any(x.startswith('ignored') for x in actions) and actions[-1].startswith('clear: spot tile')
    again, _ = review.adjust(found[:1], adj, facts, units, spots_room=3)
    assert again == []                                                    # the same finding twice changes nothing
    wide, wide_log = review.adjust([dict(kind='vehicle_ghost', box=[100, 300, 700, 800])], adj, facts, units, spots_room=0)
    assert wide == [] and wide_log[0]['action'].startswith('recorded')    # an area, not a mark
    only_sweep, _ = review.adjust([dict(kind='invented_crack', box=[50, 800, 90, 840])], adj, facts, units, spots_room=0)
    assert only_sweep == ['sweep', 'compose']
    # A removal cut off by the edge of the reviewed crop is not acted on (half a lamp head reads as a bumper).
    edge, edge_log = review.adjust([dict(kind='vehicle_ghost', box=[200, 500, 240, 540], region_box=[200, 300, 1000, 900])],
                                   adj, facts, units, spots_room=0)
    assert edge == [] and 'cut off' in edge_log[0]['action']
    # The operator says a fixture stands where a reviewer asked for a removal: the removal is withdrawn.
    before = len(adj['drop'])
    stages, op_log = review.adjust([dict(kind='damaged_fixture', box=[290, 290, 350, 330], source='operator', note='lamp head')],
                                   adj, facts, units, spots_room=0)
    assert stages[0] == 'plate' and len(adj['drop']) == before - 1 and op_log[0]['reviewer_boxes_withdrawn'] == 2
    assert any(o['source'] == 'operator' for o in adj['protect'])


def test_sweep_repair_removes_a_leftover_stripe_and_leaves_the_rest():
    units = c.Units(5280)
    clean = pavement(500, 700, 5)
    im = clean.copy()
    stripe = np.zeros(im.shape[:2], np.uint8)
    cv.line(stripe, (150, 250), (420, 240), 255, 5)
    target = stripe > 0
    im[target] = (228, 228, 228)
    allowed = np.ones(target.shape, bool)
    out, opacity, ledger = sweep.repair(im, target, allowed, c.dilate(target, units.pm(1.2)), units)
    assert all(row['donor_shift'] is not None for row in ledger)
    before = np.abs(im.astype(int) - clean.astype(int))[target].mean()
    after = np.abs(out.astype(int) - clean.astype(int))[target].mean()
    assert after < .35 * before
    untouched = ~c.dilate(target, units.pm(1.2))
    assert np.array_equal(out[untouched], im[untouched])


def test_review_restore_brings_back_a_stain_but_never_a_light_line():
    units = c.Units(5280)
    plate = pavement(160, 240, seed=3)
    photo = plate.copy()
    cv.ellipse(photo, (70, 80), (22, 12), 0, 0, 360, (70, 70, 72), -1)         # a dark stain the plate lost
    cv.line(photo, (130, 30), (210, 130), (235, 235, 235), 5)                   # a paint line the map missed
    cm = np.full(plate.shape[:2], CODE['pavement'], np.uint8)
    (rgb, alpha), ledger = condition.box_layer(photo, plate, cm, [dict(box=[20, 20, 225, 140], note='stain gone')], units)
    line = np.zeros(plate.shape[:2], np.uint8)
    cv.line(line, (130, 30), (210, 130), 255, 5)
    stain = np.zeros(plate.shape[:2], np.uint8)
    cv.ellipse(stain, (70, 80), (16, 7), 0, 0, 360, 255, -1)
    assert alpha[stain > 0].min() > 0                                           # the stain comes back
    assert alpha[line > 0].max() == 0                                           # the line does not
    assert ledger[0]['lighter_or_tinted_pixels_left_out'] > 0


def test_operator_leftover_withdraws_reviewer_restores():
    units = c.Units(5280)
    lot = np.ones((600, 800), bool)
    facts = dict(lot=lot, swept=np.zeros_like(lot), structure_gone=np.zeros_like(lot), kept_evidence=np.zeros_like(lot))
    adj = dict(spots=[], force=[], drop=[], keep=[dict(box=[210, 205, 280, 240], kind='missing_condition')],
               protect=[dict(box=[210, 205, 280, 240], kind='missing_condition'), dict(box=[600, 400, 660, 450], kind='missing_condition')])
    found = [dict(kind='paint_left', box=[200, 200, 300, 250], note='hatch', source='operator')]
    stages, log = review.adjust(found, adj, facts, units, 0)[:2]
    assert adj['keep'] == [] and [o['box'] for o in adj['protect']] == [[600, 400, 660, 450]]
    assert adj['drop'][0]['source'] == 'operator' and 'plate' in stages


def test_operator_fixture_in_front_is_kept_and_reviewer_removals_withdrawn():
    units = c.Units(5280)
    lot = np.ones((600, 800), bool)
    facts = dict(lot=lot, swept=np.zeros_like(lot), structure_gone=np.zeros_like(lot), kept_evidence=np.zeros_like(lot))
    adj = dict(spots=[], force=[dict(box=[212, 210, 236, 280], kind='paint_left')], drop=[dict(box=[212, 210, 236, 280], kind='paint_left')],
               keep=[], protect=[])
    found = [dict(kind='fixture_in_front', box=[210, 200, 240, 290], note='leaning sign post', source='operator')]
    stages, log = review.adjust(found, adj, facts, units, 3)[:2]
    assert adj['drop'] == [] and adj['force'] == [] and adj['spots'] == []
    assert [r['kind'] for r in review.fixtures_in_front(adj)] == ['fixture_in_front'] and 'plate' in stages
    # The same kind from a reviewer changes nothing.
    adj2 = dict(spots=[], force=[], drop=[], keep=[], protect=[])
    stages2, _ = review.adjust([dict(kind='fixture_in_front', box=[210, 200, 240, 290], note='x')], adj2, facts, units, 3)[:2]
    assert stages2 == [] and adj2['protect'] == []
    # The fixture layer uses the photo's pixels in the operator's box even where the surroundings were removed.
    cm = np.full((60, 80), c.CODE['vehicle'], np.uint8)
    cm[10:50, 38:42] = c.CODE['fixture']
    base = np.zeros((60, 80, 3), np.uint8)
    assert condition.fixture_layer(base, cm, units)[1][30, 40] == 0
    sure = np.zeros(cm.shape, bool)
    sure[5:55, 30:50] = True
    assert condition.fixture_layer(base, cm, units, sure)[1][30, 40] == 255

