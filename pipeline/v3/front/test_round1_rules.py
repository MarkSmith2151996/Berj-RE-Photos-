"""Synthetic checks for the general rules added in RE-082: flat paint vs raised fixtures, the
original-photo sky outline (dusk clouds included), the leftover measure that plans spot repairs on
the judge=0 route, and the condition stage's border lines, pads and covers.

Run with ``PYTHONPATH=. .venv/bin/python -m unittest pipeline.v3.front.test_round1_rules``.
"""
import unittest

import cv2 as cv
import numpy as np

from ...finish_v2 import original_sky
from ..slab.spotfix import leftover_measures
from .clear import border_lines, pad_is_stain, pad_stands_up, pad_to_restore, ring_busy, withdraw
from .masks import flat_strokes, foreign_uprights, post, raised, standing_cores, upright


def pavement(h: int, w: int, level: int = 90, seed: int = 0) -> np.ndarray:
    """Grey asphalt with a little grain."""
    rng = np.random.default_rng(seed)
    grain = rng.normal(0, 2.0, (h, w)).astype(np.float32)
    return np.clip(level + grain, 0, 255)


class RaisedTests(unittest.TestCase):
    def test_flat_stripe_is_not_raised(self):
        level = pavement(80, 120)
        part = np.zeros(level.shape, bool)
        part[38:44, 20:100] = True
        level[part] = 200
        d_l = level - 90
        up, measures = raised(d_l, 10.0, part, 4, ~part)
        self.assertFalse(up, measures)

    def test_block_with_shadow_on_one_side_is_raised(self):
        level = pavement(80, 120)
        part = np.zeros(level.shape, bool)
        part[36:46, 30:90] = True
        level[part] = 170
        level[46:52, 30:90] = 45          # its own shadow along one long side
        d_l = level - 90
        up, measures = raised(d_l, 10.0, part, 5, ~part)
        self.assertTrue(up, measures)
        self.assertGreaterEqual(max(measures['side_dark']), .35)

    def test_no_pavement_around_is_undecided_and_flat(self):
        level = pavement(40, 40)
        part = np.zeros(level.shape, bool)
        part[10:30, 10:30] = True
        up, measures = raised(level - 90, 10.0, part, 3, np.zeros_like(part))
        self.assertFalse(up)
        self.assertTrue(measures['undecided'])


class FlatStrokeTests(unittest.TestCase):
    def setUp(self):
        self.level = pavement(120, 200)
        self.marks = np.zeros(self.level.shape, bool)
        self.depth = np.zeros(self.level.shape, np.float32)
        self.expected = np.full(self.level.shape[0], 2.0, np.float32)    # thin up to half width 5, a stroke up to 10

    def add(self, box, value, half_width):
        x0, y0, x1, y1 = box
        self.marks[y0:y1, x0:x1] = True
        self.level[y0:y1, x0:x1] = value
        self.depth[y0:y1, x0:x1] = half_width

    def test_wide_flat_symbol_is_paint_and_raised_stop_is_kept(self):
        self.add((20, 18, 60, 32), 210, 7.0)      # a stop bar: wider than a line, flat, vivid
        self.add((110, 66, 170, 80), 175, 7.0)     # a wheel stop: as wide, with its own shadow below
        self.level[80:87, 110:170] = 40
        d_l = self.level - 90
        vivid = d_l > 16
        found, rows = flat_strokes(self.marks, self.depth, self.expected, d_l, 10.0, ~self.marks, 4,
                                   largest=5000, vivid=vivid)
        self.assertTrue(found[24, 40])
        self.assertFalse(found[75, 140])
        reasons = sorted(r['reason'] for r in rows)
        self.assertIn('flat', reasons)
        self.assertIn('raised: casts its own shadow', reasons)

    def test_broad_or_dull_marks_are_not_paint(self):
        self.add((10, 10, 120, 60), 210, 20.0)    # far too broad for a stroke: a pad or a walk
        self.add((140, 86, 180, 100), 100, 7.0)   # stroke-wide but barely lighter than the pavement
        d_l = self.level - 90
        found, rows = flat_strokes(self.marks, self.depth, self.expected, d_l, 10.0, ~self.marks, 4,
                                   largest=1e9, vivid=d_l > 16)
        self.assertFalse(found.any())
        self.assertEqual({r['reason'] for r in rows},
                         {'too broad for a painted stroke', 'not vivid like paint (a pad or a patch)'})


class UprightTests(unittest.TestCase):
    def depth(self, piece):
        return float(cv.distanceTransform(piece.astype(np.uint8), cv.DIST_L2, 3).max())

    def test_bollard_top_and_sign_stand_up_while_flat_shapes_do_not(self):
        bollard = np.zeros((60, 60), bool)
        bollard[20:40, 24:38] = True                 # taller than wide, solid
        arrow_head = np.zeros((60, 60), bool)
        cv.fillPoly(arrow_head.view(np.uint8), [np.array([[10, 40], [50, 40], [30, 28]])], 1)   # squashed flat
        self.assertTrue(upright(bollard, self.depth(bollard), 1.6))
        self.assertFalse(upright(arrow_head, self.depth(arrow_head), 1.6))

    def test_post_is_vertical_and_a_line_is_not(self):
        pole = np.zeros((80, 40), bool)
        pole[5:70, 18:22] = True
        stripe = np.zeros((80, 80), bool)
        cv.line(stripe.view(np.uint8), (5, 70), (70, 20), 1, 4)
        self.assertTrue(post(pole, self.depth(pole), 1.6))
        self.assertFalse(post(stripe, self.depth(stripe), 1.6))

    def test_bollard_on_a_line_is_cut_out_of_the_line(self):
        piece = np.zeros((80, 120), bool)
        cv.line(piece.view(np.uint8), (5, 60), (115, 30), 1, 4)
        piece[30:52, 50:64] = True                   # the bollard standing on the line
        depth = cv.distanceTransform(piece.astype(np.uint8), cv.DIST_L2, 3)
        cores = standing_cores(piece, depth, 1.6)
        self.assertTrue(cores[40, 57])
        self.assertFalse(cores[58, 12])

    def test_white_plate_on_blue_hatch_is_foreign(self):
        piece = np.zeros((60, 100), bool)
        chroma = np.zeros((60, 100), np.float32)
        cv.line(piece.view(np.uint8), (5, 50), (95, 10), 1, 4)
        chroma[piece] = 30.0                         # blue paint
        piece[18:32, 44:52] = True                   # a white sign plate over it
        chroma[18:32, 44:52] = 3.0
        found = foreign_uprights(piece, chroma, 4.0, 1.6)
        self.assertTrue(found[25, 48])
        self.assertFalse(found[48, 10])


class OriginalSkyTests(unittest.TestCase):
    def test_tree_keeps_its_shape_where_the_generation_drew_sky(self):
        h, w = 200, 300
        rng = np.random.default_rng(1)
        photo = np.full((h, w, 3), 200, np.uint8)            # a smooth bright (dusk) sky
        photo[120:] = 80                                     # ground
        yy, xx = np.mgrid[:h, :w]
        crown = (xx - 150) ** 2 + (yy - 90) ** 2 < 40 ** 2   # a leafy crown standing into the sky
        leaves = rng.integers(30, 140, (h, w, 1)).astype(np.uint8).repeat(3, 2)
        photo[crown] = leaves[crown]
        told = yy < 120                                      # the generation painted all of it sky
        sky, found = original_sky(photo, told, radius=3)
        self.assertGreater(sky[5:40].mean(), .95, found)
        self.assertLess(sky[crown].mean(), .1, found)
        self.assertFalse(sky[130:].any())

    def test_sky_cut_off_under_a_sign_is_still_sky(self):
        h, w = 200, 300
        photo = np.full((h, w, 3), 200, np.uint8)            # a smooth bright (dusk) sky
        photo[40:70] = 60                                    # a sign board across the whole frame
        photo[70:110, 140:150] = 60                          # its post
        photo[120:] = 80                                     # ground
        told = np.zeros((h, w), bool)
        told[:120] = True
        told[40:70] = False                                  # the generation drew the sign, sky under it
        sky, found = original_sky(photo, told, radius=3)
        self.assertGreater(sky[80:110, 20:120].mean(), .95, found)
        self.assertFalse(sky[40:70].any())
        self.assertLess(sky[75:105, 141:149].mean(), .1, found)


    def test_dusk_cloud_is_sky_and_a_crown_is_not(self):
        h, w = 200, 300
        rng = np.random.default_rng(3)
        photo = np.full((h, w, 3), 200, np.uint8)            # a smooth bright (dusk) sky
        photo[150:] = 80                                     # ground
        yy, xx = np.mgrid[:h, :w]
        cloud = np.zeros((h, w), np.float32)
        cv.ellipse(cloud, (90, 60), (50, 18), 0, 0, 360, 1.0, -1)
        cloud = cv.GaussianBlur(cloud, (0, 0), 6)            # a dark dusk cloud with soft edges
        photo[..., :] = np.clip(photo.astype(np.float32) - 90 * cloud[..., None], 0, 255).astype(np.uint8)
        crown = (xx - 220) ** 2 + (yy - 110) ** 2 < 30 ** 2   # a leafy crown standing into the sky
        crown |= (abs(xx - 220) < 4) & (yy >= 110)            # on its trunk
        leaves = rng.integers(30, 140, (h, w, 1)).astype(np.uint8).repeat(3, 2)
        photo[crown] = leaves[crown]
        wisp = (abs(xx - 200) < 12) & (abs(yy - 25) < 4)      # a ragged dark wisp floating in the sky
        photo[wisp] = leaves[wisp] // 2 + 60
        told = yy < 150                                      # the generation painted all of it sky
        sky, found = original_sky(photo, told, radius=3)
        self.assertGreater(sky[cloud > .8].mean(), .95, found)
        self.assertGreater(found['dusk_cloud_px'], 0, found)
        self.assertGreater(sky[wisp].mean(), .95, found)
        self.assertLess(sky[crown & (yy < 140)].mean(), .1, found)


class LeftoverTests(unittest.TestCase):
    def setUp(self):
        h, w = 160, 220
        self.base = np.full((h, w, 3), 90, np.uint8)
        self.body = np.zeros((h, w), np.uint16)
        self.body[60:90, 80:140] = 1                        # the removed car
        self.shadow = np.zeros((h, w), np.uint16)
        self.shadow[90:96, 80:140] = 1
        self.gaps = np.zeros((h, w), bool)
        self.clean = np.ones((h, w), bool)
        self.clean[50:106, 70:150] = False
        rng = np.random.default_rng(2)
        self.cleared = np.clip(90 + rng.normal(0, 2, (h, w, 1)), 0, 255).astype(np.uint8).repeat(3, 2)

    def measure(self):
        return leftover_measures(self.base, self.cleared, self.body, self.shadow, self.gaps, self.clean, 1, 1.0)[0]

    def test_clean_clear_has_nothing_left(self):
        self.assertLess(self.measure()['left_share'], .02)

    def test_dark_wheels_left_in_the_footprint_count(self):
        for x in (86, 126):
            cv.circle(self.cleared, (x, 88), 6, (25, 25, 25), -1)
        cv.rectangle(self.cleared, (90, 70), (130, 80), (30, 30, 30), -1)
        self.assertGreaterEqual(self.measure()['left_share'], .10)

    def test_untraced_shadow_beside_the_body_counts(self):
        cv.rectangle(self.cleared, (82, 96), (138, 104), (35, 35, 35), -1)   # past the traced shadow
        measured = self.measure()
        self.assertGreater(measured['beside_px'], 0, measured)


class ConditionRuleTests(unittest.TestCase):
    def setUp(self):
        self.h, self.w = 120, 200
        self.base = np.full((self.h, self.w, 3), 90, np.uint8)
        self.edit = np.zeros((self.h, self.w), bool)
        self.edit[50:] = True                                # the lot starts at row 50
        self.envelope = np.zeros((self.h, self.w), bool)

    def test_line_the_outline_runs_along_comes_back_whole(self):
        self.base[44:53, 10:190] = 220                       # a white line, mostly past the outline
        paint = np.zeros_like(self.edit)
        paint[50:53, 60:100] = True                          # the inside fragment the paint mask found
        back = border_lines(self.base, paint, self.edit, self.envelope, 4.0)
        self.assertTrue(back[50:53, 60:100].all())
        self.assertTrue(back[50:53, 45:60].any())            # the line's unmasked inside pixels beside it
        self.assertFalse(back[:50].any())

    def test_stall_line_ending_at_the_outline_stays_wiped(self):
        self.base[40:50, :] = 220                            # a white curb past the outline
        self.base[50:110, 140:147] = 220                     # a stall line running into the lot
        paint = np.zeros_like(self.edit)
        paint[50:110, 140:147] = True
        back = border_lines(self.base, paint, self.edit, self.envelope, 3.0)
        self.assertFalse(back.any())

    def test_pad_comes_back_only_where_it_was_edited(self):
        part = np.zeros_like(self.edit)
        part[40:80, 60:120] = True                           # a pad the outline cuts (rows 40-49 outside)
        lot = self.edit.copy()
        self.envelope[75:80, 115:125] = True                 # a removed car's corner on it
        trimmed = pad_to_restore(part, part, self.edit, lot, self.envelope)
        self.assertIsNotNone(trimmed)
        self.assertFalse(trimmed[:50].any())
        self.assertFalse((trimmed & self.envelope).any())
        self.assertTrue(trimmed[55:70, 65:110].all())
        self.envelope[40:80, 60:90] = True                   # half of it under a removal: left alone
        self.assertIsNone(pad_to_restore(part, part, self.edit, lot, self.envelope))

    def test_cover_among_marks_is_busy(self):
        part = np.zeros_like(self.edit)
        part[60:66, 60:66] = True
        busy = np.zeros_like(self.edit)
        self.assertEqual(ring_busy(part, busy), 0.0)
        busy[:, :63] = True                                  # rails and marks on one side of it
        self.assertGreater(ring_busy(part, busy), .3)

    def test_pad_with_its_own_shadow_stands_up(self):
        rng = np.random.default_rng(3)
        base = np.clip(rng.normal(90, 8, (240, 400, 3)), 0, 255).astype(np.uint8)
        lot = np.ones((240, 400), bool)
        m = dict(lot=lot, envelope=np.zeros_like(lot), paint=np.zeros_like(lot))
        part = np.zeros_like(lot)
        part[100:130, 150:230] = True
        base[part] = 130                                     # a light flat pad: no shadow round it
        up, measures = pad_stands_up(base, m, 1.0, (140, 90, 240, 140), part[90:140, 140:240])
        self.assertFalse(up, measures)
        base[130:140, 150:236] = 30                          # the same light roof casting its shadow below
        m.pop('stands_up')
        up, measures = pad_stands_up(base, m, 1.0, (140, 90, 240, 140), part[90:140, 140:240])
        self.assertTrue(up, measures)

    def test_dark_pad_in_a_removed_cars_reach_is_its_stain(self):
        part = np.zeros_like(self.edit)
        part[60:80, 60:120] = True
        reach = np.zeros_like(self.edit)
        reach[70:120, 100:200] = True                        # a removed car's shadow reach overlaps it
        self.assertTrue(pad_is_stain(dict(polarity=-1), part, reach))
        self.assertFalse(pad_is_stain(dict(polarity=1), part, reach))      # a light pad is concrete
        self.assertFalse(pad_is_stain(dict(polarity=-1), part, np.zeros_like(reach)))

    def test_withdrawn_paste_leaves_the_frame_and_layers_as_before(self):
        import tempfile
        from pathlib import Path
        from ..cleanslate.concrete import Stack
        with tempfile.TemporaryDirectory() as folder:
            stack = Stack(Path(folder), self.base)
            stack.add('First', self.base, np.full((self.h, self.w), 255, np.uint8))
            before = stack.frame.copy()
            there = np.s_[10:60, 20:90]
            saved = stack.frame[there].copy()
            stack.add('Feature', np.full((50, 70, 3), 200, np.uint8), np.full((50, 70), 255, np.uint8), origin=(20, 10))
            self.assertFalse(np.array_equal(stack.frame, before))
            withdraw(stack, there, saved)
            self.assertTrue(np.array_equal(stack.frame, before))
            self.assertEqual([l['name'] for l in stack.layers], ['First'])
            self.assertEqual(len(list((Path(folder) / 'layers').iterdir())), 1)


if __name__ == '__main__':
    unittest.main()
