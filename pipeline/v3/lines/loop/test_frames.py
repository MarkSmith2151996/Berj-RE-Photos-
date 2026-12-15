import unittest

import cv2 as cv
import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from .frames import axes_of, cut, north_up, outline_from_mask, plan_frames, scale_of, target_area


def rect(f):
    return Polygon(f['footprint_ft'])


def rotated(pixel_ft, deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ north_up(pixel_ft)


class FramesTest(unittest.TestCase):
    def test_small_outline_fits_one_frame(self):
        frames = plan_frames(box(0, 0, 100, 60), north_up(.5), (400, 300))
        self.assertEqual(len(frames), 1)
        self.assertTrue(rect(frames[0]).covers(box(0, 0, 100, 60)))

    def test_large_outline_is_covered_with_overlap(self):
        outline = Polygon([(0, 0), (700, 0), (700, 300), (300, 300), (300, 800), (0, 800)])
        frames = plan_frames(outline, north_up(.5), (1000, 600), overlap_ft=20)
        self.assertTrue(unary_union([rect(f) for f in frames]).buffer(1e-6).covers(outline))
        # An L shape must not pay for the empty corner of its bounding box.
        full = plan_frames(box(0, 0, 700, 800), north_up(.5), (1000, 600), overlap_ft=20)
        self.assertLess(len(frames), len(full))

    def test_rotated_frames_follow_the_reference_axes(self):
        axes = rotated(.43, 88.)
        frames = plan_frames(box(0, 0, 250, 600), axes, (1075, 639), overlap_ft=20)
        self.assertTrue(unary_union([rect(f) for f in frames]).buffer(1e-6).covers(box(0, 0, 250, 600)))
        for f in frames:
            self.assertTrue(np.allclose(axes_of(f['to_feet']), axes))
            self.assertAlmostEqual(f['pixel_ft'], .43)
        # A long thin lot along the frame's long side needs a single frame.
        self.assertEqual(len(frames), 2 if 600 > 1075 * .43 else 1)

    def test_covered_area_keeps_an_overlap_strip_and_drops_slivers(self):
        outline = unary_union([box(0, 0, 600, 200), box(900, 0, 905, 5)])
        covered = box(250, -50, 700, 250)
        area = target_area(outline, covered, overlap_ft=30, min_piece_ft2=100)
        self.assertFalse(area.intersects(box(890, -10, 910, 10)))
        frames = plan_frames(area, north_up(.5), (600, 500), overlap_ft=30)
        union = unary_union([rect(f) for f in frames])
        self.assertTrue(union.buffer(1e-6).covers(box(0, 0, 280, 200)))
        self.assertGreaterEqual(union.intersection(covered).intersection(outline).area, 30 * 200 - 1e-6)

    def test_cut_is_exact(self):
        # A source at 0.1 ft/px with a bright dot at a known ground point.
        src = np.zeros((1000, 1200, 3), np.uint8)
        to_feet = np.array([[.1, 0, 10.05], [0, -.1, 99.95], [0, 0, 1]])
        ground = np.array([55.0, 60.0])
        px = np.linalg.solve(to_feet, [*ground, 1])[:2]
        cv.circle(src, tuple(np.round(px).astype(int)), 12, (255, 255, 255), -1)
        for axes in (north_up(.4), rotated(.4, 30.)):
            frame = plan_frames(box(50, 50, 70, 70), axes, (120, 120))[0]
            image, share = cut(src, to_feet, frame)
            self.assertEqual(share, 1.)
            ys, xs = np.nonzero(image[:, :, 0] > 100)
            found = (np.asarray(frame['to_feet']) @ [xs.mean(), ys.mean(), 1])[:2]
            self.assertLess(np.linalg.norm(found - ground), .25)

    def test_axes_of_a_homography(self):
        m = np.array([[.01, .43, 145.], [.43, -.01, -238.], [0, 0, 1.]])
        self.assertTrue(np.allclose(axes_of(m), m[:2, :2]))
        self.assertAlmostEqual(scale_of(axes_of(m)), np.sqrt(abs(np.linalg.det(m[:2, :2]))))

    def test_outline_from_mask(self):
        mask = np.zeros((100, 100), np.uint8); mask[10:50, 20:90] = 1
        poly = outline_from_mask(mask, np.diag([2., 2., 1.]))
        self.assertAlmostEqual(poly.area, 2 * 2 * 39 * 69, delta=1)


if __name__ == '__main__':
    unittest.main()
