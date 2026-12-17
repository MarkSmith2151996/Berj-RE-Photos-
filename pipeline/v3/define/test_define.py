import unittest

import cv2 as cv
import numpy as np

from . import METHODS, grow_body, outline


class OutlineTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((100, 112, 3), 180, np.uint8)
        self.reference = np.zeros((100, 112), np.uint8)
        cv.ellipse(self.reference, (55, 48), (7, 28), 0, 0, 360, 1, -1)
        self.image[self.reference != 0] = (35, 50, 65)
        self.box = (40, 16, 71, 81)
        self.body = np.zeros(self.reference.shape, np.uint8)

    def test_color_separation_and_repeatability(self):
        want = self.reference[16:81, 40:71] != 0
        for method in METHODS:
            with self.subTest(method=method):
                result = outline(self.box, self.image, self.body, method=method)
                self.assertGreater((result.mask & want).sum() / (result.mask | want).sum(), .85)
                self.assertGreater(result.confidence, .6)
                np.testing.assert_array_equal(outline(self.box, self.image, self.body, method=method).mask,
                                              result.mask)

    def test_body_and_native_margin_are_never_copied(self):
        self.body[43:55, 48:64] = 255
        forbidden = grow_body(self.body)[16:81, 40:71]
        for method in METHODS:
            with self.subTest(method=method):
                open_result = outline(self.box, self.image, self.body*0, method=method)
                result = outline(self.box, self.image, self.body, method=method)
                self.assertTrue(result.mask.any())
                self.assertFalse((result.mask & forbidden).any())
                self.assertGreater(result.removed_body_px, 0)
                self.assertGreater(result.removed_margin_px, 0)
                self.assertEqual(int(open_result.mask.sum() - result.mask.sum()),
                                 result.removed_body_px + result.removed_margin_px)

    def test_margin_includes_body_outside_box(self):
        self.body[29, 55] = 1
        self.assertTrue(grow_body(self.body)[32, 55])
        self.assertFalse(grow_body(self.body)[32, 56])
        result = outline((47, 30, 64, 80), self.image, self.body)
        self.assertEqual(result.removed_body_px, 0)
        self.assertFalse(result.mask[2, 8])

    def test_clipping_and_invalid_input(self):
        result = outline((-4, -4, 10, 10), self.image, self.body)
        self.assertEqual(result.box, (0, 0, 10, 10))
        self.assertEqual(result.mask.shape, (10, 10))
        with self.assertRaisesRegex(ValueError, 'match'):
            outline(self.box, self.image, self.body[:1])
        with self.assertRaisesRegex(ValueError, 'no visible area'):
            outline((0, 0, 0, 5), self.image, self.body)

    def test_blank_and_fully_occluded(self):
        for method in METHODS:
            blank = outline(self.box, np.full_like(self.image, 128), self.body, method=method)
            self.assertFalse(blank.mask.any())
            self.assertEqual(blank.confidence, 0)
            covered = outline(self.box, self.image, np.ones_like(self.body), method=method)
            self.assertFalse(covered.mask.any())
            self.assertEqual(covered.confidence, 0)


if __name__ == '__main__':
    unittest.main()
