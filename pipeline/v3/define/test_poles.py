import unittest

import numpy as np

from .poles import accept_part, fit, point_part


class PoleTest(unittest.TestCase):
    def setUp(self):
        y, x = np.ogrid[:100, :72]
        self.rod = (y >= 9) & (y < 91) & (abs(x - (26 + y * .09)) < 3)
        self.photo = np.full((100, 72, 3), 185, np.uint8)
        self.photo[42:62, 12:60] = 224
        self.photo[self.rod] = 30
        self.seed = self.rod.copy()
        self.seed[43:61] = False
        self.seed[:14] = False
        self.prior = self.rod.copy()
        self.prior[45:51, 30:58] = True
        self.bodies = np.zeros_like(self.rod)
        self.bodies[42:62, 12:60] = True

    def test_leaning_shaft_keeps_occluded_span_but_not_side_blob(self):
        t = fit(self.photo, self.seed, self.prior, self.bodies)
        self.assertGreater((t.mask & self.rod).sum() / self.rod.sum(), .90)
        self.assertTrue(t.mask[51, 31])
        self.assertTrue(t.mask[10, 27])
        self.assertFalse(t.mask[:, 40:].any())
        self.assertIn('wide_support', t.unsure)

    def test_no_edges_never_gets_confident(self):
        t = fit(np.full_like(self.photo, 120), self.seed, self.prior, self.bodies)
        self.assertEqual(t.confidence, 0)
        self.assertIn('weak_edges', t.unsure)

    def test_addition_must_be_bounded_connected_and_clear(self):
        proposal, body, paint = (np.zeros_like(self.rod) for _ in range(3))
        proposal[9:13, 19:35] = True
        proposal[10:12, 50:54] = True
        body[9:11, 19:26] = True
        paint[9:11, 32:35] = True
        part = accept_part(proposal, self.rod, body, paint, 100)
        self.assertTrue(part[11, 23])
        self.assertFalse((part & (body | paint | self.rod)).any())
        self.assertFalse(part[:, 48:].any())
        self.assertFalse(accept_part(proposal, self.rod, body, paint, 5).any())

    def test_point_outline_requires_local_edge_evidence(self):
        pic = np.zeros((44, 40, 3), np.uint8)
        pic[9:27, 12:31] = 255
        points = [[12, 9], [30, 9], [30, 26], [12, 26]]
        self.assertTrue(point_part(pic, points)[17, 20])
        self.assertFalse(point_part(pic * 0, points).any())
        self.assertFalse(point_part(pic, [[-1, 0], *points]).any())
