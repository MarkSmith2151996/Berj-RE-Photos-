"""Fast synthetic checks for the coloured-glow radial profile."""
import unittest

from .halo import chromatic_fade


class ChromaticFadeTests(unittest.TestCase):
    def test_added_colour_fades_outward(self):
        self.assertTrue(chromatic_fade([0.0, 0.18, 0.06, 0.0], 0.03))

    def test_uniform_red_relighting_is_not_glow(self):
        self.assertFalse(chromatic_fade([0.2, 0.2, 0.2, 0.0], 0.03))

    def test_nonzero_far_shift_is_removed(self):
        self.assertFalse(chromatic_fade([0.2, 0.15, 0.1, 0.12], 0.03))


if __name__ == '__main__':
    unittest.main()
