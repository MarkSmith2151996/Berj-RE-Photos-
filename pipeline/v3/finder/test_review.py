"""Fast checks for semantic review gating."""
import unittest

from .review import reportable_damage


class ReviewGateTests(unittest.TestCase):
    def test_expected_and_uncertain_are_not_reported(self):
        finding = {'cls': 'lost', 'kind': 'post'}
        self.assertFalse(reportable_damage(finding, 'expected', 'no', 'no'))
        self.assertFalse(reportable_damage(finding, "can't tell", 'no', 'no'))

    def test_left_behind_vehicle_requires_yes(self):
        finding = {'cls': 'left_behind', 'kind': 'vehicle among removed ones'}
        self.assertFalse(reportable_damage(finding, 'damage', 'no', 'no'))
        self.assertTrue(reportable_damage(finding, 'damage', 'yes', 'no'))

    def test_coloured_glow_requires_sign_light_confirmation(self):
        finding = {'cls': 'halo', 'kind': 'coloured glow candidate'}
        self.assertFalse(reportable_damage(finding, 'damage', 'no', 'no'))
        self.assertFalse(reportable_damage(finding, 'damage', 'no', "can't tell"))
        self.assertTrue(reportable_damage(finding, 'damage', 'no', 'yes'))


if __name__ == '__main__':
    unittest.main()
