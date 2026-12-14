import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

from . import trash
from .common import dump, image, load, write


class TrashTests(unittest.TestCase):
    def test_rubber_does_not_transfer_over_joint_or_paint(self):
        original = np.full((80, 120, 3), 148, np.uint8)
        original[38:49, 22:98] = 95
        original[:, 53:57] = 50
        original[:, 68:75] = 220
        donor = np.full_like(original, 160)
        keep = np.zeros(original.shape[:2], bool)
        keep[:, 53:57] = True
        keep[:, 68:75] = True
        allowed = np.ones_like(keep)
        allowed[:, :25] = False
        final, proof = trash.rubber(original, donor, allowed, keep, trash.Settings())
        np.testing.assert_array_equal(final[keep | ~allowed], original[keep | ~allowed])
        self.assertGreater(int(final[43, 80, 0]), 132)
        self.assertEqual(proof['tone_offset'], [-12] * 3)

    @unittest.skipUnless(hasattr(cv, 'xphoto'), 'uses the isolated contrib environment')
    def test_copy_fill_scores_clean_texture_and_rolls_back_after_two_rejections(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            src = np.full((80, 128, 3), (110, 115, 124), np.uint8)
            src[:26] = (205, 205, 205)
            src[28:38, 40:54] = (20, 35, 210)
            src[28:38, 67:81] = (20, 35, 210)
            zones = np.full(src.shape[:2], 2, np.uint8)
            zones[:, :40] = 3
            zones[38:] = 1
            write(p/'src.png', src)
            write(p/'zones.png', zones)
            rows = [dict(id='B01', kind='loose scrap', route='copy', box=[40, 28, 54, 38]),
                    dict(id='B02', kind='other loose scrap', route='hold', box=[67, 28, 81, 38])]
            dump(p/'targets.json', rows)
            args = SimpleNamespace(image=p/'src.png', zones=p/'zones.png', targets=p/'targets.json',
                                   settings=None, protect=None, vision_limit=4, model=None, out=p/'reject')
            with patch.object(trash.Codex, 'vision', return_value=({'accept': False}, {})) as judge:
                trash.run(args)
            np.testing.assert_array_equal(image(args.out/'master.png'), src)
            self.assertIn(judge.call_count, (1, 2))
            args.out = p/'accept'
            with patch.object(trash.Codex, 'vision', return_value=({'accept': True}, {})):
                trash.run(args)
            final = image(args.out/'master.png')
            np.testing.assert_array_equal(final[zones != 2], src[zones != 2])
            np.testing.assert_array_equal(final[28:38, 67:81], src[28:38, 67:81])
            self.assertLess(int(final[32, 47, 2]), 140)
            proof = load(args.out/'trash.json')
            self.assertEqual(len(proof['edits'][0]['ranking']), 12)
            self.assertGreater(proof['changed_by_zone'][1], 0)


if __name__ == '__main__':
    unittest.main()
