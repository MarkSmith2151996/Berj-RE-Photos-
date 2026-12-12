"""Offline whole-object grouping, guarded paste and rollback controls."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ..front.common import dump, image, sha, write, write_mask
from .spotfix import execute, prepare


class SpotFixTests(unittest.TestCase):
    def test_grouping_registration_retry_and_exact_rollback(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            base = np.full((160, 320, 3), 125, np.uint8)
            body = np.zeros(base.shape[:2], np.uint16)
            body[57:83, 40:72] = 1
            body[64:85, 82:104] = 2     # adjoining member must use the same group
            body[67:93, 225:248] = 3   # this group must roll back independently
            body[70:90, 120:145] = 4   # boundary hold; overlaps the envelope but must not move
            shadow = np.zeros_like(body)
            shadow[83:89, 41:77] = 1    # extends the authorization past the body's foot
            base[body > 0] = [19, 29, 200]
            base[shadow > 0] = 40
            photo = p / 'source.png'
            write(photo, base)
            masks, out = p / 'masks', p / 'spots'
            write(masks / 'body_owner.png', body)
            write(masks / 'shadow_owner.png', shadow)
            write_mask(masks / 'scene_protect.png', body < 0)
            write_mask(masks / 'kept_objects.png', body == 4)
            rows = [dict(id=i, decision='remove', route=('clear' if i == 2 else 'spot'), judge_id=f'B{i:03d}',
                         kind='vehicle', box=box) for i, box in enumerate(([40,57,72,83],[82,64,104,85],[225,67,248,93]), 1)]
            dump(masks / 'items.json', rows)
            dump(masks / 'scene_plan.json', dict(target_sha256=sha(photo), findings=[], held=[]))
            plan = prepare(photo, masks, out)
            self.assertEqual([[i['id'] for i in g['items']] for g in plan['groups']], [[1, 2], [3]])

            def gen(job, name, prompt, alternate=None):
                dest = job / name
                donor = image(job / 'input.png')
                # Keep the first frame exactly as-is. On retry only the first group clears.
                if 'G01' in str(job) and name == 'attempt2':
                    colored = donor[:, :, 2] == 200
                    donor[colored | (donor[:, :, 0] == 40)] = 125
                raw = dest / 'raw.png'
                write(raw, donor)
                dump(dest / 'receipt.json', dict(accepted=True, output_sha256=sha(raw)))

            def align(ref, _m, gen):
                return gen, np.ones(ref.shape[:2], bool), {'p90': 1.1}

            with patch('pipeline.v3.slab.spotfix.clear.generate', side_effect=gen) as first, patch(
                    'pipeline.v3.slab.spotfix.c.generate', side_effect=gen) as second, patch(
                    'pipeline.v3.slab.spotfix.c.align', side_effect=align):
                result = execute(photo, out / 'plan.json', out, photo, lambda: 4, lambda _: None)
            self.assertEqual((first.call_count, second.call_count), (2, 2))
            self.assertEqual([g['selected'] for g in result['groups']], ['attempt2', None], result['groups'])
            final = image(out / 'spotfixed.png')
            self.assertTrue(np.all(final[(body == 1) | (body == 2) | (shadow == 1)] == 125))
            self.assertTrue(np.array_equal(final[body >= 3], base[body >= 3]))
            self.assertTrue(np.array_equal(final[(body == 0) & (shadow == 0)], base[(body == 0) & (shadow == 0)]))
