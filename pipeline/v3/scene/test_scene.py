"""Offline coverage for the approval boundary and private replay ledger."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from . import removal_routes, run, validate


def finding(**changes):
    return dict(dict(box=[2, 2, 10, 10], kind='transient item', what='Small movable item', behind='pavement',
                     principle='Temporary and truthful', reason='Nearby surface provides a clean continuation.',
                     level='item', where='lot', priority='low', difficulty='easy', shape='object', outcome='remove',
                     state='observed', previous_ids=[]), **changes)


class SceneTests(unittest.TestCase):
    def test_rejects_unapproved_geometry(self):
        for change in (dict(box=[-1, 0, 8, 8]), dict(shape='surface'), dict(shape='none')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate([finding(**change)], (20, 20), 'A')

    def test_policy_upgrades_only_confirmed_vehicles_and_true_hard_removes(self):
        plan = validate([
            finding(kind='van', shape='none', outcome='flag', difficulty='hard', state='newly visible'),
            finding(kind='van', shape='none', outcome='flag', where='unclear', state='newly visible'),
            finding(kind='truck', shape='none', outcome='leave', where='neighbour property', state='newly visible'),
            finding(difficulty='hard', state='newly visible'),
        ], (20, 20), 'B')
        routed = removal_routes(plan)
        self.assertEqual([(r['outcome'], r.get('route')) for r in routed],
                         [('remove', 'spot'), ('flag', None), ('leave', None), ('remove', 'spot')])
        self.assertEqual(plan[0]['outcome'], 'flag')

    def test_requires_all_prior_rows_and_state(self):
        with self.assertRaisesRegex(ValueError, 'did not reconsider'):
            validate([], (20, 20), 'B', ['A001'])
        with self.assertRaisesRegex(ValueError, 'state and outcome conflict'):
            validate([finding(state='resolved by light', previous_ids=['A001'])], (20, 20), 'B', ['A001'])

    def test_surface_mask_and_unmatched_detector_hold(self):
        import numpy as np
        from ..front.masks import bind_scene

        street = np.zeros((20, 20), bool)
        street[6:, :] = True
        rows = [finding(id='B001', shape='surface', where='public road'),
                finding(id='B002', shape='vehicle'),
                finding(id='B003', box=[4, 7, 8, 9], outcome='flag')]
        found, matched, surface, protected, held = bind_scene(
            {'findings': rows}, [], np.zeros((20, 20, 3), np.uint8), np.zeros_like(street), street)
        self.assertFalse(found or matched)
        self.assertEqual(held[0]['finding'], 'B002')
        self.assertTrue(surface.any())
        self.assertFalse((surface & (~street | protected)).any())

    def test_replay_does_not_duplicate_or_erase_review(self):
        def respond(folder, images, prompt, **options):
            self.assertEqual(options['effort'], 'xhigh')
            self.assertTrue((folder / 'current-01.jpg').is_file())
            (folder / 'answer.txt').write_text(json.dumps({'findings': [finding()]}))
            return dict(exit=0, seconds=1)

        with TemporaryDirectory() as root, patch('pipeline.v3.scene.agent_session', side_effect=respond) as model:
            p = Path(root)
            im = p / 'sample.jpg'
            Image.new('RGB', (300, 200)).save(im)
            entry = run(im, p/'output', catalog_root=p/'catalog')
            seen = p/'catalog'/entry['photo']/'judgments.jsonl'
            row = json.loads(seen.read_text())
            self.assertTrue((p/'catalog'/row['crop']).is_file())
            row['berj_verdict'] = 'reviewed'
            seen.write_text(json.dumps(row)+'\n')
            run(im, p/'output', catalog_root=p/'catalog', allow_launch=False)
            self.assertEqual(json.loads(seen.read_text())['berj_verdict'], 'reviewed')
            self.assertEqual(model.call_count, 1)
            with self.assertRaisesRegex(ValueError, 'request changed'):
                run(im, p/'output', catalog_root=p/'catalog', model='other')

    def test_standalone_daylight_uses_original_comparison_in_one_call(self):
        def respond(folder, images, prompt, **options):
            self.assertEqual([v.name for v in images], ['current.jpg', 'comparison.jpg'])
            self.assertEqual(len(json.loads((folder / 'previous.json').read_text())), 0)
            self.assertIn('no prior ledger', prompt)
            (folder / 'answer.txt').write_text(json.dumps({'findings': [finding(state='newly visible')]}))
            return dict(exit=0, seconds=1)

        with TemporaryDirectory() as root, patch('pipeline.v3.scene.agent_session', side_effect=respond) as model:
            p = Path(root)
            source, light = p/'original.png', p/'daylight.png'
            Image.new('RGB', (300, 200), 'blue').save(source)
            Image.new('RGB', (300, 200), 'orange').save(light)
            row = run(source, p/'output', daylight=light, standalone_b=True, catalog_root=p/'catalog')
            self.assertEqual(row['pass'], 'B')
            self.assertEqual(row['findings'][0]['previous_ids'], [])
            self.assertEqual(model.call_count, 1)
            self.assertGreater(Image.open(p/'output/session/comparison.jpg').getpixel((0,0))[2], 250)
