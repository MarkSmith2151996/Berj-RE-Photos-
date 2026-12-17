"""Synthetic fixtures only. Set TOOLBOX_TEST_GIMP=1 for the real batch test."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from .editor import Editor, replay


class ToolboxTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        y, x = np.indices((56, 68))
        self.pixels = np.stack([55+x*2, 76+y, 60+x+y], axis=-1).astype(np.uint8)
        self.base = self.save('base.png', self.pixels)
        self.recipe = self.root/'edit.jsonl'
        self.editor = Editor(self.base, self.recipe)

    def save(self, name, array):
        path = self.root/name
        Image.fromarray(array).save(path)
        return path

    def call(self, tool, *, must_change=True, **args):
        before, scope = self.editor.render(), self.editor.selection > 0
        row = self.editor.apply(tool, **args)
        after = self.editor.render()
        self.assertTrue(np.array_equal(before[~scope], after[~scope]), tool)
        if must_change:
            self.assertGreater(row['changed'], 0, tool)

    def test_adjustments_stay_inside_feathered_irregular_region(self):
        self.editor.apply('select', polygons=[[(11,13),(36,10),(39,30),(21,21),(14,34)]], grow=2, shrink=1, feather=1.7)
        a = self.editor.selection
        self.assertTrue(np.any((0 < a) & (a < 255)))
        self.assertTrue(np.any(a == 0))
        for kind, params in [('levels', dict(black=10, white=213, gamma=0.9)),
                             ('curves', dict(points=[[0,0],[100,64],[255,255]])),
                             ('hue_saturation', dict(hue=9, saturation=-.4)),
                             ('vibrance', dict(amount=.6)), ('dodge', dict(amount=.5)), ('burn', dict(amount=.4))]:
            self.call('adjust', kind=kind, **params)
        self.assertTrue(np.array_equal(self.editor.render()[a==0], self.pixels[a==0]))

    def test_layers_clones_selectors_and_undo_replay_png(self):
        mask = np.zeros(self.pixels.shape[:2], np.uint8)
        mask[11:29, 8:32] = 255
        src = self.save('donor.png', np.flip(self.pixels, axis=1))
        ref = self.editor.apply('add', path=src, name='reference', reference=True)
        self.assertEqual(ref['changed'], 0)
        self.editor.apply('select', mask=self.save('mask.png', mask), color=dict(space='rgb', low=[81,0,0], high=[200,255,255]))
        self.assertEqual(np.count_nonzero(self.editor.selection), (29-11)*(32-13))
        self.call('clone', offset=[7,3], name='clone')
        self.assertTrue(np.array_equal(self.editor.render()[18,18], self.pixels[21,25]))
        self.call('add', name='patch', path=src)
        self.call('mask', mask=self.save('remove.png', np.zeros_like(mask)))
        self.assertTrue(np.array_equal(self.editor.render()[18,18], self.pixels[21,25]))
        self.editor.apply('undo')
        self.assertTrue(np.array_equal(self.editor.render()[18,18], self.pixels[18,49]))
        self.call('history_brush', source='clone')
        self.call('history_brush', source='reference')
        self.call('patch', offset=[0,0], source='base')
        output = self.root/'original-export.png'
        self.editor.apply('export', output=output)
        copy = self.root/'replay.png'
        rebuilt = replay(self.recipe, copy)
        self.assertEqual(output.read_bytes(), copy.read_bytes())
        self.assertTrue(np.array_equal(rebuilt.render(), self.pixels))

    def test_undo_scope_is_only_the_rolled_back_layer_even_after_reselecting(self):
        self.editor.apply('select', box=[3,7,15,19], feather=1)
        original_selection = self.editor.selection > 0
        self.call('adjust', kind='burn', amount=.7)
        modified = self.editor.render()
        self.editor.apply('select', box=[44,37,51,51])
        row = self.editor.apply('undo')
        final = self.editor.render()
        self.assertGreater(row['changed'], 0)
        np.testing.assert_array_equal(final[~original_selection], modified[~original_selection])
        np.testing.assert_array_equal(final, self.pixels)

    def test_replay_detects_changed_asset_or_selection(self):
        mask = np.zeros(self.pixels.shape[:2], np.uint8)
        mask[5:16,8:22] = 255
        p = self.save('mask.png', mask)
        self.editor.apply('select', mask=p)
        changes = [json.loads(line) for line in self.recipe.read_text().splitlines()]
        changes[-1]['selection_sha256'] = 'bad'
        self.recipe.write_text(''.join(json.dumps(row)+'\n' for row in changes))
        with self.assertRaisesRegex(ValueError, 'recipe mismatch at line 2'):
            replay(self.recipe)
        p.unlink()
        with self.assertRaises(FileNotFoundError):
            replay(self.recipe)

    @unittest.skipUnless(os.environ.get('TOOLBOX_TEST_GIMP') == '1', 'requires GIMP + Resynthesizer')
    def test_real_heal_uses_only_same_surface_and_replays(self):
        rgb = np.full_like(self.pixels, 150)
        rgb[:,33:] = [72,130,185]
        rgb[13:24,12:21] = 0
        # Color threshold uniquely identifies the black hole.
        self.editor = Editor(self.save('hole.png', rgb), self.root/'heal.jsonl')
        self.editor.apply('select', box=[11,12,22,25], color=dict(space='rgb', low=[0,0,0], high=[0,0,0]))
        donor = np.zeros(rgb.shape[:2], np.uint8)
        donor[:,:31] = 255
        p = self.save('surface.png', donor)
        self.call('heal', same_surface=True, surface_mask=p, ring=23, neighbors=16, tries=80)
        np.testing.assert_array_equal(self.editor.render()[13:24,12:21], np.full((11,9,3),150,np.uint8))
        np.testing.assert_array_equal(self.editor.render(), replay(self.editor.recipe).render())


if __name__ == '__main__':
    unittest.main()
