"""Opt-in route, containment, and byte-parity controls with no client data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from . import clear, finish, tool_edits, trash
from .common import dump, write, write_mask
from ..cleanslate.concrete import Stack
from ..toolbox.editor import replay


class ToolboxIntegration(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = np.full((64, 80, 3), (60, 90, 130), np.uint8)
        self.full = np.ones(self.base.shape[:2], bool)

    def test_second_look_off_keeps_legacy_gpt_paste(self):
        case = self.root/'job'
        dump(case/'crop.json', {'xyxy': [0,0,80,64]})
        dump(case/'attempt1/receipt.json', {'accepted': True})
        write_mask(case/'fixed.png', ~self.full)
        write(case/'input.png', self.base)
        write(case/'attempt1/raw.png', self.base + 3)
        run = SimpleNamespace(s=1, options={})
        item = dict(id=1, cls='car', box=[30,20,43,32])
        poly = np.int32([[30,20],[42,20],[42,31],[30,31]])
        m = dict(lot=self.full, edit=self.full, kept_objects=~self.full)
        plates = [self.base.copy(), self.base.copy()]
        for options, plate in zip(({}, {'second_look_tool': 'off'}), plates):
            run.options = options
            with patch.object(clear,'_job',return_value=case), patch.object(clear,'structure_kept',return_value=.1), \
                 patch.object(clear.c,'align',return_value=(self.base + 3,self.full,{'p90':0})), \
                 patch.object(tool_edits,'heal',side_effect=AssertionError('toolbox must not run')):
                out = clear.second_look(run,self.root,self.base,plate,self.full,m,80,[(item,.5,[poly])])
                self.assertTrue(out[0]['applied'])
        np.testing.assert_array_equal(plates[0],plates[1])
        self.assertTrue(np.any(plates[0] != self.base))

    def test_fixture_history_never_restores_car_or_paint_and_replays(self):
        write(self.root/'day.png', self.base)
        stack = Stack(self.root, self.base + 80)
        outline = np.zeros_like(self.full)
        outline[18:32, 30:34] = True
        removed = np.zeros_like(outline); removed[25:] = True
        paint = np.zeros_like(outline); paint[21] = True
        # The old stack stays byte identical if the option is not applied.
        write(self.root/'legacy.png', stack.frame)
        write(self.root/'off.png', stack.frame)
        self.assertEqual((self.root/'legacy.png').read_bytes(), (self.root/'off.png').read_bytes())
        report = tool_edits.restore(SimpleNamespace(base=self.root/'day.png'), self.root, stack,
                                    self.base, outline, removed, paint)
        self.assertGreater(report['removed_overlap_held'],0)
        allowed = outline & ~removed & ~paint
        np.testing.assert_array_equal(stack.frame[allowed],self.base[allowed])
        np.testing.assert_array_equal(stack.frame[~allowed],self.base[~allowed]+80)
        root = self.root/'fixture-toolbox'
        replay(root/'recipe.jsonl', root/'rebuilt.png')
        self.assertEqual((root/'rebuilt.png').read_bytes(), (root/'trial.png').read_bytes())

    def test_trash_off_matches_legacy_copy_and_on_has_a_separate_route(self):
        write(self.root/'picture.png',self.base)
        write(self.root/'zones.png',np.ones_like(self.full,dtype=np.uint8)*2)
        dump(self.root/'targets.json',[dict(id='A01',kind='scrap',box=[15,20,23,26],route='copy')])
        patch_pixels = self.base[20:26,15:23]+1
        outputs = []
        for i, options in enumerate(({}, {'trash_fill':'copy'}, {'trash_fill':'heal'})):
            a = SimpleNamespace(image=self.root/'picture.png',zones=self.root/'zones.png',
                                targets=self.root/'targets.json',out=self.root/f'out{i}',settings=None,
                                protect=None,model=None,vision_limit=1,stage_gate=0,**options)
            with patch.object(trash,'copy_trials',return_value=([(0,patch_pixels,{})],[])) as old, \
                 patch.object(trash.Codex,'vision',return_value=({'accept':True},{})):
                trash.run(a)
            self.assertEqual(old.call_count, int(i < 2))
            outputs.append((a.out/'master.png').read_bytes())
        self.assertEqual(*outputs[:2])
        self.assertEqual(outputs[2], (self.root/'picture.png').read_bytes())

    def test_finish_off_does_not_reencode_or_launch(self):
        path = self.root/'input.png'
        self.assertTrue(cv.imwrite(str(path),self.base,[cv.IMWRITE_PNG_COMPRESSION,0]))
        with patch.object(finish,'Codex',side_effect=AssertionError('cannot launch when off')):
            self.assertEqual(finish.run(SimpleNamespace(finish=False,image=path)),path)
        self.assertFalse((self.root/'09-finish').exists())

    def test_finish_keeps_or_undoes_with_replay_and_grass_clip(self):
        a = SimpleNamespace(run=self.root, image=self.root/'input.png', finish=True, findings=None,
                            model=None, vision_limit=3, timeout=1, sector_size=100, workers=1)
        write(a.image,self.base)
        write(self.root/'01-daylight/daylight.png',self.base)
        grass = np.zeros_like(self.full); grass[10:20,10:20] = True
        locked = np.zeros_like(self.full); locked[14] = True
        row = dict(category='grass', tool='adjust', reason='colour cast',
                   polygon=[[8,8],[24,8],[24,24],[8,24]], settings=dict(kind='vibrance',amount=.3))
        answers = [({'spots':[row,row]}, {}), ({'keep':True}, {}), ({'keep':False}, {})]
        with patch.object(finish,'scope',return_value=(locked,~self.full,~self.full,grass)), \
             patch.object(finish.Codex,'vision',side_effect=answers):
            out = finish.run(a)
        changed = np.any(cv.imread(str(out)) != self.base,axis=2)
        self.assertTrue(changed.any())
        self.assertFalse((changed & ~(grass & ~locked)).any())
        replay(out.parent/'recipe.jsonl',self.root/'rebuilt.png')
        self.assertEqual(out.read_bytes(),(self.root/'rebuilt.png').read_bytes())


if __name__ == '__main__':
    unittest.main()
