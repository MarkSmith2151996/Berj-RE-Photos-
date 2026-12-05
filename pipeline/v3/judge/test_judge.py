import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from .codex import Codex
from .core import Control, Judge, Round, Sector, labels
from .outline import Outline, stitch


class JudgeTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((48,60,3),100,np.uint8)
        self.one = np.zeros((48,60),np.uint8); self.one[23:]=255
        self.two = np.zeros_like(self.one); self.two[27:]=255
        self.s = Sector('test',(0,0,60,48),'curb',np.ones_like(self.one,bool),np.ones_like(self.one,float))
        self.c = Control(Round(Sector('sentinel',self.s.box,'curb',self.s.focus,self.s.weight),
                               {'anchor':self.one,'planted':self.two}),'planted','anchor')

    def test_blind_vote_control_discard_and_one_redo(self):
        # Read the synthetic display mapping at render time to simulate an independently decoded reply.
        mapping = {}
        from .core import card
        def capture(canvas, case, preset, scale, title, entries):
            mapping[title] = {key:label for label,key,_ in entries}
            return card(canvas,case,preset,scale,title,entries)
        def vote(folder, images, prompt):
            results = {}
            for t,d in mapping.items():
                if 'planted' in d:
                    results[t] = d['planted' if folder.name=='agent-3' else 'anchor']
                else:
                    results[t] = d['fixed'] if folder.parent.name.startswith('redo') else 'none'
            return results, {'exit':0}
        with TemporaryDirectory() as raw, patch('pipeline.v3.judge.core.card',capture):
            path = Path(raw)
            judge = Judge(self.rgb,Outline(),[self.c],vote,path,workers=1)
            retry = lambda cases: [(c,{'fixed':self.two},{'outcome':'ready'}) for c in cases]
            rows, checks, patches = judge.run([self.s],{' fine':self.one,'wide':self.two},' fine',retry)
            r = rows[0]
            self.assertEqual((r['majority'],r['settlement'],r['winner']),('none','redo','fixed'))
            self.assertEqual(r['redo']['discarded_agents'],[3])
            self.assertEqual(sum(c['discard']=='picked planted' for c in checks),2)
            self.assertEqual(json.loads((path/'votes.jsonl').read_text())['winner'],'fixed')
            final,_ = stitch([self.s],patches,rows,self.one)
            np.testing.assert_array_equal(final,self.two)

    def test_agreement_and_durable_budget_cap(self):
        with TemporaryDirectory() as raw:
            path = Path(raw)
            judge = Judge(self.rgb,Outline(),[self.c],lambda *a: self.fail('agreement spent vision'),path)
            rows, _, _ = judge.run([self.s],{'x':self.one,'y':self.one.copy()},'x')
            self.assertEqual(rows[0]['settlement'],'agree')
            self.assertEqual(labels(28)[25:],['Z','AA','AB'])
            self.assertIsNone(Codex(path,vision_limit=1).reserve(path/'first','vision'))
            self.assertEqual(Codex(path,vision_limit=1).reserve(path/'second','vision'),'vision cap reached')


if __name__ == '__main__':
    unittest.main()
