"""The checking tools must catch what they are for: .venv/bin/python -m unittest sealed.proof.test_checks"""
import importlib.util
from importlib.machinery import SourceFileLoader
import io
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def tool(name: str, path: Path):
    loader = SourceFileLoader(name, str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
    loader.exec_module(module)
    return module


sys.dont_write_bytecode = True
check = tool('kit_check', ROOT / 'kit_src/check')


class Checks(unittest.TestCase):
    def setUp(self):
        self.t = Path(tempfile.mkdtemp())
        check.JOB = self.t
        rng = np.random.default_rng(1)
        h, w = 700, 1000
        ground = np.clip(80 + rng.normal(0, 5, (h, w)), 0, 255)
        lot = np.repeat(ground[..., None], 3, 2)
        self.lines = np.zeros((h, w), bool)
        for x in range(60, 960, 90):
            self.lines[200:330, x:x + 4] = True
        night = lot.copy()
        night[self.lines] = (150, 130, 60)
        self.cars = np.zeros((h, w), bool)
        for i in range(8):
            x = 78 + 90 * i
            night[220:320, x:x + 54] = (40, 40, 90)
            night[240:262, x + 6:x + 48] = (15, 15, 20)
            night[285:300, x + 6:x + 48] = (130, 130, 140)
            self.cars[212:328, x - 8:x + 62] = True
        self.night = night.astype(np.uint8)
        day = lambda im: np.clip(im.astype(float) * [1.7, 1.75, 1.8] + 20, 0, 255).astype(np.uint8)
        self.clean = day(lot)
        self.car_day = day(night)
        self.put('original.png', self.night)
        self.put('clean.png', self.clean)
        self.put('cars.png', self.cars)

    def put(self, name, a):
        Image.fromarray((a.astype(np.uint8) * 255) if a.dtype == bool else a).save(self.t / name)
        return self.t / name

    def run_it(self, *args):
        out = io.StringIO()
        old, sys.argv = sys.argv, ['check', *map(str, args)]
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                try:
                    code = check.main()
                except SystemExit as e:
                    code = e.code if isinstance(e.code, int) else 1
                    out.write(str(e.code))
        finally:
            sys.argv = old
        return code, out.getvalue()

    def test_one_car_of_eight_that_came_back(self):
        self.assertEqual(self.run_it('removed', 'cars', 'cars.png', 'clean.png')[0], 0)
        self.assertEqual(self.run_it('returned', 'clean.png')[0], 0)
        back = self.clean.copy()
        back[212:328, 70:142] = self.car_day[212:328, 70:142]
        self.put('back.png', back)
        code, text = self.run_it('returned', 'back.png')
        self.assertEqual(code, 1, text)
        self.assertEqual(text.count('likeness'), 1, text)

    def test_not_listed_while_still_there(self):
        self.put('still.png', self.car_day)
        self.assertEqual(self.run_it('removed', 'cars', 'cars.png', 'still.png')[0], 1)

    def test_false_alarm_can_be_settled(self):
        self.run_it('removed', 'cars', 'cars.png', 'clean.png')
        back = self.clean.copy()
        back[212:328, 70:142] = self.car_day[212:328, 70:142]
        self.put('back.png', back)
        self.assertEqual(self.run_it('settle', 'cars', '100,250', 'only the repainted lines')[0], 0)
        code, text = self.run_it('returned', 'back.png')
        self.assertEqual(code, 0, text)
        self.assertIn('Settled earlier', text)

    def test_cut_out_mask_counts_only_what_shows(self):
        rgba = np.full((*self.cars.shape, 4), 255, np.uint8)
        rgba[..., 3] = 0
        rgba[212:328, 70:142, 3] = 255
        Image.fromarray(rgba).save(self.t / 'cut.png')
        self.put('day.png', self.car_day)
        self.assertEqual(self.run_it('outside', 'clean.png', 'day.png', 'cut.png')[0], 1)
        self.assertEqual(self.run_it('outside', 'clean.png', 'clean.png', 'cut.png')[0], 0)

    def ready(self):
        self.run_it('tiles')
        self.run_it('mark', 'all', 'all', 'fine')
        self.run_it('save', 'clean.png', 'one', '--accept')
        self.put('final.png', self.clean)
        Image.fromarray(self.clean).save(self.t / 'final.jpg', quality=95)
        (self.t / 'replay.sh').write_text('cp clean.png "$1"\n')
        for n in ('changes.md', 'inferred.md', 'unresolved.md'):
            (self.t / n).write_text('none')

    def test_finish_accepts_a_good_job_and_keeps_the_replay_result(self):
        self.ready()
        code, text = self.run_it('finish')
        self.assertEqual(code, 0, text)
        self.assertEqual(self.run_it('finish', '--no-replay')[0], 0)
        self.assertEqual(json.loads((self.t / 'handover.json').read_text())['replay'], 'the same picture')
        (self.t / 'replay.sh').write_text('exit 0\n')
        self.run_it('finish')
        self.run_it('finish', '--no-replay')
        self.assertIn('NOT the same', json.loads((self.t / 'handover.json').read_text())['replay'])

    def test_finish_refuses(self):
        wrong = dict(blank_cell=lambda: self.run_it('tiles') and self.blank(), old_jpg=lambda: Image.fromarray(self.night).save(self.t / 'final.jpg'),
                     link=lambda: ((self.t / 'final.png').unlink(), os.symlink('versions/001.png', self.t / 'final.png')),
                     other_png=lambda: self.put('final.png', self.car_day), empty_note=lambda: (self.t / 'inferred.md').write_text(''),
                     small=lambda: Image.fromarray(self.clean[:600]).save(self.t / 'final.png'))
        for name, spoil in wrong.items():
            self.setUp()
            self.ready()
            spoil()
            self.assertEqual(self.run_it('finish', '--no-replay')[0], 1, name)
            self.assertFalse((self.t / 'handover.json').exists(), name)

    def blank(self):
        ledger = json.loads((self.t / 'ledger.json').read_text())
        del ledger['tiles']['T01']                         # a tile taken off the list is still missing
        (self.t / 'ledger.json').write_text(json.dumps(ledger))

    def test_tiles_cover_every_pixel_and_overlap(self):
        for w, h in ((5280, 3956), (2048, 1365), (5472, 3648), (900, 600), (3000, 2000)):
            seen = np.zeros((h, w), np.uint8)
            boxes = check.cut(w, h)
            for x0, y0, x1, y1 in boxes:
                seen[y0:y1, x0:x1] += 1
            self.assertTrue((seen > 0).all())
            if len(boxes) > 1:
                self.assertGreater((seen > 1).mean(), .15)


class Look(unittest.TestCase):
    def setUp(self):
        os.environ['SEALED_ROLE'] = 'editor'
        self.s = tool('server', ROOT / 'image/server.py')
        self.t = Path(tempfile.mkdtemp())
        self.s.JOB = self.t
        Image.fromarray(np.zeros((3956, 5280, 3), np.uint8)).save(self.t / 'a.png')
        Image.fromarray(np.zeros((1151, 1536, 3), np.uint8)).save(self.t / 'small.png')

    def test_sizes(self):
        for box, beside in ((None, ''), (None, 'a.png'), ([0, 0, 1600, 1200], ''), ([1000, 800, 1800, 1400], 'small.png')):
            data, text = self.s.view('a.png', box, 0, beside)
            w, h = Image.open(io.BytesIO(data)).size
            self.assertLessEqual(max(w, h), 2512)
            self.assertLessEqual(-(-w // 28) * -(-h // 28), 4784)
            self.assertIn('x ' + str(box[0] if box else 0), text)

    def test_a_command_that_leaves_a_child_behind_still_ends(self):
        import time
        began = time.time()
        self.assertIn('stopped after', self.s.run('setsid sleep 30 & echo x', 2))
        self.assertLess(time.time() - began, 12)

    def test_outside_the_job(self):
        for bad in ('/etc/hostname', '../../x', '/proc/1/environ'):
            with self.assertRaises(ValueError):
                self.s.inside(bad)


if __name__ == '__main__':
    unittest.main()
