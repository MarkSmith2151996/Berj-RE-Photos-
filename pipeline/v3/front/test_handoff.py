import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from .common import FOLDERS, STAGES, Run, StageError, dump, load, sha, write
from .handoff import build, convert, stage
from ..lines.from_front import main as run_lines, read_handoff
from ..slab.common import CODE


class HandoffTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run, self.out = self.root / 'run', self.root / 'handoff'
        self.shape = 24, 40
        self.image = np.zeros((*self.shape, 3), np.uint8)
        self.empty = np.zeros(self.shape, np.uint8)
        write(self.run / '00-photo/source.png', self.image)
        write(self.run / '05-condition/master.png', self.image)
        write(self.run / '03-masks/lot.png', np.full(self.shape, 255, np.uint8))

    def test_labels_are_normalized_and_cannot_be_an_alpha_input(self):
        labels = self.empty.copy()
        labels[10, 10:14] = (1, 2, 3, 4)
        write(self.run / '04-clear/protected_parts.png', labels)
        build(self.run, self.out)
        from .handoff import raster
        paths, _ = read_handoff(self.out)
        self.assertEqual(raster(paths['objects'], self.shape)[10, 10:14].tolist(), [255, 255, 0, 255])
        self.assertEqual(raster(paths['hard'], self.shape)[10, 10:14].tolist(), [0, 0, 255, 0])
        write(paths['objects'], labels)
        doc = load(self.out / 'handoff.json')
        doc['files']['objects']['sha256'] = sha(paths['objects'])
        dump(self.out / 'handoff.json', doc)
        with self.assertRaisesRegex(StageError, 'objects.png: unexpected pixel values'):
            read_handoff(self.out)

    def test_mismatch_is_not_resized(self):
        write(self.run / '03-masks/concrete.png', self.empty[:-1])
        with self.assertRaisesRegex(StageError, 'concrete.png.*frame'):
            build(self.run, self.out)
        self.assertFalse((self.out / 'handoff.json').exists())

    def test_missing_mask_receipt_and_read_only_replay(self):
        def snapshot():
            return {p.relative_to(self.run): (sha(p), p.stat().st_mtime_ns) for p in self.run.rglob('*') if p.is_file()}
        before = snapshot()
        receipt = build(self.run, self.out)
        self.assertIn('03-masks/grass.png', receipt['missing'])
        self.assertTrue(any(v.startswith('wires:') for v in receipt['missing']))
        self.assertEqual(before, snapshot())
        with self.assertRaisesRegex(StageError, 'separate'):
            build(self.run, self.run / 'new')
        self.assertEqual(STAGES[-1], 'handoff')
        stage(Run(self.run / '00-photo/source.png', self.run))
        self.assertTrue((self.run / FOLDERS['handoff'] / 'handoff.json').is_file())
        self.assertTrue(all(snapshot()[p] == v for p, v in before.items()))

    def test_paint_by_pad_and_grass_by_stall(self):
        lot, paint, grass, concrete, pads, empty = [self.empty.astype(bool) for _ in range(6)]
        lot[10:12, :10] = True
        concrete[10, 6:15] = pads[10, 8:15] = True
        paint[10, 5:12] = True
        grass[11, 4:13] = paint[11, 5:10] = True
        cls, hard, _, unsure = convert(lot, paint, empty, empty, grass, empty, concrete, self.empty,
                                       empty, pads, empty, empty)
        self.assertFalse(hard[10, 6:12].any())
        self.assertTrue((cls[10, 6:12] == CODE['paint']).all())
        self.assertFalse(hard[10, 12:15].any())  # confirmed flat pad isn't a no-paint obstruction
        self.assertTrue((cls[10, 12:15] == CODE['ground_fixture']).all())  # still demands source evidence
        self.assertTrue(hard[11, 4:13].all())
        self.assertFalse(unsure[10, 6:12].any())

    def test_cli_passes_hard_in_both_modes_and_aggregates_missing(self):
        build(self.run, self.out)
        camera, drone, aerial = (self.root / f'{k}.json' for k in ('camera', 'drone', 'aerial'))
        for p in (camera, drone, aerial):
            dump(p, {})
        error = io.StringIO()
        with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
            run_lines(['--handoff', str(self.out), '--out', str(self.root / 'render')])
        self.assertIn('missing inputs: --camera, --drone, --aerial', error.getvalue())
        for mode in ([], ['--line-keep']):
            with patch('pipeline.v3.lines.from_front.subprocess.run') as child, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_lines(['--handoff', str(self.out), '--camera', str(camera), '--drone', str(drone),
                                           '--aerial', str(aerial), '--out', str(self.root / 'render'), *mode]), 0)
                commands = [c.args[0] for c in child.call_args_list]
                self.assertEqual(len(commands), 3)
                self.assertTrue(all('--hard' in c and '--objects' in c for c in commands))
                self.assertTrue(all(('--line-keep' in c) == bool(mode) for c in commands))
