import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from . import handoff
from .common import FOLDERS, STAGES, Run, StageError, dump, load, sha, write
from .handoff import GROUND, build, convert, relabel, stage, standing_objects, surface, wires_of
from ..lines.from_front import main as run_lines, read_handoff
from ..lines.line_keep import UNPROVEN, UNREAD, WHY, GroundDecision, name_painter_cuts, painter_cuts, refine
from ..lines.natural.ground import Ground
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
        build(self.run, self.out, ground='labels', objects='labels')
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
        self.assertIn('wires', receipt['files'])        # the fitted handoff has its own matte; the first one had none
        first = build(self.run, self.root / 'first', ground='labels', objects='labels')
        self.assertTrue(any(v.startswith('wires:') for v in first['missing']))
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


class Scene:
    """A 320 x 480 piece of lot at the preset scale: grey asphalt with fine noise, and whatever a test puts on it."""

    def __init__(self):
        rng = np.random.default_rng(3)
        self.shape = 320, 480
        self.photo = np.clip(105+rng.normal(0, 3, (*self.shape, 1)), 0, 255).astype(np.uint8).repeat(3, 2)
        self.m = {k: np.zeros(self.shape, bool) for k in ('paint', 'body', 'shadow', 'grass', 'building', 'concrete', 'covers', 'pads',
                                                          'wheel_stops', 'kept')}
        self.m['lot'] = np.ones(self.shape, bool)
        self.parts = np.zeros(self.shape, np.uint8)
        self.pale = np.zeros(self.shape, bool)

    def put(self, name, box, colour=None):
        x, y, r, b = box
        cut = np.s_[y:b, x:r]
        if name:
            self.m[name][cut] = True
            if name in ('grass', 'building', 'concrete'):
                self.m['lot'][cut] = False
        if colour is not None:
            self.photo[cut] = colour
        return cut

    def departure(self):
        plain = self.m['lot'] & ~self.m['paint'] & (self.parts == 0)
        return handoff.departure(self.photo, plain, 1.)

    def ground(self):
        d, m = self.departure(), self.m
        plan = surface(m['lot'], m['paint'], m['body'], m['grass'], m['building'], m['concrete'], self.parts, m['wheel_stops'], d, d, 1.)
        return relabel(**m, parts=self.parts, pale=self.pale, plan=plan, diff=d)

    def objects(self):
        d, m = self.departure(), self.m
        wires = wires_of(d, self.parts == 4, m['lot'], 1.)
        return wires, *standing_objects(self.parts, m['kept'], m['lot'], m['paint'], m['body'], m['concrete'], m['grass'] | m['building'],
                                        wires, d, 1.)


class SurfaceTest(unittest.TestCase):
    def test_asphalt_the_map_calls_concrete_is_allowed_and_flat_concrete_needs_evidence(self):
        s = Scene()
        s.put('concrete', (60, 60, 220, 200))                               # same asphalt, wrong label
        s.put('concrete', (300, 60, 440, 200), (190, 200, 205))             # really concrete
        lot, cls, hard, notes = s.ground()
        self.assertFalse(hard.any())
        self.assertGreater((cls[80:180, 80:200] == CODE['pavement']).mean(), .97)
        self.assertTrue((cls[80:180, 320:420] == GROUND['conditional']).all())
        self.assertTrue((lot[80:180, 320:420] > 0).all())                   # placement can read paint there
        self.assertGreater(notes['disagreements']['colour map says concrete, photo shows the lot surface'], 15000)

    def test_yellow_curb_beside_grass_is_closed_but_a_stall_line_that_ends_there_is_not(self):
        s = Scene()
        s.put('grass', (0, 200, 480, 320), (40, 120, 60))
        s.put(None, (0, 190, 480, 200), (40, 170, 210))                     # the curb: yellow, hugging the grass
        s.put('paint', (236, 60, 244, 190), (60, 190, 220))
        _, cls, hard, _ = s.ground()
        self.assertGreater((cls[191:199, 20:220] == GROUND['curb']).mean(), .95)
        self.assertTrue(hard[191:199, 20:220].mean() > .95 and hard[210:300].all())
        self.assertFalse(hard[60:180, 236:244].any())
        self.assertTrue((cls[60:180, 236:244] == CODE['paint']).all())

    def test_painted_arrow_is_not_a_pad_and_a_plain_pad_still_is(self):
        s = Scene()
        arrow = np.zeros(s.shape, np.uint8)
        cv.fillPoly(arrow, [np.array([[100, 60], [130, 100], [110, 100], [110, 160], [90, 160], [90, 100], [70, 100]])], 1)
        arrow = arrow > 0
        for colour, name in (((60, 190, 220), 'yellow'), ((225, 225, 225), 'white')):
            with self.subTest(name):
                s.photo[arrow], s.m['pads'] = colour, arrow.copy()
                pad = s.put('pads', (300, 60, 380, 140), (165, 168, 170))
                _, cls, hard, _ = s.ground()
                self.assertFalse((cls[arrow] == CODE['ground_fixture']).any())
                self.assertFalse(hard[arrow].any())
                self.assertTrue((cls[pad] == CODE['ground_fixture']).all())
        s.m['pads'][:], s.m['covers'], s.pale = False, arrow.copy(), arrow.copy()
        self.assertFalse((s.ground()[1][arrow] == CODE['ground_fixture']).any())    # nor a cover: those are dark iron

    def test_objects_keep_the_pole_and_drop_the_hatch_stroke_the_halo_and_the_stain(self):
        s = Scene()
        s.parts[30:290, 90:112] = 4
        s.put(None, (98, 30, 104, 290), (30, 30, 30))
        s.parts[30:290, 98:104] = 1
        stroke = s.put(None, (200, 100, 320, 107), (225, 225, 225))
        stain = s.put(None, (220, 200, 300, 240), (45, 45, 45))
        s.parts[stroke] = s.parts[stain] = 4
        _, objects, bases, dropped = s.objects()
        self.assertTrue(objects[30:290, 98:104].all())
        self.assertLess(objects[40:280, 90:95].mean(), .05)
        self.assertFalse(objects[stroke].any() or objects[stain].any())
        self.assertTrue(bases[285:290, 98:104].any() and not bases[30:200].any())
        self.assertGreater(dropped['flat and bright, pavement on every side: a marking or patch'], 500)

    def test_wire_is_its_own_matte_not_an_object(self):
        s = Scene()
        cv.line(s.photo, (0, 100), (479, 190), (40, 40, 40), 3)
        line = np.zeros(s.shape, np.uint8)
        cv.line(line, (0, 100), (479, 190), 1, 13)
        s.parts[line > 0] = 4
        s.put('paint', (236, 40, 244, 280), (225, 225, 225))
        cv.line(s.photo, (0, 100), (479, 190), (40, 40, 40), 3)
        wires, objects, _, _ = s.objects()
        self.assertGreater((wires[145, 230:250] > 90).sum()+(wires[140:150, 240] > 90).sum(), 2)
        self.assertLess((wires > 90).sum(), .45*(line > 0).sum())            # the wire, not the band the clear kept around it
        self.assertFalse(objects.any())


class PermissionTest(unittest.TestCase):
    """10 photo px to the foot; the map uses the handoff's ground codes."""

    def setUp(self):
        self.camera = Ground(np.diag([10., 10., 1.]))
        self.photo = np.full((180, 240, 3), 94, np.uint8)
        self.lot = np.ones(self.photo.shape[:2], np.uint8)
        self.cls = np.full(self.lot.shape, CODE['pavement'], np.uint8)
        self.objects = np.zeros_like(self.lot)
        self.wires = np.zeros_like(self.lot)

    def mark(self, id_, p, **kw):
        return dict(dict(id=id_, ground_ft=p, kind='stripe', color='yellow', group='hatch', tag='both',
                         sources=[dict(id=id_, layer='aerial', source='aerial')]), **kw)

    def stripe(self, p, colour=(83, 181, 220)):
        cv.polylines(self.photo, [np.rint(self.camera.to_photo(p)).astype(np.int32)], False, colour, 3)

    def decide(self, *marks):
        hard = np.isin(self.cls, [v for k, v in GROUND.items() if k not in ('conditional', 'base')])
        d = GroundDecision(self.photo, self.camera, self.lot, self.cls, self.objects, self.wires, hard)
        return d, refine(dict(marks=list(marks)), d)

    def span(self, result, id_='a'):
        x = [p[0] for m in result['marks'] if m['id'] == id_ or str(m['id']).startswith('keep') for p in m['ground_ft']]
        return (min(x), max(x)) if x else None

    def test_flat_concrete_takes_a_seen_line_and_refuses_a_bare_one(self):
        self.cls[:, 100:] = GROUND['conditional']
        self.photo[:, 100:] = 126
        self.stripe([[3, 5], [20, 5]])
        d, r = self.decide(self.mark('a', [[4, 5], [19, 5]]), self.mark('b', [[12, 12], [19, 12]]))
        self.assertGreater(self.span(r)[1], 18.5)
        cuts = r['line_keep']['placement']['cuts']
        self.assertEqual({c['reason'] for c in cuts if c['id'] == 'b'}, {WHY['conditional']})
        self.assertTrue(d.allowed[50, 150] and not d.allowed[120, 150])

    def test_unreadable_stretch_keeps_the_aerial_line_only_with_support(self):
        self.cls[:, 100:] = GROUND['conditional']
        self.objects[:, 140:180] = 255                                      # something stands in front of the line
        self.stripe([[3, 5], [14, 5]])
        self.stripe([[18, 5], [22, 5]])
        _, r = self.decide(self.mark('a', [[4, 5], [21, 5]]), self.mark('lone', [[14.5, 12], [17.5, 12]], group='other'))
        kept = r['line_keep']['unproven']['cuts']
        self.assertEqual({(c['id'], c['reason']) for c in kept}, {('a', UNPROVEN)})
        self.assertAlmostEqual(sum(c['length_ft'] for c in kept), 4., delta=1.2)
        self.assertEqual({c['reason'] for c in r['line_keep']['placement']['cuts'] if c['id'] == 'lone'}, {UNREAD})

    def test_every_block_names_its_reason(self):
        names = ['grass', 'building', 'curb', 'wheel_stop']
        for i, name in enumerate(names):
            self.cls[20+30*i:40+30*i, 120:] = GROUND[name]
        marks = [self.mark(n, [[4, 3+3*i], [20, 3+3*i]]) for i, n in enumerate(names)]
        for m in marks:
            self.stripe(m['ground_ft'])                                     # paint-coloured pixels never open a closed surface
        d, r = self.decide(*marks)
        why = {c['id']: c['reason'] for c in r['line_keep']['placement']['cuts']}
        self.assertEqual(why, {n: WHY[n] for n in names})
        self.assertFalse((d.allowed & d.hard).any())

    def test_strip_between_two_surfaces_is_an_edge_not_a_marking(self):
        self.cls[60:, :] = GROUND['conditional']
        self.photo[90:] = 132                                               # a walk below, asphalt above, a yellow curb between
        self.stripe([[2, 9], [22, 9]])
        _, r = self.decide(self.mark('a', [[3, 9], [21, 9]]))
        self.assertFalse(r['marks'])
        self.assertTrue(all('two surfaces' in c['reason'] for c in r['line_keep']['placement']['cuts']))

    def test_line_goes_on_behind_a_pole_and_a_wire_and_shows_on_both_sides(self):
        self.objects[:, 100:106] = 255
        self.cls[45:60, 100:106] = GROUND['base']
        cv.line(self.wires, (150, 0), (170, 179), 255, 2)
        self.stripe([[3, 5], [21, 5]])
        _, r = self.decide(self.mark('a', [[3, 5], [21, 5]]))
        self.assertEqual(self.span(r), (3., 21.))                           # the layout is not cut
        layer = np.zeros((*self.lot.shape, 4), np.uint8)
        layer[48:53, 30:211, 3] = 255
        layer[(self.objects > 0) | (self.wires > 0)] = 0
        cuts = painter_cuts([dict(m, pts=m['ground_ft']) for m in r['marks']], self.camera, self.lot > 0, layer,
                            self.objects/255., self.wires/255.)
        self.assertEqual(set(cuts['count_by_reason']), {'pole or standing object', 'wire'})
        self.assertLess(cuts['ft_by_reason']['pole or standing object'], 1.)
        self.assertIn(WHY['base'], name_painter_cuts(cuts, self.cls)['count_by_reason'])

    def test_arrow_on_uncertain_ground_is_drawn_only_when_the_photo_shows_it(self):
        self.cls[:, :] = GROUND['conditional']
        self.cls[:, :60] = CODE['pavement']
        shape = np.array([[10, 5], [12, 7], [10.7, 7], [10.7, 11], [9.3, 11], [9.3, 7], [8, 7], [10, 5]])
        cv.fillPoly(self.photo, [np.rint(shape*10).astype(np.int32)], (235, 235, 235))
        arrow = lambda id_, p: self.mark(id_, p.tolist(), kind='arrow', color='white', group=id_)
        d, r = self.decide(arrow('seen', shape), arrow('bare', shape+[8, 0]))
        self.assertTrue(d.allowed[90, 100])
        self.assertFalse(d.allowed[90, 180])
        self.assertEqual([c['id'] for c in r['line_keep']['placement']['cuts']], ['bare'])

    def test_a_map_without_ground_codes_is_read_as_before(self):
        self.stripe([[3, 5], [20, 5]])
        d, r = self.decide(self.mark('a', [[4, 5], [19, 5]]))
        self.assertFalse(d.named)
        self.assertNotIn('unproven', r['line_keep'])
