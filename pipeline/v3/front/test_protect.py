"""RE-089: protected things survive every stage (rule 1), and a stage change must help (rule 2).

Synthetic scenes only: a grey lot, a red car, a dark pole through the car's outline and a bright lamp
head on the pole inside it. Run with ``PYTHONPATH=. python -m unittest pipeline.v3.front.test_protect``.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import protect
from .common import dump, image, sha, write, write_mask
from ..slab import spotfix

REPO = Path(__file__).resolve().parents[3]
BEFORE_RE089 = 'aafa7da'         # the commit the RE-089 switches were added on top of
PAVE, CAR, POLE, LAMP = 125, (19, 29, 200), (40, 40, 40), (235, 235, 235)
H, W = 300, 400
CAR_BOX = (150, 80, 230, 160)    # x, y, right, bottom
POLE_X = (188, 193)              # the pole runs from y 40 to 170, through the car's outline
LAMP_BOX = (178, 90, 203, 101)   # a lamp head on the pole, inside the car's outline


def scene(car=True, pole=True, lamp=True) -> np.ndarray:
    picture = np.full((H, W, 3), PAVE, np.uint8)
    if car:
        x, y, r, b = CAR_BOX
        picture[y:b, x:r] = CAR
    if pole:
        picture[40:170, POLE_X[0]:POLE_X[1]] = POLE
    if lamp:
        x, y, r, b = LAMP_BOX
        picture[y:b, x:r] = LAMP
    return picture


def fixture_mask() -> np.ndarray:
    out = np.zeros((H, W), bool)
    out[40:170, POLE_X[0]:POLE_X[1]] = True
    x, y, r, b = LAMP_BOX
    out[y:b, x:r] = True
    return out


def car_mask() -> np.ndarray:
    out = np.zeros((H, W), bool)
    x, y, r, b = CAR_BOX
    out[y:b, x:r] = True
    return out


def head_spotfix():
    """The spotfix module as it was before RE-089 (for the switches-off comparison), or None."""
    return head_module('pipeline/v3/slab/spotfix.py', '_spotfix_before_re089', 'pipeline.v3.slab')


def spot_scene(folder: Path, protected: bool) -> tuple[Path, Path]:
    """A one-group spot plan over the car (the judge=0 route: the cleared lot is the photo)."""
    cleared = scene()
    photo = folder / 'cleared.png'
    write(photo, cleared)
    out = folder / 'spot'
    box = [140, 30, 240, 180]
    x, y, r, b = box
    region = np.ones((b - y, r - x), bool)
    core = car_mask()[y:b, x:r]
    fixture = fixture_mask()[y:b, x:r] if protected else np.zeros_like(core)
    body = core & ~fixture
    reserved = np.zeros((H, W), bool)
    reserved[y:b, x:r] = True
    write_mask(out / 'reserved.png', reserved)
    for label, pixels in (('region', region), ('core', core), ('body', body), ('keep', ~spotfix.c.dilate(core, 4)),
                          ('fixture', fixture)):
        write_mask(out / 'G01' / f'{label}.png', pixels)
    group = dict(id='G01', box=box, items=[dict(id=1, kind='vehicle', box=list(CAR_BOX), judge_id=None, leftover=True)])
    dump(out / 'plan.json', dict(route='leftovers', photo_sha256=sha(photo), evidence_sha256=None, groups=[group],
                                 reserved_sha256=sha(out / 'reserved.png'), measured=[]))
    return photo, out


def fake_generation(job, name, prompt=None, alternate=None):
    """attempt1 gives the input back (the car stays, so it is rejected); attempt2 paints the whole core grey,
    pole and lamp head included, as a generator that does not know about them would."""
    donor = image(job / 'input.png')
    if name == 'attempt2':
        frame = spotfix.load(job / 'crop.json')['xyxy']
        x, y, r, b = CAR_BOX
        donor[y - frame[1]:b - frame[1], x - frame[0]:r - frame[0]] = PAVE
    raw = job / name / 'raw.png'
    write(raw, donor)
    dump(job / name / 'receipt.json', dict(accepted=True, output_sha256=sha(raw)))


def aligned(ref, _fixed, generated):
    return generated, np.ones(ref.shape[:2], bool), {'p90': 1.0}


def run_spotfix(module, photo: Path, out: Path, **extra) -> dict:
    with patch('pipeline.v3.slab.clear.generate', side_effect=fake_generation), \
            patch('pipeline.v3.cleanslate.concrete.generate', side_effect=fake_generation), \
            patch('pipeline.v3.cleanslate.concrete.align', side_effect=aligned):
        return module.execute(photo, out / 'plan.json', out, photo, lambda: 4, lambda _: None, workers=1, **extra)


class ProtectedThroughSpotfix(unittest.TestCase):
    def test_pole_through_a_car_outline_is_not_a_leftover(self):
        cleared = scene(car=False)                     # the clear removed the car and kept the pole and lamp
        body = car_mask().astype(np.uint16)
        shadow = np.zeros_like(body)
        gaps = np.zeros((H, W), bool)
        clean = ~spotfix.c.dilate(car_mask(), 4)
        plain = spotfix.leftover_measures(scene(), cleared, body, shadow, gaps, clean, 1, 1.0)
        guarded = spotfix.leftover_measures(scene(), cleared, body, shadow, gaps, clean, 1, 1.0,
                                            protected=spotfix.c.dilate(fixture_mask(), 1))
        self.assertGreater(plain[0]['left_px'], 0, 'without the map the pole reads as a leftover (the RE-088 fault)')
        self.assertEqual(guarded[0]['left_px'], 0, guarded[0])
        self.assertFalse((guarded[2] & fixture_mask()).any())

    def test_pole_and_lamp_head_survive_spotfix(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            photo, out = spot_scene(folder, protected=True)
            reference = scene(car=False)               # where the pole and lamp head come from
            result = run_spotfix(spotfix, photo, out, reference=reference)
            self.assertEqual([g['selected'] for g in result['groups']], ['attempt2'], result['groups'])
            final = image(out / 'spotfixed.png')
            keep = fixture_mask()
            self.assertTrue(np.array_equal(final[keep], reference[keep]), 'pole or lamp head lost')
            self.assertTrue(np.all(final[car_mask() & ~keep] == PAVE), 'the car was not removed')
            # The retry guide greys the object, never the protected things.
            guide = image(out / 'G01' / 'spot00' / 'retry_input.png')
            frame = spotfix.load(out / 'G01' / 'spot00' / 'crop.json')['xyxy']
            local = keep[frame[1]:frame[3], frame[0]:frame[2]]
            self.assertFalse(np.all(guide[local] == 127, axis=1).any())

            # Without the switch the same generation takes the pole and lamp head with the car.
            photo, out = spot_scene(folder / 'off', protected=False)
            run_spotfix(spotfix, photo, out)
            lost = image(out / 'spotfixed.png')
            self.assertTrue(np.all(lost[keep & car_mask()] == PAVE))


class OverProtection(unittest.TestCase):
    """Protection never lets a removal pass that removed nothing."""

    def test_spot_attempt_that_keeps_the_car_fails_with_every_protected_pixel_intact(self):
        def keeps_the_car(job, name, prompt=None, alternate=None):
            raw = job / name / 'raw.png'
            write(raw, image(job / 'input.png'))           # the car, pole and lamp head exactly as they were
            dump(job / name / 'receipt.json', dict(accepted=True, output_sha256=sha(raw)))

        with TemporaryDirectory() as temp:
            photo, out = spot_scene(Path(temp), protected=True)
            with patch('pipeline.v3.slab.clear.generate', side_effect=keeps_the_car), \
                    patch('pipeline.v3.cleanslate.concrete.generate', side_effect=keeps_the_car), \
                    patch('pipeline.v3.cleanslate.concrete.align', side_effect=aligned):
                result = spotfix.execute(photo, out / 'plan.json', out, photo, lambda: 4, lambda _: None, workers=1,
                                         reference=scene(car=False))
            self.assertEqual([g['selected'] for g in result['groups']], [None], result['groups'])
            for attempt in result['groups'][0]['attempts'].values():
                self.assertTrue(any('retained body or color' in r for r in attempt['rejected']), attempt)
            self.assertTrue(np.array_equal(image(out / 'spotfixed.png'), image(photo)))

    def test_gate_change_that_keeps_the_car_fails_with_every_protected_pixel_intact(self):
        photo = scene()
        protected = fixture_mask()
        after = photo.copy()
        ring = spotfix.c.dilate(car_mask(), 8) & ~car_mask() & ~protected
        after[ring] = (140, 140, 140)                       # the stage repainted around the car, nothing else
        result, _, rows = protect.gate('spotfix', photo, after, targets=StageGate.targets(None, photo, protected),
                                       protected=protected, ref=photo, s=1.0, aimed=True)
        self.assertTrue(np.array_equal(result, photo))
        self.assertTrue(np.array_equal(after[protected], photo[protected]))
        self.assertIn('did not reduce', rows[0]['reason'])


class StageGate(unittest.TestCase):
    def targets(self, photo, protected, car=True):
        rows = [dict(id=1, box=CAR_BOX, mask=np.ones((CAR_BOX[3] - CAR_BOX[1], CAR_BOX[2] - CAR_BOX[0]), bool))] if car else []
        return protect.Targets(photo, rows, protected, 1.0)

    def test_change_that_damages_a_protected_thing_is_rejected(self):
        before = scene(car=False)
        after = before.copy()
        after[30:180, 180:210] = PAVE                  # a stage repaints the pole's strip (no target there)
        protected = fixture_mask()
        result, reverted, rows = protect.gate('condition', before, after, targets=self.targets(before, protected, car=False),
                                              protected=protected, ref=before, s=1.0, aimed=False)
        self.assertTrue(np.array_equal(result, before))
        self.assertEqual([r['kind'] for r in rows], ['protected'])
        touched = protected & np.any(before != after, axis=2)
        self.assertTrue(touched.any() and reverted[touched].all())

    def test_change_that_removes_a_car_is_kept(self):
        photo = scene(pole=False, lamp=False)
        after = scene(car=False, pole=False, lamp=False)
        result, reverted, rows = protect.gate('clear', photo, after, targets=self.targets(photo, None), protected=None,
                                              ref=photo, s=1.0, aimed=True)
        self.assertEqual(rows, [])
        self.assertFalse(reverted.any())
        self.assertTrue(np.array_equal(result, after))

    def test_car_removal_stands_and_the_pole_through_it_comes_back(self):
        photo = scene()
        protected = fixture_mask()
        after = np.full_like(photo, PAVE)              # the car, the pole and the lamp head all painted out
        result, _, rows = protect.gate('spotfix', photo, after, targets=self.targets(photo, protected),
                                       protected=protected, ref=photo, s=1.0, aimed=True)
        self.assertTrue(np.array_equal(result[protected], photo[protected]))
        self.assertTrue(np.all(result[car_mask() & ~protected] == PAVE))
        # Inside the car's zone only the protected pixels go back; the pole's top, outside it, is its own area.
        self.assertEqual(sorted(r['kind'] for r in rows), ['protected', 'protected in target area'])

    def test_change_that_misses_its_target_or_brings_it_back_is_rejected(self):
        photo = scene(pole=False, lamp=False)
        after = photo.copy()
        after[65:80, 150:230] = (150, 150, 150)        # repaints just above the car; the car stays
        result, _, rows = protect.gate('clear', photo, after, targets=self.targets(photo, None), protected=None,
                                       ref=photo, s=1.0, aimed=True)
        self.assertTrue(np.array_equal(result, photo))
        self.assertIn('did not reduce', rows[0]['reason'])
        cleared = scene(car=False, pole=False, lamp=False)
        result, _, rows = protect.gate('condition', cleared, photo, targets=self.targets(photo, None), protected=None,
                                       ref=photo, s=1.0, aimed=False)
        self.assertTrue(np.array_equal(result, cleared))
        self.assertIn('shows more', rows[0]['reason'])


def head_module(path: str, name: str, package: str):
    """A module as it was before RE-089 (for the switches-off comparisons), or None without git history."""
    try:
        source = subprocess.run(['git', 'show', f'{BEFORE_RE089}:{path}'], cwd=REPO, capture_output=True, text=True,
                                check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    spec = importlib.util.spec_from_loader(f'{package}.{name}', loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = package
    sys.modules[spec.name] = module          # dataclasses look their module up while the class is built
    exec(compile(source, f'{BEFORE_RE089}:{path}', 'exec'), module.__dict__)
    return module


class TrashGate(unittest.TestCase):
    """Trash (and zone 2) gate their committed edits the same way: a removal that paints over a pole beside
    the trash keeps the removal and gives the pole back."""

    def trash_run(self, module, folder: Path, gate: int | None):
        from types import SimpleNamespace
        photo = scene(car=False, lamp=False)
        photo[150:162, 172:186] = (30, 30, 30)              # a piece of trash beside the pole
        run = folder / 'front'
        write(run / '01-daylight' / 'daylight.png', photo)
        write_mask(run / '04-clear' / 'protected.png', fixture_mask() & ~np.pad(np.ones((10, 30), bool), ((0, H - 10), (0, W - 30))))
        write(run / '04-clear' / 'protected_source.png', np.ones((H, W), np.uint8))
        write(folder / 'src.png', photo)
        write(folder / 'zones.png', np.full((H, W), 2, np.uint8))
        dump(folder / 'targets.json', [dict(id='B01', kind='loose scrap', route='copy', box=[170, 148, 196, 164])])
        box = (slice(148, 164), slice(170, 196))
        patch_pixels = np.full((16, 26, 3), PAVE, np.uint8)  # the fill paints the pole over as well
        args = SimpleNamespace(image=folder / 'src.png', zones=folder / 'zones.png', targets=folder / 'targets.json',
                               settings=None, protect=None, vision_limit=4, model=None, out=folder / 'out')
        if gate is not None:
            args.stage_gate, args.protected_run = gate, run
        with patch.object(module, 'copy_trials', return_value=([(0, patch_pixels, {'score': 0})], [])), \
                patch.object(module.Codex, 'vision', return_value=({'accept': True}, {})):
            module.run(args)
        return photo, image(args.out / 'master.png'), box

    def test_trash_gate_keeps_the_removal_and_gives_the_pole_back(self):
        from . import trash
        with TemporaryDirectory() as temp:
            photo, final, box = self.trash_run(trash, Path(temp), 1)
            pole = fixture_mask()
            self.assertTrue(np.array_equal(final[pole], photo[pole]), 'the pole was painted over')
            self.assertTrue(np.all(final[150:162, 172:186][~pole[150:162, 172:186]] != 30), 'the trash came back')

    def test_trash_gate_off_matches_the_code_before_re089(self):
        from . import trash
        before = head_module('pipeline/v3/front/trash.py', '_trash_before_re089', 'pipeline.v3.front')
        if before is None:
            self.skipTest(f'git history with {BEFORE_RE089} is not available')
        with TemporaryDirectory() as temp:
            _, old, _ = self.trash_run(before, Path(temp) / 'before', None)
            _, new, _ = self.trash_run(trash, Path(temp) / 'now', 0)
            self.assertTrue(np.array_equal(old, new))
            # Off, the pole inside the box is painted over (as before RE-089).
            self.assertTrue(np.all(np.abs(new[152:160, POLE_X[0]:POLE_X[1]].astype(int) - PAVE) < 30))


class SwitchesOff(unittest.TestCase):
    def test_switches_read_on_unless_zero(self):
        self.assertTrue(protect.on({}, protect.PROTECT))
        self.assertTrue(protect.on({'stage_gate': '1'}, protect.GATE))
        for off in ('0', 'false', 'off', 'no'):
            self.assertFalse(protect.on({'protect_fixtures': off}, protect.PROTECT))

    def test_spotfix_off_matches_the_code_before_re089_byte_for_byte(self):
        before = head_spotfix()
        if before is None:
            self.skipTest(f'git history with {BEFORE_RE089} is not available')
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            outputs = []
            for name, module in (('before', before), ('now', spotfix)):
                photo, out = spot_scene(folder / name, protected=False)
                run_spotfix(module, photo, out)
                outputs.append([(out / f).read_bytes() for f in ('spotfixed.png', 'changed.png')])
            self.assertEqual(outputs[0], outputs[1])
            cleared, body = scene(car=False), car_mask().astype(np.uint16)
            args = (scene(), cleared, body, np.zeros_like(body), np.zeros((H, W), bool),
                    ~spotfix.c.dilate(car_mask(), 4), 1, 1.0)
            old, new = before.leftover_measures(*args), spotfix.leftover_measures(*args)
            self.assertEqual(old[0], new[0])
            self.assertTrue(np.array_equal(old[1], new[1]) and np.array_equal(old[2], new[2]))


if __name__ == '__main__':
    unittest.main()
