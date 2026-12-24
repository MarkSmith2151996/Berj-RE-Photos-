"""Clean the lot of one finished front run, with the wires and the paint the pipeline itself has found.

    python -m pipeline.v3.lines.lotclean --front RUN --wires HANDOFF/wires.png --paint LAYER.png --names NAMES.json --out DIR

It runs after clear, the handoff and line placement: it reads the cleared picture, and placement reads the original photo, so there is
no loop. ``--paint`` (the line stage's own paint layer) only says where to look; a pixel goes only where the photo shows paint there.
``--names`` is the name list of permanent things (``steps/`` reads boxes and types from it). Writes ``DIR/clean.png`` in the photo's own
frame and ``DIR/lotclean.json`` last, with the hash of every input. The programs in ``steps/`` are the graded RE-120 prototype, unchanged;
they are written for a photo 5280 px wide, so other sizes are enlarged first and only changed pixels go back.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2 as cv
import numpy as np

from ...front.common import FOLDERS, REFERENCE_WIDTH, StageError, dump, image, inside_repo, load, sha, write

STEPS = Path(__file__).resolve().parent / 'steps'
RULES = ('people', 'behind', 'stops', 'tip')          # RE-120's four fixes, all on
MAPS = ('concrete', 'grass', 'building')
MASKS = ('lot', 'body', 'envelope', 'shadow', 'paint', *MAPS)


def front_files(run: Path) -> dict[str, Path]:
    files = dict(photo=run / FOLDERS['photo'] / 'source.png', day=run / FOLDERS['daylight'] / 'daylight.png',
                 cleared=run / FOLDERS['clear'] / 'cleared.png', items=run / FOLDERS['masks'] / 'items.json',
                 **{name: run / FOLDERS['masks'] / f'{name}.png' for name in MASKS})
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise StageError('the lot cleaner needs these files of the front run: ' + ', '.join(missing))
    return files


def enlarge(files: dict[str, Path], wires: Path, paint: Path, out: Path) -> tuple[int, int]:
    """The cleaner's input folder at its own width. Returns the photo's frame."""
    out.mkdir(parents=True, exist_ok=True)
    photo = image(files['photo'])
    h, w = photo.shape[:2]
    scale = REFERENCE_WIDTH / w
    size = (REFERENCE_WIDTH, round(h * scale))

    def picture(pixels):
        return pixels if scale == 1 else cv.resize(pixels, size, interpolation=cv.INTER_CUBIC)

    def mask(pixels):
        return ((cv.resize((pixels > 0).astype(np.float32), size, interpolation=cv.INTER_LINEAR) >= .5) * 255).astype(np.uint8)

    def same_frame(path, flags):
        pixels = image(path, flags)
        if pixels.shape[:2] != (h, w):
            raise StageError(f'{path}: {pixels.shape[1]} x {pixels.shape[0]}, the photo is {w} x {h}')
        return pixels

    write(out / 'photo.png', picture(photo))
    (out / 'photo.png').replace(out / '00-photo_original.jpg')          # the name the steps open; the content stays lossless
    write(out / '01-daylight_daylight.png', picture(same_frame(files['day'], cv.IMREAD_COLOR)))
    write(out / '04-clear_cleared.png', picture(same_frame(files['cleared'], cv.IMREAD_COLOR)))
    for name in MASKS:
        write(out / (f'map-{name}.png' if name in MAPS else f'03-masks_{name}.png'), mask(same_frame(files[name], cv.IMREAD_GRAYSCALE)))
    items = load(files['items'])
    for item in items:
        item['box'] = [int(round(v * scale)) for v in item['box']]
    (out / '03-masks_items.json').write_text(json.dumps(items))
    matte = same_frame(wires, cv.IMREAD_GRAYSCALE)
    if scale != 1:
        matte = np.where(mask(matte) > 0, np.maximum(cv.resize(matte, size, interpolation=cv.INTER_LINEAR), 1), 0).astype(np.uint8)
    write(out / 'wires.png', matte)
    layer = same_frame(paint, cv.IMREAD_UNCHANGED)
    if layer.ndim != 3 or layer.shape[2] != 4:
        raise StageError(f'{paint}: the paint layer needs an alpha channel')
    line = np.zeros((size[1], size[0], 4), np.uint8)
    line[..., 3] = layer[..., 3] if scale == 1 else mask(layer[..., 3])
    write(out / 'linepaint.png', line)
    return w, h


def own_size(big: np.ndarray, day_big: np.ndarray, day: np.ndarray) -> np.ndarray:
    """Only the pixels the cleaner changed go back, at the photo's own size."""
    if big.shape == day.shape:
        return big
    size = (day.shape[1], day.shape[0])
    changed = cv.resize((cv.absdiff(big, day_big).max(2) > 0).astype(np.float32), size, interpolation=cv.INTER_AREA)
    return np.where((changed > 0)[..., None], cv.resize(big, size, interpolation=cv.INTER_AREA), day).astype(np.uint8)


def clean(front: Path, wires: Path, paint: Path, names: Path, out: Path) -> Path:
    front, out = front.resolve(), out.resolve()
    if inside_repo(out) or out.is_relative_to(front) or front.is_relative_to(out):
        raise StageError('--out must be a private folder outside the repository and the front run')
    files = front_files(front)
    for path in (wires, paint, names):
        if not path.is_file():
            raise StageError(f'missing: {path}')
    rows = load(names)
    if not isinstance(rows, list) or any(not {'src', 'type', 'name', 'conf', 'box'} <= set(row) for row in rows):
        raise StageError(f'{names}: not a name list (rows with src, type, name, conf and box)')
    out.mkdir(parents=True, exist_ok=True)
    for name in ('clean.png', 'lotclean.json'):          # an earlier result must not stand in for this one
        (out / name).unlink(missing_ok=True)
    data, auto, build = out / 'in', out / 'auto', out / 'build'
    for folder in (data, auto, build):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
    frame = enlarge(files, wires, paint, data)
    shutil.copy2(names, build / 'rows.json')
    dump(build / 'version.json', dict(mode='C', rows='rows.json', paint=str(data / '03-masks_paint.png'),
                                      maps={name: str(data / f'map-{name}.png') for name in MAPS}, wires=True, wiremask=str(data / 'wires.png'),
                                      linemask=str(data / 'linepaint.png'), linepaint=True, plain=False, gptwires=None, **{rule: True for rule in RULES}))
    for step, folder in (('prep.py', auto), ('flip6a.py', auto), ('fill.py', build)):
        log = folder / f'{step[:-3]}.log'
        print(f'lotclean: {step}', flush=True)
        with log.open('w') as stream:
            code = subprocess.run([sys.executable, '-u', str(STEPS / 'run_step.py'), step, str(data)], cwd=folder, stdout=stream, stderr=subprocess.STDOUT).returncode
        if code:
            raise StageError(f'lot cleaner step {step} failed with exit {code}; see {log}')
    result = own_size(image(build / 'n1.png'), image(data / '01-daylight_daylight.png'), image(files['day']))
    write(out / 'clean.png', result)
    dump(out / 'lotclean.json', dict(version=1, front_run=str(front), frame=list(frame), rules=list(RULES),
                                     inputs={k: dict(path=str(p), sha256=sha(p)) for k, p in dict(files, wires=wires, line_paint=paint, names=names).items()},
                                     clean=dict(path='clean.png', sha256=sha(out / 'clean.png'))))
    return out / 'clean.png'


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('front', 'wires', 'paint', 'names', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args(argv)
    try:
        print(clean(a.front, a.wires, a.paint, a.names, a.out), flush=True)
    except (StageError, OSError, ValueError) as error:
        print(f'lotclean: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
