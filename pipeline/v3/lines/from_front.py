"""Run line placement, natural marks and paint from a validated front handoff."""
from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

import cv2 as cv
import numpy as np

from ..front.common import StageError, dump, inside_repo, load, sha, write
from ..front.handoff import GROUND, VERSION, photo_record, raster
from ..slab.common import CODE
from .line_keep import certain_lot
from .natural.ground import Frame, Ground


def read_handoff(root: Path) -> tuple[dict, tuple[int, int]]:
    doc = load(root / 'handoff.json')
    if doc.get('version') != VERSION:
        raise StageError(f'{root}/handoff.json: unsupported version {doc.get("version")}')
    frame = doc['frame']
    files = doc['files']
    paths, missing = {}, []
    for role in ('original', 'clean', 'lot', 'map', 'hard', 'objects', 'wires'):
        if role not in files:
            if role == 'wires':         # the first handoffs had none
                continue
            missing.append(f'{role} entry in handoff.json')
            continue
        path = (root / files[role]['path']).resolve()
        if not path.is_file():
            missing.append(f'{role}: {path}')
        paths[role] = path
    if missing:
        raise StageError('missing handoff inputs: ' + ', '.join(missing))
    for role, path in paths.items():
        if list(files[role]['frame']) != frame or sha(path) != files[role]['sha256']:
            raise StageError(f'{role}: frame metadata or SHA-256 does not match handoff.json: {path}')
        if role in ('original', 'clean'):
            if photo_record(path)['frame'] != frame:
                raise StageError(f'{role}: frame does not match handoff.json: {path}')
        else:
            raster(path, tuple(frame[::-1]), (*CODE.values(), *GROUND.values()) if role == 'map' else None if role == 'wires' else (0, 255))
    return paths, tuple(frame)


def sheet_ground(camera: Path, lot: np.ndarray, hard: np.ndarray, uncertain: np.ndarray) -> tuple[np.ndarray, int]:
    """The painter sizes its sheet from the lot's pixels and trims the last fraction of a percent, so the few pixels of a far
    corner fall off it and their lines vanish. Closed ground beside such a corner is added to the lot until the sheet reaches
    it and any ``uncertain`` ground: ``hard`` still keeps every added pixel free of paint."""
    ground, out = Ground.load(camera), lot > 0
    step, closed = 4, hard > 0
    usable = cv.morphologyEx(((out | uncertain) & ~closed).astype(np.uint8), cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(usable[::step, ::step])
    if not len(xs):
        return lot, 0
    at = ground.to_ground(np.c_[xs, ys]*float(step))
    for reach in (0, 8, 16, 32, 64, 128):
        if reach:
            far = np.zeros_like(usable)
            far[ys[off]*step, xs[off]*step] = 1
            out = out | (cv.dilate(far, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*reach+1,)*2)) > 0) & closed
        frame = Frame.around(ground, out, .05)
        q = frame.to_px(at)
        off = ((q < 0) | (q > [frame.w-1, frame.h-1])).any(1)
        if not off.any():
            break
    return out.astype(np.uint8)*255, int((out & ~(lot > 0)).sum())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('handoff', 'camera', 'out', 'result', 'drone', 'aerial'):
        p.add_argument('--' + name, type=Path)
    p.add_argument('--line-keep', action='store_true')
    p.add_argument('--neutral-paint', action='store_true')
    p.add_argument('--flat', action='store_true')
    p.add_argument('--preset', choices=('fresh', 'worn', 'enhanced'))
    p.add_argument('--visibility', choices=('on', 'off'))
    p.add_argument('--pavement-ground', choices=('on', 'off'))
    p.add_argument('--name', help='render output basename')
    for name in ('extra-pavement', 'paint-pavement'):
        p.add_argument('--' + name, type=Path)
    p.add_argument('--slab', type=Path, help='explicit same-frame clean photo override for replay')
    a = p.parse_args(argv)
    missing = []
    for role in ('handoff', 'camera', 'out', 'result', 'drone', 'aerial', 'slab', 'extra_pavement', 'paint_pavement'):
        value = getattr(a, role)
        name = '--' + role.replace('_', '-')
        required = role in ('handoff', 'camera', 'out') or (a.result is None and role in ('drone', 'aerial'))
        if value is None and required:
            missing.append(name)
        elif value is not None and role != 'out':
            path = value / 'handoff.json' if role == 'handoff' else value
            if not path.is_file():
                missing.append(f'{name}: {path}')
    if missing:
        p.error('missing inputs: ' + ', '.join(missing))
    out = a.out.resolve()
    if a.name and (Path(a.name).name != a.name or a.name in ('.', '..')):
        p.error('--name must be a basename')
    if a.line_keep and (a.pavement_ground == 'on' or a.extra_pavement or a.paint_pavement):
        p.error('--line-keep uses the shared ground decision and cannot be combined with pavement expansion flags')
    try:
        root = a.handoff.resolve()
        front = Path(load(root / 'handoff.json')['front_run']).resolve()
        if inside_repo(out) or any(out.is_relative_to(d) or d.is_relative_to(out) for d in (root, front)):
            raise StageError('--out must be a separate private folder outside the front run, handoff and source repository')
        files, frame = read_handoff(root)
        if a.slab and photo_record(a.slab)['frame'] != list(frame):
            raise StageError(f'--slab: frame does not match handoff: {a.slab}')
        for layer in (a.extra_pavement, a.paint_pavement):
            if layer:
                raster(layer, frame[::-1], None)
        if a.result and a.line_keep and load(a.result).get('line_keep'):
            # A placed result may already contain clipped vectors and a ground receipt. Don't
            # silently use that decision with a new hard/objects mask; require the original traces.
            raise StageError('--result already contains a line-keep ground receipt; use --drone and --aerial without --result to rebuild it from this handoff')
    except (OSError, ValueError, KeyError, TypeError, StageError) as error:
        p.error(str(error))

    def flags(**kwargs):
        return [x for key, value in kwargs.items() if value is not None for x in ('--' + key.replace('_', '-'), str(value))]

    def run(module, *args):
        command = [sys.executable, '-m', f'pipeline.v3.lines.{module}', *args]
        print(shlex.join(command), flush=True)
        subprocess.run(command, check=True)

    common = flags(camera=a.camera, photo=files['original'])
    cls = raster(files['map'], frame[::-1], None)
    out.mkdir(parents=True, exist_ok=True)
    place = files['lot']
    if np.isin(cls, list(GROUND.values())).any():
        # Two lots: placement reads paint on uncertain ground too; the painter (and every step without line keep, which is
        # the only one that reads evidence) gets the certain lot, sized so its sheet reaches every usable corner.
        whole, hard = (raster(files[k], frame[::-1]) for k in ('lot', 'hard'))
        lot, added = sheet_ground(a.camera, certain_lot(whole, cls).astype(np.uint8)*255, hard, cls == GROUND['conditional'])
        both = np.maximum(whole, lot)
        files = dict(files, lot=out / 'lot.png')
        place = out / 'lot-placement.png' if a.line_keep else files['lot']
        write(files['lot'], lot)
        if a.line_keep:
            write(place, both)
        print(f'lot for the line tools: {added} px of closed ground added so the sheet reaches every usable corner', flush=True)
    masks = flags(**{k: files.get(k) for k in ('lot', 'map', 'hard', 'objects', 'wires')})
    reading = flags(**{k: place if k == 'lot' else files.get(k) for k in ('lot', 'map', 'hard', 'objects', 'wires')})
    traces = flags(drone=a.drone, aerial=a.aerial)
    keep = ['--line-keep'] if a.line_keep else []
    marks = out / 'marks.json'
    result = a.result or out / 'placement' / 'result.json'
    try:
        if a.result is None:
            run('magnet', *common, *reading, *traces, *keep, *flags(out=result.parent))
        run('natural', 'magnet', *common, *reading, *traces, *keep, *flags(result=result, out=marks),
            *(['--neutral-paint'] if a.neutral_paint else []))
        run('natural', 'render', *common, *masks, *keep, *flags(marks=marks, slab=a.slab or files['clean'], out=out,
            preset=a.preset, visibility=a.visibility, pavement_ground=a.pavement_ground, name=a.name,
            extra_pavement=a.extra_pavement, paint_pavement=a.paint_pavement), *(['--flat'] if a.flat else []))
    except subprocess.CalledProcessError as error:
        return error.returncode or 1
    cuts = out / f"{a.name or 'render'}_cuts.json"
    if a.line_keep and cuts.is_file() and np.isin(cls, list(GROUND.values())).any():
        from .line_keep import name_painter_cuts
        doc = load(cuts)
        dump(cuts, dict(doc, painter=name_painter_cuts(doc['painter'], cls)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
