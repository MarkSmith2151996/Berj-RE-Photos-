"""Fit parking-line review overlays from one calibrated photo and derived vectors."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from . import evidence
from .fable import Model, sample


def load(path):
    return json.loads(path.read_text())


def image(path, flags=cv.IMREAD_COLOR):
    a = cv.imread(str(path), flags)
    if a is None:
        raise ValueError(f'Cannot decode {path}')
    return a


def dump(path, data):
    def native(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=native) + '\n')


def semantic(path, shape):
    from ...outline.lot_outline_lines import read_map
    idx = read_map(path)
    if abs((idx.shape[1]/idx.shape[0])/(shape[1]/shape[0])-1) > .015:
        raise ValueError('Color map and photo framing/aspect mismatch')
    bad, building = np.isin(idx, (1,3,4)), idx == 2
    return tuple(cv.resize(a.astype('float32'), shape[::-1]) > .5 for a in (bad, building))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('image','out'):
        p.add_argument('--'+k, required=True, type=Path)
    for k in ('lot','cars','keep','color-map','pattern','camera','graph','original','camera-rows','detector-weights','views'):
        p.add_argument('--'+k, type=Path)
    p.add_argument('--extra-paint', '--dusk', type=Path)
    p.add_argument('--sensor-width-mm', type=float)
    p.add_argument('--stall-step-ft', type=float)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--make-inputs', action='store_true')
    p.add_argument('--benchmark', action='store_true', help='Save the unmodified port overlays as well as the final overlays')
    args = p.parse_args(argv)
    cv.setNumThreads(args.threads)
    photo = image(args.image)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.make_inputs:
        from .inputs import prepare
        prepare(args, photo.shape[:2])
    missing = [k.replace('_','-') for k in ('lot','cars','keep','color_map','pattern','camera') if getattr(args, k) is None]
    if missing:
        p.error('Supply ' + ', '.join('--'+k for k in missing))
    lot, cars, keep = (image(getattr(args,k), cv.IMREAD_GRAYSCALE) > 0 for k in ('lot','cars','keep'))
    extra = image(args.extra_paint) if args.extra_paint else None
    if any(a.shape != photo.shape[:2] for a in (lot,cars,keep)) or (extra is not None and extra.shape != photo.shape):
        p.error('Masks and optional second exposure must be pixel-aligned with --image')
    bad, buildings = semantic(args.color_map, lot.shape)
    pattern = load(args.pattern)
    if not pattern.get('rows') or not all(r.get('lines_ft') for r in pattern['rows']):
        p.error('Pattern must contain metric rows and their stall-line vectors')
    from .inputs import associations
    graph = load(args.graph) if args.graph else associations(pattern)
    model = Model(load(args.camera), pattern, graph)
    light, maps = evidence.maps(photo, lot, cars, keep, bad, extra)
    reg, score = evidence.register(model, light, maps['base'], lot, cars)
    pts, weights = sample(model.segments())
    x0 = model.start_from_bird(reg, lot)
    x = model.refine(model.refine(x0, pts, weights, maps['base'], free=(0,1,2)), pts, weights, maps['base'])
    print('joint', x, flush=True)
    x, z, known = model.solve(x, model.data(), maps['base'])
    from .deliver import run
    run(args, model, photo, lot, buildings, maps, x, z, dict(similarity=reg, score=score, heights_measured=known))


if __name__ == '__main__':
    main()
