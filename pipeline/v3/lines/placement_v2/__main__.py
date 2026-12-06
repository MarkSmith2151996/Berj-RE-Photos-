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
    p.add_argument('--fit-workers', type=int, default=1)
    p.add_argument('--make-inputs', action='store_true')
    p.add_argument('--benchmark', action='store_true', help='Save the unmodified port overlays as well as the final overlays')
    p.add_argument('--alternate-start', type=Path, help='Optional archived joint camera six-vector (.npy)')
    p.add_argument('--start-only', action='store_true', help='Replay alternate start without the general search')
    p.add_argument('--resume-placement', type=Path, help='Reuse matching before/observations.json')
    p.add_argument('--placement-only', action='store_true')
    p.add_argument('--slab', type=Path)
    p.add_argument('--wipe-layer', type=Path)
    p.add_argument('--vision-limit', type=int, default=0, choices=range(151), metavar='0..150')
    p.add_argument('--vision-workers', type=int, default=4)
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
    from .chat import select, improve, trim_for_replay
    from .deliver import save_result
    if args.resume_placement:
        from .finish import run
        b=load(args.resume_placement)
        rs=dict(rows=b['rows'],pairs=b['pairs'],elements=b['dividers'])
        run(args,model,np.asarray(b['camera_parameters']),b['relief_ft'],rs,b['zones'],maps[b['registration'].get('exposure','base')],photo,lot,buildings,keep)
        return
    starts,registration = {},{}
    if not args.start_only:
        reg, score = evidence.register(model, light, maps['base'], lot, cars)
        pts, weights = sample(model.segments())
        x0 = model.start_from_bird(reg, lot)
        x = model.refine(model.refine(x0, pts, weights, maps['base'], free=(0,1,2)), pts, weights, maps['base'])
        print('joint', x, flush=True)
        starts['general']=x
        registration.update(similarity=reg,score=score)
    if args.alternate_start:
        a = np.load(args.alternate_start, allow_pickle=False)
        if a.shape != (6,) or not np.isfinite(a).all() or a[5] <= 0:
            p.error('Alternate start must be a finite six-vector with positive height')
        starts['archive'] = a
    if not starts:
        p.error('--start-only requires --alternate-start')
    x, z, rs, zs, m, table = select(model, starts, maps, args.fit_workers)
    registration['exposure'] = next(k for k,v in maps.items() if v is m)
    dump(args.out/'camera_candidates.json', table)
    rs, zs = improve(model, x, z, rs, zs, m)
    before = args.out if args.placement_only else args.out/'before'
    before.mkdir(exist_ok=True)
    dump(before/'observations.json', dict(rows=rs['rows'],pairs=rs['pairs'],zones=zs,dividers=rs['elements'],camera_parameters=x,relief_ft=z,registration=registration))
    save_result(args, before, model, x, z, trim_for_replay(rs,zs), zs, photo, lot, buildings, registration)
    if not args.placement_only:
        from .finish import run
        run(args,model,x,z,rs,zs,m,photo,lot,buildings,keep)


if __name__ == '__main__':
    main()
