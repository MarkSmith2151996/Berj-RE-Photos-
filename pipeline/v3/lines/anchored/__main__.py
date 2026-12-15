"""Anchored local camera correction CLI.

fit:   python -m pipeline.v3.lines.anchored fit --photo P --camera C --drone D --aerial A --out CORRECTION.json
       [--retraces F] [--map --lot --objects --wires --hard MASKS] [--magnet-log LOG] [--protect POLY.json]
       [--outline POLY.json] [--settings JSON] [--magnet-settings JSON] [--fits CACHE.json]
apply: python -m pipeline.v3.lines.anchored apply --correction CORRECTION.json --camera C --aerial IN --out OUT
       [--where KEY=VALUE ...]

The aerial input to ``fit`` is a metric ``marks`` document in its registered frame (before any drone-based
placement). ``--magnet-log`` excludes that run's held-out drone strokes from anchor measurement so the
magnet's held-out distance stays independent. ``--protect`` is a ground-feet polygon whose anchors may not get
worse. Finishing a screenshot trace lives in ``python -m pipeline.v3.lines.anchored.finish``.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from shapely.geometry import shape as as_shape

from ..grade.ballot import put, take
from ..magnet.__main__ import camera
from ..magnet.align import Settings as MagnetSettings
from ..magnet.evidence import PaintMap
from ..magnet.io import read_lines, retraces
from . import camera as cam


def paint_evidence(photo, ground, s, paths):
    """The magnet's pavement-gated strip evidence with the same hidden layers (vehicles, fixtures, objects, wires)."""
    dims = photo.shape[:2]
    if not any(paths.values()):
        return PaintMap(photo, ground, None, s)
    from ...slab.common import CLASSES, CODE
    from ..autotrace.paint import blocked_masks

    def layer(path, default=0):
        if path is None:
            return np.full(dims, default, np.uint8)
        m = cv.imread(str(path), cv.IMREAD_UNCHANGED)
        if m is None:
            raise FileNotFoundError(path)
        return m

    cls = layer(paths['map'], CODE['pavement'])
    if cls.ndim == 3:
        rgb, cls = cls[:, :, :3], np.zeros(dims, np.uint8)
        for code, _, _, color in CLASSES:
            cls[np.all(rgb == color[::-1], axis=-1)] = code

    def alpha(path, default=0):
        m = layer(path, default)
        return m[:, :, -1] if m.ndim == 3 else m

    lot, objects, wires, hard = alpha(paths['lot'], 255) > 0, alpha(paths['objects']), alpha(paths['wires']), alpha(paths['hard']) > 0
    block = blocked_masks((0, 0, dims[1], dims[0]), cls, wires, objects)
    hidden = hard | np.logical_or.reduce(list(block.values())) | (cls == CODE['ground_fixture'])
    return PaintMap(photo, ground, None, s, (lot, hidden))


def run_fit(a):
    s = cam.Settings(**take(a.settings)) if a.settings else cam.Settings()
    ms = MagnetSettings(**take(a.magnet_settings)) if a.magnet_settings else MagnetSettings()
    ground = camera(a.camera)
    photo = cv.imread(str(a.photo))
    if photo is None:
        raise FileNotFoundError(a.photo)
    evidence = paint_evidence(photo, ground, ms, dict(map=a.map, lot=a.lot, objects=a.objects, wires=a.wires, hard=a.hard))
    drone = read_lines(take(a.drone), 'drone')
    if a.retraces:
        drone += retraces(take(a.retraces))
    aerial = read_lines(take(a.aerial), 'aerial')
    exclude = frozenset(take(a.magnet_log)['held_out_ids']) if a.magnet_log else frozenset()
    raw = take(a.drone)
    visibility = {str(r['id']): r.get('visibility') for r in raw.get('lines', [])}
    if a.fits and a.fits.exists():
        fits = take(a.fits)
    else:
        fits = cam.group_fits(drone, aerial, evidence, ms, s, exclude)
        if a.fits:
            put(a.fits, fits)
    anchors, sl = cam.stroke_anchors(drone, aerial, evidence, fits, ms, s, exclude, visibility)
    protect = as_shape(take(a.protect)) if a.protect else None
    fld, report = cam.fit(anchors, s, protect)
    extra = dict(group_ledger=fits, stroke_ledger=sl, inputs={k: str(v) for k, v in vars(a).items() if v is not None and k != 'func'},
                 magnet_settings=asdict(ms), excluded_drone_ids=len(exclude))
    if a.outline:
        outline = as_shape(take(a.outline))
        xs, ys, d = cam.grid(fld, outline, s)
        n = np.linalg.norm(d, axis=-1)
        extra['map'] = dict(xs_ft=xs.round(3).tolist(), ys_ft=ys.round(3).tolist(), disp_ft=d.round(3).tolist(),
                            max_ft=round(float(n.max()), 3), cells_over_half_ft=int((n > .5).sum()))
    cam.save(a.out, anchors, report, s, extra)
    print(json.dumps(dict(anchors=Counter(x.kind for x in anchors), areas=[(r['area'], r['anchors'], r['before_ft'], r['after_ft'], r['keep'])
                                                                          for r in report['areas']],
                          protected=report['protected']), default=str), flush=True)


def run_apply(a):
    fld, _ = cam.load(a.correction)
    ground = camera(a.camera)
    doc = take(a.aerial)
    where = [w.split('=', 1) for w in a.where or []]
    select = (lambda m: any(str(m.get(k)) == v for k, v in where)) if where else (lambda m: True)
    marks, moved = cam.warp_marks(doc['marks'], fld, ground.to_photo, select, a.mode)
    put(a.out, {**doc, 'marks': marks, 'camera_correction': dict(file=str(a.correction), mode=a.mode, moved=moved)})
    v = np.array(list(moved.values()) or [0.])
    print(json.dumps(dict(selected=len(moved), max_ft=round(float(v.max()), 3), median_ft=round(float(np.median(v)), 3))))


def main():
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fit')
    for name in ('photo', 'camera', 'drone', 'aerial', 'out'):
        f.add_argument('--'+name, required=True, type=Path)
    for name in ('retraces', 'map', 'lot', 'objects', 'wires', 'hard', 'magnet-log', 'protect', 'outline', 'settings',
                 'magnet-settings', 'fits'):
        f.add_argument('--'+name, type=Path)
    f.set_defaults(func=run_fit)
    ap = sub.add_parser('apply')
    for name in ('correction', 'camera', 'aerial', 'out'):
        ap.add_argument('--'+name, required=True, type=Path)
    ap.add_argument('--where', nargs='*', help='KEY=VALUE: warp only marks with any of these values')
    ap.add_argument('--mode', choices=('group', 'point'), default='group',
                    help='group: each group moves rigidly by its support-weighted field value; point: per vertex')
    ap.set_defaults(func=run_apply)
    a = p.parse_args()
    a.func(a)


if __name__ == '__main__':
    main()
