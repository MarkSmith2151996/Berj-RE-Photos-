"""Run line placement, natural marks and paint from a validated front handoff.

Two placement routes. By default the magnet merges the drone and aerial traces. With ``--aerial-first TRACE`` (off by default) that
same placement runs first, only to give the groups the photo can't prove somewhere to fall back on, and then ``onetoone.place`` lays
whole groups of the one-to-one aerial trace over one height surface. ``--follow-drone`` (off by default) adds its small correction,
and ``--keep-drone-trace`` and ``--keep-drone-symbols`` (off by default) hand line keep what only the drone shows.
The route never falls back to the other one: if a step fails, the command stops with that step's name. ``route.json`` records the
route, where the prior came from and the hash of every input; it is written last, so a folder without it holds no finished run of
this route.

``--clean-lot NAMES`` (off by default) cleans the lot once more after placement, with the handoff's wires and this run's own paint
layer (``lotclean``), and the painter then works on that picture instead of the front half's.
"""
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


def proven_groups(placement: Path, trace: Path) -> dict:
    """{status: groups}. Refuses a placement in which the photo proved no group: it would be the prior again."""
    groups = [g['status'] for g in load(placement / 'ledger.json')['groups']]
    if 'placed' not in groups:
        raise StageError(f'the photo proved none of the {len(groups)} groups of {trace}, so every line would be the earlier placement')
    return {k: groups.count(k) for k in sorted(set(groups))}


def lookup_trace(first: Path, aerial: Path | None, out: Path) -> Path:
    """The trace the marks step reads traced colours, rows and zones from. Lines kept from a prior made here carry the ids of
    ``aerial``, so its records are added; an id both traces use stays the one-to-one trace's."""
    from .natural.magnet import _records
    if aerial is None or sha(aerial) == sha(first):
        return first
    rows = _records(load(first))
    have = {str(r['id']) for r in rows}
    dump(out, dict(marks=[{k: r.get(k) for k in ('id', 'color', 'row', 'zone')}
                          for r in rows+[r for r in _records(load(aerial)) if str(r['id']) not in have]]))
    return out


def clear_outputs(out: Path, name: str) -> None:
    """Remove this command's own results from an earlier run, so that a step that fails cannot leave another route's picture behind."""
    for f in ('route.json', 'marks.json', 'marks_colour.json', 'placement/result.json', 'placement/ledger.json', 'placement/magnet_log.json',
              *(name+x for x in ('.png', '_2048.jpg', '_cuts.json', '_layers.json', '_paint_layer.png', '_standing_objects_layer.png',
                                 '_wires_layer.png'))):
        (out / f).unlink(missing_ok=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('handoff', 'camera', 'out', 'result', 'drone', 'aerial'):
        p.add_argument('--' + name, type=Path)
    p.add_argument('--aerial-first', type=Path, metavar='TRACE', help='off by default: place this one-to-one overhead trace as whole '
                   'groups on a height surface (lines/onetoone) instead of merging the two traces; --drone and --aerial then make the prior')
    p.add_argument('--prior', type=Path, metavar='RESULT', help='with --aerial-first, replay an old test: use this saved placement for the '
                   'groups the photo cannot prove instead of making one')
    p.add_argument('--follow-drone', action='store_true', help='off by default, with --aerial-first: a line 2 to 9 in beside its own drone '
                   'stroke, near or in the middle distance, bends gently onto it (lines/onetoone/follow.py)')
    p.add_argument('--keep-drone-trace', action='store_true', help='off by default, with --aerial-first and --line-keep: line keep also gets '
                   'the raw drone trace, and lists a copy of a placed line instead of drawing it (lines/onetoone/drone_only.py)')
    p.add_argument('--keep-drone-symbols', action='store_true', help='off by default, with --aerial-first and --line-keep: an arrow or symbol '
                   'only the drone shows is kept, whole, where the photo shows its paint and none is placed (same file)')
    p.add_argument('--clean-lot', type=Path, metavar='NAMES', help='off by default: after placement, clean the lot again with the wires and '
                   'the paint this run found (lines/lotclean) and paint on that picture; NAMES lists the permanent things in the photo')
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
    if (a.prior or a.follow_drone) and not a.aerial_first:
        p.error('--prior and --follow-drone belong to the --aerial-first route')
    more = [f for f, on in (('--keep-drone-trace', a.keep_drone_trace), ('--keep-drone-symbols', a.keep_drone_symbols)) if on]
    if more and not (a.aerial_first and a.line_keep):
        p.error(f'{" and ".join(more)}: only with --aerial-first and --line-keep')
    if a.aerial_first and a.result:
        p.error('--result is already placed; --aerial-first places lines. Use one of them')
    if a.clean_lot and a.slab:
        p.error('--clean-lot makes the clean photo and --slab gives one. Use one of them')
    missing = []
    for role in ('handoff', 'camera', 'out', 'result', 'drone', 'aerial', 'aerial_first', 'prior', 'slab', 'clean_lot', 'extra_pavement', 'paint_pavement'):
        value = getattr(a, role)
        name = '--' + role.replace('_', '-')
        required = role in ('handoff', 'camera', 'out') or (a.result is None and role in ('drone', 'aerial') and not (role == 'aerial' and a.prior))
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
        if a.clean_lot and 'wires' not in files:
            raise StageError('--clean-lot needs the wires of a newer handoff; make the handoff again')
        if a.slab and photo_record(a.slab)['frame'] != list(frame):
            raise StageError(f'--slab: frame does not match handoff: {a.slab}')
        for layer in (a.extra_pavement, a.paint_pavement):
            if layer:
                raster(layer, frame[::-1], None)
        if a.result and a.line_keep and load(a.result).get('line_keep'):
            # A placed result may already contain clipped vectors and a ground receipt. Don't
            # silently use that decision with a new hard/objects mask; require the original traces.
            raise StageError('--result already contains a line-keep ground receipt; use --drone and --aerial without --result to rebuild it from this handoff')
        if a.prior and a.prior.resolve().is_relative_to(out):
            raise StageError('--prior is inside --out, where this run would overwrite it; give a copy from elsewhere')
        if a.prior and load(a.prior).get('line_keep'):
            raise StageError('--prior already contains a line-keep ground receipt, so its lines were cut for another handoff; use a placement made without --line-keep')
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
    if a.aerial_first:
        clear_outputs(out, a.name or 'render')
    else:
        (out / 'route.json').unlink(missing_ok=True)        # it would describe an earlier run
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
        if a.aerial_first:
            step, prior = 'making the prior', a.prior
            sources = flags(drone=a.drone, aerial=a.aerial or a.aerial_first)
            if prior is None:
                run('magnet', *common, *reading, *sources, *flags(out=result.parent / 'prior'))
                prior = result.parent / 'prior' / 'result.json'
            inputs = dict(files, placement_lot=place, camera=a.camera, drone=a.drone, aerial=a.aerial, aerial_first=a.aerial_first, slab=a.slab,
                          extra_pavement=a.extra_pavement, paint_pavement=a.paint_pavement)
            receipt = dict(version=1, route='aerial-first', line_keep=a.line_keep, follow_drone=a.follow_drone,
                           prior=dict(source='given with --prior' if a.prior else 'made by this command with the magnet route, without line keep',
                                      path=str(prior), sha256=sha(prior)),
                           inputs={k: dict(path=str(v), sha256=sha(v)) for k, v in inputs.items() if v is not None},
                           handoff=dict(path=str(root / 'handoff.json'), sha256=sha(root / 'handoff.json')))
            if more:
                receipt['line_keep_also_gets'] = more
            step = 'placing the aerial trace'
            run('magnet', *common, *reading, *sources, *keep, *flags(aerial_first=a.aerial_first, prior=prior, out=result.parent),
                *(['--follow-drone'] if a.follow_drone else []), *more)
            receipt.update(groups=proven_groups(result.parent, a.aerial_first), result_sha256=sha(result),
                           trace_converted=load(result.parent / 'magnet_log.json')['summary'].get('trace_converted'))
            traces = flags(drone=a.drone, aerial=lookup_trace(a.aerial_first, None if a.prior else a.aerial, result.parent / 'lookup.json'))
            step = 'marks and paint'
        elif a.result is None:
            run('magnet', *common, *reading, *traces, *keep, *flags(out=result.parent))
        run('natural', 'magnet', *common, *reading, *traces, *keep, *flags(result=result, out=marks),
            *(['--neutral-paint'] if a.neutral_paint else []))
        def paint(slab, folder):
            run('natural', 'render', *common, *masks, *keep, *flags(marks=marks, slab=slab, out=folder,
                preset=a.preset, visibility=a.visibility, pavement_ground=a.pavement_ground, name=a.name,
                extra_pavement=a.extra_pavement, paint_pavement=a.paint_pavement), *(['--flat'] if a.flat else []))
        slab = a.slab or files['clean']
        if a.clean_lot:
            for end in ('.png', '_2048.jpg'):           # a cleaner that fails must not leave an earlier picture as the result
                (out / f"{a.name or 'render'}{end}").unlink(missing_ok=True)
            step, layer = 'cleaning the lot', out / 'lotclean' / 'layer'
            layer.mkdir(parents=True, exist_ok=True)
            paint(slab, layer)
            run('lotclean', *flags(front=front, wires=files['wires'], paint=layer / f"{a.name or 'render'}_paint_layer.png",
                                   names=a.clean_lot, out=out / 'lotclean'))
            step, slab = 'painting the cleaned lot', out / 'lotclean' / 'clean.png'
        paint(slab, out)
    except (subprocess.CalledProcessError, StageError) as error:
        if a.aerial_first:
            print(f'from_front: the aerial-first route failed while {step}: {error}\nThe other route was not used in its place.', file=sys.stderr, flush=True)
        return getattr(error, 'returncode', 0) or 1
    if a.aerial_first:
        dump(out / 'route.json', receipt)
    cuts = out / f"{a.name or 'render'}_cuts.json"
    if a.line_keep and cuts.is_file() and np.isin(cls, list(GROUND.values())).any():
        from .line_keep import name_painter_cuts
        doc = load(cuts)
        dump(cuts, dict(doc, painter=name_painter_cuts(doc['painter'], cls)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
