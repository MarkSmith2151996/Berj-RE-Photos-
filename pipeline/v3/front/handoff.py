"""Package a finished front run without changing it or launching a model.

    python -m pipeline.v3.front.handoff --run PRIVATE_RUN --out PRIVATE_HANDOFF
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

from .common import FOLDERS, Run, StageError, dump, image, inside_repo, load, sha, write, write_mask
from ..slab.common import CODE

VERSION = 1
BINARY = 'PNG uint8 binary 0/255'
LABELS = 'PNG uint8 slab class codes'


def raster(path: Path, shape: tuple[int, int], values: tuple | None = (0, 255)) -> np.ndarray:
    data = image(path, cv.IMREAD_UNCHANGED)
    if data.shape != shape or data.dtype != np.uint8:
        raise StageError(f'{path}: expected single-channel uint8, frame {shape[::-1]}; got {data.shape}, {data.dtype}')
    if values is not None and not np.isin(np.unique(data), values).all():
        raise StageError(f'{path}: unexpected pixel values; expected only {values}')
    return data


def photo_record(path: Path) -> dict:
    with Image.open(path) as im:
        frame = ImageOps.exif_transpose(im).size if im.getexif().get(274, 1) in (5, 6, 7, 8) else im.size
        return dict(path=str(path), sha256=sha(path), frame=list(frame), format=f'{im.format} {im.mode}')


def convert(lot, paint, body, shadow, grass, building, concrete, parts, covers, pads, wheel_stops, kept):
    """Resolve only disagreements the native run has evidence for; don't grow paint into its surroundings."""
    edges = parts == 3
    # A colour-map edge is not exact in the native raster. Where it crosses a
    # native stripe, leave edge cells to the existing line tool's own evidence
    # check. Do not grow the paint class or open a confirmed kept edge.
    cell = max(1, int(np.ceil(lot.shape[1] / 2048)))
    near_paint = cv.dilate(paint.astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*cell+1, 2*cell+1))) > 0
    ambiguous_edge = concrete & ~lot & ~paint & near_paint & ~edges & ~grass & ~building & ~wheel_stops
    hard = building | grass | wheel_stops | (edges & ~paint) | (concrete & ~lot & ~paint & ~ambiguous_edge & ~pads)
    # A cover/drain is ground, not a standing object. A flat pad can carry visible paint.
    # The clear's appearance-consensus keep can also label fragments of hatching as
    # fixtures. Do not take a weak keep label over corroborating native lot paint.
    weak_keep = (parts == 4) & ~covers & ~pads & ~wheel_stops
    conflict = weak_keep & paint & ~hard & ~kept
    objects = ((parts == 1) | (parts == 2) | (weak_keep & ~conflict) | kept) & ~edges & ~wheel_stops
    unsure = (concrete & lot & ~paint & ~edges) | (edges & paint & ~grass & ~building) | conflict | ambiguous_edge
    cls = np.zeros(lot.shape, np.uint8)
    cls[lot] = CODE['pavement']
    cls[lot & shadow] = CODE['shadow']
    cls[paint] = CODE['paint']
    cls[body & (lot | paint)] = CODE['vehicle']
    cls[covers | (pads & ~paint)] = CODE['ground_fixture']
    cls[hard] = CODE['outside']
    cls[objects | wheel_stops] = CODE['fixture']
    return cls, hard, objects, unsure


def build(run: Path, out: Path, *, in_stage: bool = False) -> dict:
    run, out = run.resolve(), out.resolve()
    if inside_repo(out):
        raise StageError('--out must be a private folder outside the source repository')
    if run.is_relative_to(out) or (out.is_relative_to(run) and not (in_stage and out == run / FOLDERS['handoff'])):
        raise StageError('standalone handoff needs an output folder separate from the finished run')
    src = run / FOLDERS['photo']
    master = run / FOLDERS['condition'] / 'master.png'
    original = src / 'source.png'  # EXIF-upright, in the exact frame used for every mask
    lot_path = run / FOLDERS['masks'] / 'lot.png'
    absent = [str(p) for p in (master, original, lot_path) if not p.is_file()]
    if absent:
        raise StageError('missing required files: ' + ', '.join(absent))
    inputs, files = {}, {}
    missing = ['wires: the front half supplies no wire mask']
    files['clean'], files['original'] = photo_record(master), photo_record(original)
    for role in ('clean', 'original'):
        files[role]['sources'] = [files[role]['path']]
    frame = files['clean']['frame']
    shape = tuple(frame[::-1])
    if files['original']['frame'] != frame:
        raise StageError(f'{original}: frame {files["original"]["frame"]} does not match {master}: {frame}')

    def record(path, fmt, size=frame):
        key = str(path)
        inputs[key] = dict(path=key, sha256=sha(path), frame=size, format=fmt)
        return key

    # Record the original encoded file too, when the archived run has it.
    originals = sorted(p for p in src.glob('original.*') if p.is_file())
    if len(originals) == 1:
        raw = photo_record(originals[0])
        inputs[raw['path']] = raw
        files['original']['sources'] = [raw['path']]

    def read_mask(stage_name, name, values=(0, 255)):
        path = run / FOLDERS[stage_name] / (name + '.png')
        if not path.is_file():
            missing.append(str(path.relative_to(run)))
            return np.zeros(shape, np.uint8), []
        data = raster(path, shape, values)
        return data, [record(path, BINARY if values == (0, 255) else 'PNG uint8 front protection labels')]

    lot, lot_src = read_mask('masks', 'lot')
    masks = {k: read_mask('masks', k) for k in ('paint', 'body', 'shadow', 'grass', 'building', 'concrete', 'kept_objects')}
    parts, part_src = read_mask('clear', 'protected_parts', (0, 1, 2, 3, 4))
    keep, keep_src = read_mask('clear', 'keep')
    covers, pads, stops = (np.zeros(shape, bool) for _ in range(3))
    condition = run / FOLDERS['condition']
    feature_receipt = condition / 'features.json'
    feature_src = []
    if feature_receipt.is_file():
        feature_src.append(record(feature_receipt, 'JSON native feature boxes'))
        for row in load(feature_receipt):
            typ = row['type']
            if not row.get('verified') or typ not in ('concrete_pad', 'elongated_fixture', 'cover_or_drain'):
                continue
            feature = condition / 'feature_masks' / f"{row['id']}.png"
            if not feature.is_file():
                missing.append(str(feature.relative_to(run)))
                continue
            x, y, r, b = row['mask_box']
            if not (0 <= x < r <= frame[0] and 0 <= y < b <= frame[1]):
                raise StageError(f'{feature}: feature box lies outside {frame}')
            cut = np.s_[y:b, x:r]
            m = raster(feature, (b-y, r-x)) > 0
            feature_src.append(record(feature, BINARY + ' (box-local)', [r-x, b-y]))
            if typ == 'concrete_pad':
                pads[cut] |= m
            elif typ == 'elongated_fixture':
                stops[cut] |= m & ((keep[cut] > 0) | (parts[cut] == 4))
            else:
                covers[cut] |= m
    else:
        missing.append(str(feature_receipt.relative_to(run)))
    paint, body, shadow, grass, building, concrete, kept = [data > 0 for data, _ in masks.values()]
    cls, hard, objects, unsure = convert(lot > 0, paint, body, shadow, grass, building, concrete, parts, covers, pads, stops, kept)
    out.mkdir(parents=True, exist_ok=True)
    def sources(*names):
        return [p for k in names for p in masks[k][1]]

    for name, data, fmt, provenance in (
        ('lot', lot, BINARY, lot_src),
        ('map', cls, LABELS, lot_src + part_src + keep_src + feature_src + sources(*masks)),
        ('hard', hard, BINARY, lot_src + part_src + keep_src + feature_src + sources('paint', 'grass', 'building', 'concrete')),
        ('objects', objects, BINARY, part_src + keep_src + feature_src + sources('kept_objects', 'paint', 'grass', 'building', 'concrete') + lot_src),
        ('unsure', unsure, BINARY, lot_src + part_src + keep_src + feature_src + sources('concrete', 'paint', 'grass', 'building', 'kept_objects')),
    ):
        path = out / f'{name}.png'
        if path.is_symlink():
            raise StageError(f'refusing to overwrite linked output: {path}')
        (write_mask if data.dtype == bool else write)(path, data)
        files[name] = dict(path=path.name, sources=provenance, sha256=sha(path), frame=frame, format=fmt)
    receipt = dict(version=VERSION, front_run=str(run), frame=frame, files=files, inputs=inputs, missing=missing,
                   unsure=dict(pixels=int(unsure.sum()), reasons=['map concrete inside the final lot without native paint or a kept edge',
                                                                  'native paint overlaps a kept edge',
                                                                  'native paint overlaps an untyped clear keep',
                                                                  'coarse concrete edge is within one map cell of native paint']))
    dump(out / 'handoff.json', receipt)
    return receipt


def stage(run: Run) -> dict:
    out = run.out / FOLDERS['handoff']
    doc = build(run.out, out, in_stage=True)
    return dict(receipt=str((out / 'handoff.json').relative_to(run.out)), frame=doc['frame'], missing=doc['missing'])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    try:
        build(a.run, a.out)
    except (StageError, OSError, ValueError) as error:
        p.error(str(error))
    print(a.out / 'handoff.json')


if __name__ == '__main__':
    main()
