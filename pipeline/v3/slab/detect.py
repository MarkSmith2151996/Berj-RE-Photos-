"""Vehicle and person instances from the existing YOLO segmentation weights.

Runs native tiles over the lot's bounding band on every supplied photo (dusk
original and daylight), then merges tile and photo duplicates into instances.
Run as its own bounded subprocess: `python -m pipeline.v3.slab.detect ...`.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from . import common as c

COCO_TEMPORARY = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
TILE = 1792


def starts(lo: int, hi: int, size: int, overlap: float):
    if hi - lo <= size:
        return [max(0, min(lo, hi - size))]
    step = int(size * (1 - overlap))
    out = list(range(lo, hi - size, step)) + [hi - size]
    return sorted(set(out))


def run(images, lot, weights, dest: Path, threads: int = 6, progress=None) -> dict:
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(threads)
    cv.setNumThreads(threads)
    model = YOLO(str(weights))
    h, w = lot.shape
    x0, y0, x1, y1 = c.bbox(lot, pad=TILE // 8)
    tiles = [(x, y) for y in starts(y0, y1, TILE, .35) for x in starts(x0, x1, TILE, .35)]
    rows = []
    started = time.monotonic()
    for k, (name, path) in enumerate(images):
        frame = c.read(path)
        if frame.shape[:2] != lot.shape:
            raise ValueError(f'{path} does not match the lot frame')
        for j, (x, y) in enumerate(tiles):
            tile = frame[y:y + TILE, x:x + TILE]
            if not lot[y:y + TILE, x:x + TILE].any():
                continue
            r = model.predict(tile, imgsz=TILE, device='cpu', conf=.13, classes=list(COCO_TEMPORARY),
                              retina_masks=True, verbose=False)[0]
            if r.masks is not None:
                for m, b in zip(r.masks.data.cpu().numpy(), r.boxes):
                    m = m.astype(bool)
                    box = c.bbox(m)
                    if box is None:
                        continue
                    bx, by, br, bb = box
                    clipped = bx < 3 or by < 3 or br > tile.shape[1] - 4 or bb > tile.shape[0] - 4
                    rows.append(dict(source=name, cls=COCO_TEMPORARY[int(b.cls[0])], conf=float(b.conf[0]),
                                     box=[bx + x, by + y, br + x, bb + y], clipped=bool(clipped),
                                     mask=m[by:bb, bx:br]))
            if progress:
                progress(f'{name}: tile {j + 1}/{len(tiles)}, {len(rows)} raw detections')
    # Merge duplicates: tile overlaps and the same object seen in both photos.
    rows.sort(key=lambda q: (q['clipped'], -q['conf']))
    labels = np.zeros((h, w), np.uint16)
    instances = []
    for q in rows:
        x, y, r, b = q['box']
        view = labels[y:b, x:r]
        hit = view[q['mask']]
        area = int(q['mask'].sum())
        ids, counts = np.unique(hit[hit > 0], return_counts=True)
        target = None
        if len(ids):
            best = int(np.argmax(counts))
            other = instances[int(ids[best]) - 1]
            if counts[best] > .45 * min(area, other['pixels']):
                target = other
        if target is None:
            target = dict(id=len(instances) + 1, cls=q['cls'], conf=q['conf'], sources=[], pixels=0,
                          box=list(q['box']))
            instances.append(target)
        view[q['mask'] & (view == 0)] = target['id']
        if q['source'] not in target['sources']:
            target['sources'].append(q['source'])
        target['conf'] = max(target['conf'], q['conf'])
        tb = target['box']
        target['box'] = [min(tb[0], x), min(tb[1], y), max(tb[2], r), max(tb[3], b)]
        target['pixels'] = int((labels[target['box'][1]:target['box'][3], target['box'][0]:target['box'][2]] == target['id']).sum())
    # Keep confident detections, or weaker ones that both photos agree on.
    keep = np.zeros(len(instances) + 1, bool)
    for t in instances:
        t['accepted'] = bool(t['conf'] >= .30 or (t['conf'] >= .13 and len(t['sources']) >= min(2, len(images))))
        inside = lot[t['box'][1]:t['box'][3], t['box'][0]:t['box'][2]] & \
            (labels[t['box'][1]:t['box'][3], t['box'][0]:t['box'][2]] == t['id'])
        t['lot_pixels'] = int(inside.sum())
        keep[t['id']] = t['accepted']
    dest.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(dest / 'instances.png'), labels)
    c.dump(dest / 'instances.json', dict(weights=str(weights), weights_sha256=c.sha(weights), tile=TILE,
                                         seconds=round(time.monotonic() - started, 1), images=[n for n, _ in images],
                                         instances=instances))
    return dict(instances=len(instances), accepted=int(keep.sum()))


def load_instances(dest: Path):
    labels = cv.imread(str(dest / 'instances.png'), cv.IMREAD_UNCHANGED)
    return labels, c.load(dest / 'instances.json')['instances']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', action='append', required=True, help='name=path, repeatable')
    p.add_argument('--lot', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--threads', type=int, default=6)
    a = p.parse_args()
    images = [(s.split('=', 1)[0], Path(s.split('=', 1)[1])) for s in a.image]
    lot = c.read_mask(a.lot)
    progress = c.Progress(a.out / 'progress.json')
    progress.mark('detect', 'running')
    result = run(images, lot, a.weights, a.out, a.threads, progress=lambda m: progress.note('detect', m))
    progress.mark('detect', 'done', **result)
    print(result)


if __name__ == '__main__':
    main()
