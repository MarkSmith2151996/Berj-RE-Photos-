"""Publish temporary Fraser v3 inputs from frozen RE-007 artifacts."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

W, H, GROW = 5280, 3956, 15


def load(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != (H, W) or image.dtype != np.uint8:
        raise ValueError(f'expected full-frame 8-bit plane: {path}')
    return image


def save(path: Path, mask: np.ndarray) -> None:
    if not cv2.imwrite(str(path), mask, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(path)


def build(old: Path, dest: Path) -> None:
    rows = [r for r in json.loads((old / 'gated-inventory.json').read_text())
            if r['decision'] == 'remove']
    if len(rows) != 41 or len({r['number'] for r in rows}) != 41:
        raise ValueError('not the frozen 41-item removal cohort')
    masks = dest / 'masks'
    masks.mkdir(parents=True, exist_ok=True)
    snapped = {r['number']: r for r in json.loads((old / 'sam/snapped-inventory.json').read_text())}
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    items = []
    for row in sorted(rows, key=lambda r: r['number']):
        i, bbox = row['number'], row['box']
        sam = snapped[i]
        local = cv2.imread(str(old / 'sam' / Path(sam['sam_mask']).name), cv2.IMREAD_UNCHANGED)
        x, y = sam['sam_origin']
        if local is None or local.ndim != 2 or local.dtype != np.uint8 or not local.any():
            raise ValueError(f'invalid SAM mask for item {i}')
        h, w = local.shape
        if not (0 <= x <= W-w and 0 <= y <= H-h):
            raise ValueError(f'SAM mask outside frame for item {i}')
        shadow = load(old / 'shadow-proposals' / f'{i:02d}.png')
        union = np.uint8(shadow != 0) * 255
        union[y:y+h, x:x+w] |= np.uint8(local != 0) * 255
        grown = cv2.dilate(union, kernel)
        x, y, w, h = cv2.boundingRect(grown)
        a, b, c, d = bbox
        grown_box = [min(x, max(0, a-GROW)), min(y, max(0, b-GROW)),
                     max(x+w, min(W, c+GROW)), max(y+h, min(H, d+GROW))]
        name = f'masks/item_{i}.png'
        save(dest / name, grown)
        items.append({'id': i, 'bbox': bbox, 'grown_bbox': grown_box,
                      'class': row['class'], 'mask': name, 'decision': 'remove'})
    parent = {r['id']: r['id'] for r in items}

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for j, first in enumerate(items):
        a, b, c, d = first['grown_bbox']
        for second in items[j+1:]:
            x, y, u, v = second['grown_bbox']
            if max(a, x) <= min(c, u) and max(b, y) <= min(d, v):
                p, q = root(first['id']), root(second['id'])
                parent[max(p, q)] = min(p, q)
    for item in items:
        item['cluster_id'] = root(item['id'])
    meta = json.loads((old / 'masks/ade-0-0.meta.json').read_text())
    names = {'pole', 'signboard', 'fence', 'railing', 'streetlight'}
    ids = {name: int(i) for i, name in meta['labels'].items() if name in names}
    if ids.keys() != names:
        raise ValueError(f'missing ADE labels: {names - ids.keys()}')
    labels = load(old / 'masks/semantic-labels.png')
    keep = np.isin(labels, list(ids.values()))
    sources = ['mask-protected.png', 'mask-no_touch.png', 'on-top-protection.png',
               'source-wires.png', 'visible-parking-markings.png', 'visible-pavement-condition.png']
    for name in sources:
        keep |= load(old / 'protection' / name) != 0
    save(dest / 'keep_mask.png', np.uint8(keep) * 255)
    info = {'schema_version': 1, 'frame': [W, H], 'source': 'RE-007', 'growth_px': GROW,
            'keep_sources': sources, 'ade_keep_ids': ids, 'items': items}
    tmp = dest / 'inventory.json.tmp'
    tmp.write_text(json.dumps(info, indent=2) + '\n')
    tmp.replace(dest / 'inventory.json')
    print(f'{len(items)} items, {len({r["cluster_id"] for r in items})} clusters, {np.count_nonzero(keep)} keep pixels')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('re007', type=Path)
    parser.add_argument('standin', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    build(args.re007, args.standin)
