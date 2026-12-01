"""Run the private Fraser benchmark in bounded, fresh subprocesses."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from local_fill import FillBlocked, Pavement, _fill, crop_box, validate
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHARED = Path('/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals')
X = SHARED/'v3/fraser'
OUT = X/'lane4'
OLD = SHARED/'RE-007'
BASE = ROOT/'review/RE-002/V1.png'


def dump(path, value):
    staged = path.with_suffix('.tmp')
    staged.write_text(json.dumps(value, indent=2)+'\n')
    staged.replace(path)


def load(path, binary=False):
    a = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(path)
    if binary and (a.ndim != 2 or a.dtype != np.uint8 or np.any((a != 255) & (a != 0))):
        raise ValueError(f'not binary PNG: {path}')
    return a


def save(path, image):
    if not cv.imwrite(str(path), image, [cv.IMWRITE_PNG_COMPRESSION, 2]):
        raise OSError(path)


def report_case(folder, name, base, mask, keep, items, pavement):
    box = crop_box(mask, 56)
    x, y, u, v = box
    sl = np.s_[y:v, x:u]
    edit = cv.bitwise_and(mask, cv.bitwise_not(keep))
    row = {'case': name, 'items': items, 'bbox': list(box), 'mask_pixels': int(cv.countNonZero(mask)),
           'edit_pixels': int(cv.countNonZero(edit)), 'methods': {}}
    save(folder/'before.png', base[sl])
    save(folder/'envelope.png', mask[sl])
    save(folder/'edit.png', edit[sl])
    save(folder/'ring_eligible.png', pavement.valid[sl]*255)
    for method in ('patch', 'lama'):
        start = monotonic()
        try:
            if not edit.any():
                raise FillBlocked('keep pixels cover entire edit')
            result, evidence = _fill(base, edit, pavement, method)
            outside = np.any(result != base, axis=2) & (edit == 0)
            if outside.any():
                raise RuntimeError('fill modified unauthorized pixels')
            save(folder/f'{method}.png', result[sl])
            row['methods'][method] = {'status': 'generated', **evidence}
        except (ValueError, RuntimeError, OSError) as err:
            row['methods'][method] = {'status': 'blocked', 'reason': str(err)}
        row['methods'][method]['seconds'] = round(monotonic()-start, 3)
    dump(folder/'result.json', row)
    print(name, row['edit_pixels'], [(m, v['status'], v['seconds']) for m,v in row['methods'].items()], flush=True)


def worker(out, ids):
    import torch
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    cv.setNumThreads(2)
    config = json.loads((out/'inputs.json').read_text())
    base = load(BASE)
    keep = load(Path(config['keep']), True)
    labels = load(OLD/'masks/semantic-labels.png')
    classes = json.loads((OLD/'masks/ade-0-0.meta.json').read_text())['labels']
    # ADE road is a source-sample gate, not a required vehicle label.
    road = np.isin(labels, [int(k) for k, value in classes.items() if value in ('road', 'parking lot')])
    occupied = load(OLD/'object-bodies.png')
    masks_root = Path(config['inventory']).parent
    for item in config.get('retained', []):
        keep |= load(masks_root/item['mask'], True)
    excluded = keep | cv.dilate((occupied>0).astype(np.uint8)*255, np.ones((23,23), np.uint8))
    for item in config['items']:
        excluded |= load(masks_root/item['mask'], True)
    pavement = Pavement(base, road, excluded)
    lookup = {i['id']: i for i in config['items']}
    for name in ids:
        keys = config['groups'][name]
        mask = np.zeros(keep.shape, np.uint8)
        for i in keys:
            mask |= load(masks_root/lookup[i]['mask'], True)
        validate(base, mask)
        folder = out/name
        folder.mkdir(exist_ok=True)
        report_case(folder, name, base, mask, keep, keys, pavement)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=OUT/'benchmark')
    p.add_argument('--inventory', type=Path, default=X/'standin/inventory.json')
    p.add_argument('--keep', type=Path, default=X/'standin/keep_mask.png')
    p.add_argument('--worker', nargs='+')
    p.add_argument('--published-cohort', action='store_true')
    args = p.parse_args()
    if args.worker:
        worker(args.out, args.worker)
        return
    args.out.mkdir(exist_ok=True)
    frozen = {str(f): sha256(f.read_bytes()).hexdigest() for f in (BASE, ROOT/'input/fraser/original.jpg')}
    inventory = json.loads(args.inventory.read_text())
    items = [i for i in inventory['items'] if i['decision'] == 'remove']
    if (not items or (not args.published_cohort and len(items)!=41) or
            len({i['id'] for i in items}) != len(items) or inventory['frame'] != [5280,3956]):
        raise ValueError('unexpected removal cohort or frame')
    groups = {str(r['id']): [r['id']] for r in items}
    if not args.published_cohort:
        groups.update({'pair-27-28': [27,28], 'row-26-31': [26,27,28,29,30,31]})
    retained = [r for r in inventory['items'] if r['decision']!='remove'] if args.published_cohort else []
    dump(args.out/'inputs.json', {'inventory': str(args.inventory), 'keep': str(args.keep), 'source_sha256': frozen,
                                  'items': items, 'groups': groups, 'retained': retained})
    names = list(groups)
    failures = []
    for offset in range(0,len(names),5):
        chunk = names[offset:offset+5]
        rc = subprocess.run([sys.executable, __file__, '--out', str(args.out), '--worker', *chunk],
                            env={**os.environ, 'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'8'},
                            timeout=600, check=False).returncode
        if rc:
            failures.append({'cases': chunk, 'exit': rc})
    dump(args.out/'run.json', {'subprocess_failures': failures,
                              'source_hashes_unchanged': all(sha256(Path(p).read_bytes()).hexdigest()==h for p,h in frozen.items()),
                              'gpt_calls': 0})


if __name__ == '__main__':
    main()
