"""Plan private Fraser crop experiments and run one bounded subprocess per call."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
SHARED = Path('/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals')
X = SHARED / 'v3/fraser'
OUT = X / 'lane3'
BASE = ROOT / 'review/RE-002/V1.png'
ORIGINAL = ROOT / 'input/fraser/original.jpg'
SIZES = {'tight': 768, 'medium': 1024, 'wide': 1448}


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def centered(box, w, h):
    x, y, u, v = box
    a = max(0, min(5280 - w, (x + u - w) // 2))
    b = max(0, min(3956 - h, (y + v - h) // 2))
    return [a, b, a+w, b+h]


def contains(box, inner, margin=0):
    x, y, u, v = box
    a, b, c, d = inner
    return (max(0, a-margin) >= x and max(0, b-margin) >= y and
            min(5280, c+margin) <= u and min(3956, d+margin) <= v)


def plan():
    from .gpt_fill import dump

    source = X / 'lane1/inventory.json'
    reference = X / 'standin/inventory.json'
    expected = {i['id'] for i in load(reference)['items'] if i['decision'] == 'remove'}
    for p in (source, reference):
        if p.is_file():
            inv = load(p)
            items = dict((i['id'], dict(i, path=str(p.parent / i['mask'])))
                         for i in inv['items'] if i['decision'] == 'remove')
            if inv['frame'] == [5280, 3956] and set(items) == expected and all(Path(i['path']).is_file() for i in items.values()):
                break
    else:
        raise ValueError('No complete 41-item inventory')
    keep = next(k for k in (X/'lane2/keep_mask.png', X/'standin/keep_mask.png') if k.is_file())
    for i in items.values():
        i['sha256'] = digest(Path(i['path']))
        # Include the actual extent, even if a repaired mask reaches beyond the detector.
        import cv2
        mask = cv2.imread(i['path'], cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (3956, 5280):
            raise ValueError(f'Bad mask {i["path"]}')
        x, y, w, h = cv2.boundingRect(mask)
        a, b, c, d = i.get('grown_bbox', i['bbox'])
        i['extent'] = [min(x,a), min(y,b), max(x+w,c), max(y+h,d)] if w and h else [a,b,c,d]
    crops = []
    # Enumerate the centers of item pairs as possible shared windows, plus single-item centers.
    for size, w in SIZES.items():
        h = w * 3 // 4
        options = set()
        for a in items.values():
            for b in items.values():
                aa, bb = a['extent'], b['extent']
                merged = [min(aa[0],bb[0]), min(aa[1],bb[1]), max(aa[2],bb[2]), max(aa[3],bb[3])]
                options.add(tuple(centered(merged, w, h)))
        cover = {box: {i for i,k in items.items() if contains(box,k['extent'],12)} for box in options}
        pending = set(items)
        while pending:
            box = max(cover, key=lambda b: (len(cover[b] & pending), -b[1], -b[0]))
            ids = sorted(cover[box] & pending)
            if not ids:
                raise ValueError(f'{size}: no crop for {sorted(pending)}')
            pending.difference_update(ids)
            crops.append({'crop_id': f'{size}-{len(crops)+1:02}', 'size':size, 'bbox':list(box), 'items_covered':ids})
    doc = {'schema_version':1, 'frame':[5280,3956], 'base':str(BASE), 'base_sha256':digest(BASE),
           'original_sha256':digest(ORIGINAL), 'inventory':str(p), 'inventory_sha256':digest(p),
           'keep':str(keep), 'keep_sha256':digest(keep), 'items':items, 'crops':crops}
    dump(OUT/'plan.json', doc)
    print(f'{p}: {len(items)} items, {len(crops)} crops, {3*len(crops)} planned calls', flush=True)


def worker(cid, variant, rep=1):
    import cv2
    import numpy as np
    from .gpt_fill import dump, generate, read

    cv2.setNumThreads(1)
    plan = load(OUT/'plan.json')
    crop = next(c for c in plan['crops'] if c['crop_id']==cid)
    if digest(BASE) != plan['base_sha256'] or digest(Path(plan['keep'])) != plan['keep_sha256']:
        raise ValueError('Pinned base or keep mask changed')
    x,y,u,v = crop['bbox']
    union = np.zeros((v-y,u-x), np.uint8)
    for iid in crop['items_covered']:
        item = plan['items'][str(iid)]
        path = Path(item['path'])
        if digest(path) != item['sha256']:
            raise ValueError(f'Pinned item mask changed: {iid}')
        union |= read(path, cv2.IMREAD_GRAYSCALE)[y:v,x:u]
    # The input can show the full removal silhouettes; the output composite
    # will clip these against the keep mask.
    row = generate(BASE, [dict(crop,box=crop['bbox'], mask=union,output_dir=OUT/'candidates',replicate=rep)],variant,1)[0]
    folder = OUT/'candidates'/cid/f'{variant}-{rep:02}'
    dump(folder/'result.json', row)
    print(cid, variant, rep, 'registered' if row['registered'] else row['blocked'], flush=True)


def batch(workers, extra=False):
    doc = load(OUT/'plan.json')
    jobs = [(c['crop_id'], v,1) for v in 'abc' for c in doc['crops']]
    if extra:
        # RE-009 found corral risk around #36; dense rows and the foreground
        # cluster are separately targeted. First replenish weak registered coverage.
        counts = Counter()
        for crop in doc['crops']:
            for p in (OUT/'candidates'/crop['crop_id']).glob('?-01/result.json'):
                if load(p).get('registered'):
                    counts.update(crop['items_covered'])
        hard = {34,35,36,41,42,43,44,62,63,64,65,71}
        priority = sorted(doc['crops'], key=lambda c:(
            -sum(counts[i]<3 for i in c['items_covered']),
            -len(hard.intersection(c['items_covered'])), c['size']=='tight',c['crop_id']))
        jobs = [(c['crop_id'],v,2) for c in priority[:6] for v in 'bc']
        from .gpt_fill import dump
        dump(OUT/'extra-plan.json',{'jobs':jobs,'prior_registered_coverage':dict(counts),'priority_items':sorted(hard)})
    existing = list((OUT/'candidates').glob('*/*/raw.receipt.json'))
    used = 1 + sum(max(1,len(load(p)['tool_calls'])) for p in existing)
    pending = [j for j in jobs if not (OUT/'candidates'/j[0]/f'{j[1]}-{j[2]:02}'/'raw.receipt.json').is_file()]
    if used + len(pending) > 200:
        raise ValueError('Attempt budget would exceed 200 including the canary')
    def one(job):
        cid, v, rep = job
        folder = OUT/'candidates'/cid/f'{v}-{rep:02}'
        if (folder/'result.json').exists() or (folder/'raw.receipt.json').exists():
            return
        proc = subprocess.run([sys.executable, '-B', '-m', __spec__.name, 'worker', cid, v, '--rep',str(rep)], stdin=subprocess.DEVNULL)
        if proc.returncode:
            print('worker failed', job, proc.returncode, flush=True)
    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, pending))
    print(f'Matrix wall seconds: {time.monotonic()-t:.2f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('plan')
    b = sub.add_parser('batch'); b.add_argument('--workers', type=int, choices=range(1,9), default=8); b.add_argument('--extra',action='store_true')
    w = sub.add_parser('worker'); w.add_argument('cid'); w.add_argument('variant', choices='abc'); w.add_argument('--rep',type=int,default=1)
    args = parser.parse_args()
    if args.cmd=='plan':
        plan()
    elif args.cmd=='batch':
        batch(args.workers,args.extra)
    else:
        worker(args.cid, args.variant, args.rep)
