"""Score each registered plate on independent, keep-clipped item composites."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import statistics
import subprocess
import sys

from .run import BASE, ORIGINAL, OUT, ROOT, X, digest, load


def score_crop(cid, final=False, lane1=False):
    import cv2
    import numpy as np
    from .gpt_fill import dump, png, read
    from pipeline.v3.checks.identity import check_identity
    from pipeline.v3.checks.leftover import check_leftover

    cv2.setNumThreads(1)
    plan = load(OUT/'plan.json')
    crop = next(c for c in plan['crops'] if c['crop_id']==cid)
    if digest(BASE) != plan['base_sha256']:
        raise ValueError('Base changed')
    x,y,u,v = crop['bbox']
    base = read(BASE)
    box = crop['bbox']
    before = base[y:v,x:u]
    score_root = OUT/'lane1-rescore' if lane1 else OUT
    provenance = load(score_root/'scoring-inputs.json') if final or lane1 else {
        k:plan[k] for k in ('inventory','inventory_sha256','keep','keep_sha256')}
    inv = Path(provenance['inventory'])
    keep_path = Path(provenance['keep'])
    if digest(inv)!=provenance['inventory_sha256'] or digest(keep_path)!=provenance['keep_sha256']:
        raise ValueError('Pinned scoring input changed')
    keep = read(keep_path, cv2.IMREAD_GRAYSCALE)
    items = {i['id']: i for i in load(inv)['items'] if i['decision']=='remove'}
    loc_keep = keep[y:v,x:u]!=0
    cohort = keep.copy()
    for item in items.values():
        mask = read(inv.parent/item['mask'], cv2.IMREAD_GRAYSCALE)
        np.bitwise_or(cohort, mask, out=cohort)
    loc_cohort = cohort[y:v,x:u]!=0
    scores = {}
    for path in sorted((OUT/'candidates'/cid).glob('*/result.json')):
        row = load(path)
        if not row.get('registered'):
            continue
        plate = read(Path(row['registered']))
        for iid in crop['items_covered']:
            if lane1 and iid not in items:
                continue
            d = (score_root/cid/path.parent.name if lane1 else path.parent)/f'item-{iid:02}'
            d.mkdir(parents=True,exist_ok=True)
            if iid not in items:
                dump(d/'score.json', {'item_id':iid, 'blocked':'Not a remove item in scoring inventory', **provenance})
                continue
            item = items[iid]
            mask_path = inv.parent/item['mask']
            mask = read(mask_path, cv2.IMREAD_GRAYSCALE)
            # The inventory mask is the un-clipped grown silhouette. Keep
            # subtraction limits edits but must not hide residual fragments.
            envelope = mask
            local_env = envelope[y:v,x:u]
            local = mask[y:v,x:u]
            allowed = (local != 0) & ~loc_keep
            rec = {'item_id':iid, 'variant':row['variant'], 'size':crop['size'], 'n':row['n'],
                   'crop_id':cid, 'group':'single' if sum(j['cluster_id']==item['cluster_id'] for j in items.values())==1 else 'row/cluster',
                   'mask':str(mask_path), 'mask_sha256':digest(mask_path), **provenance}
            if not allowed.any() or np.count_nonzero(mask) != np.count_nonzero(local):
                dump(d/'score.json', dict(rec, blocked='Empty/clipped authorization in this crop'))
                continue
            ring = (cv2.dilate(local_env,np.ones((49,49),np.uint8)) != 0) & (local_env==0) & ~loc_cohort
            ring &= (cv2.dilate(local_env,np.ones((9,9),np.uint8))==0)
            delta = np.clip(np.median(before[ring].astype(float)-plate[ring],axis=0),-40,40) if ring.sum()>=64 else np.zeros(3)
            alpha = np.minimum(1, cv2.distanceTransform(local,cv2.DIST_L2,5)[allowed]/4)[:,None]
            after = before.copy()
            fill = np.clip(plate[allowed].astype(float)+delta,0,255)
            after[allowed] = np.rint(before[allowed]*(1-alpha)+fill*alpha).astype(np.uint8)
            composite = base.copy()
            composite[y:v,x:u] = after
            identity = check_identity(base, composite, [mask], keep, d/'identity')
            leftover = check_leftover(composite, envelope, d/'leftover', item_id=iid, ring_exclude=cohort)
            m = leftover['metrics']
            a,b,c,e = m['bbox']
            detail = d/'detail.png'; ref = d/'source.png'
            png(detail, composite[b:e,a:c]); png(ref, base[b:e,a:c])
            rec.update(identity=identity, leftover=leftover, color_offset_bgr=delta.tolist(), ring_pixels=int(ring.sum()),
                       review=str(detail.relative_to(OUT)), source=str(ref.relative_to(OUT)),
                       protected_overlap_pixels=int(np.count_nonzero((local!=0)&loc_keep)))
            comps = m.get('largest_component_px', 1e9)
            rec['rank_key'] = [not identity['pass'], not leftover['pass'], len(m.get('failed_limits',[])) if 'failed_limits' in m else 6,
                               comps/max(1,m.get('envelope_pixels',1)), m.get('low_band_abs_p95',1e9)]
            dump(d/'score.json', rec)
            scores[iid] = scores.get(iid,0)+1
    print(cid, scores, flush=True)


def index():
    from .gpt_fill import dump
    plan = load(OUT/'plan.json')
    results = {'schema_version':1,'frame':plan['frame'],'inputs':{k: v for k,v in plan.items() if k not in ('items','crops')}, 'crops':[]}
    if (OUT/'scoring-inputs.json').exists():
        results['scoring_inputs']=load(OUT/'scoring-inputs.json')
    coverage = {i:[] for i in plan['items']}
    calls = []
    statuses = Counter()
    for crop in plan['crops']:
        folder = OUT/'candidates'/crop['crop_id']
        entry = dict(crop, candidates=[])
        results['crops'].append(entry)
        for gen in sorted(folder.glob('*/raw.receipt.json')):
            receipt = load(gen)
            calls.append(receipt)
            d = gen.parent
            v, n = d.name.split('-')
            rec = {'variant':v,'n':int(n),'receipt':str(gen.relative_to(OUT)), 'per_item_scores':[]}
            entry['candidates'].append(rec)
            if (d/'result.json').is_file():
                row = load(d/'result.json')
                if row.get('registered'):
                    rec.update(path=str(Path(row['registered']).relative_to(OUT)),registration=row['registration'])
                else:
                    rec['blocked']=row['blocked']
            else:
                rec['blocked']='No worker result'
            statuses[rec.get('blocked','registered').split(':')[0]] += 1
            for score in sorted(d.glob('item-*/score.json')):
                obj = load(score)
                rec['per_item_scores'].append(obj)
                if 'rank_key' in obj:
                    coverage[str(obj['item_id'])].append(obj)
    canary = OUT/'canary/plate.receipt.json'
    if canary.is_file():
        calls.append(load(canary))
    for rows in coverage.values():
        rows.sort(key=lambda r:(r['rank_key'],r['variant'],r['crop_id']))
    wins = Counter(f"{r[0]['group']} / {r[0]['variant']} / {r[0]['size']}" for r in coverage.values() if r)
    summary = {'imagegen_sessions':len(calls), 'actual_logged_imagegen_calls':sum(len(r['tool_calls']) for r in calls),
               'verbatim_calls':sum(c['verbatim'] for r in calls for c in r['tool_calls']),
               'accepted_sessions':sum(r['accepted'] for r in calls), 'sum_session_seconds':sum(r['seconds'] for r in calls),
               'median_session_seconds':statistics.median([r['seconds'] for r in calls]) if calls else None,
               'plate_statuses':dict(statuses), 'score_count':sum(map(len,coverage.values())),
               'coverage':{i:len(rows) for i,rows in coverage.items()},
               'numeric_wins':dict(wins), 'numeric_pass_items':[i for i,r in coverage.items() if any(x['identity']['pass'] and x['leftover']['pass'] for x in r)],
               'base_unchanged':digest(BASE)==plan['base_sha256'], 'original_unchanged':digest(ORIGINAL)==plan['original_sha256']}
    dump(OUT/'ranked.json',coverage)
    dump(OUT/'candidates.json',results)
    dump(OUT/'summary.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action', choices=['all','crop','index','lane1']); p.add_argument('cid',nargs='?'); p.add_argument('--final', action='store_true'); p.add_argument('--lane1',action='store_true')
    p.add_argument('--workers',type=int,choices=range(1,5),default=3)
    a=p.parse_args()
    if a.action in ('all','lane1'):
        from .gpt_fill import dump
        check = subprocess.run([sys.executable, '-B', str(ROOT/'pipeline/v3/checks/verify_lock.py'),
                                str(X/'checks.lock.json'), '--out-dir', str(OUT/'lock')])
        if check.returncode:
            print('Check lock verification did not pass; results are diagnostic.', flush=True)
        if a.action=='lane1':
            plan = load(OUT/'plan.json')
            inv, keep = X/'lane1/inventory.json', X/'lane2/keep_mask.png'
            ids = {i['id'] for i in load(inv)['items'] if i['decision']=='remove'}
            root = OUT/'lane1-rescore'; root.mkdir(exist_ok=True)
            dump(root/'scoring-inputs.json', {'inventory':str(inv),'inventory_sha256':digest(inv),
                 'keep':str(keep),'keep_sha256':digest(keep),'lock_verified':check.returncode==0})
        elif a.final:
            plan = load(OUT/'plan.json')
            inv = X/'lane1/inventory.json'
            if not inv.is_file() or not all((inv.parent/i['mask']).is_file() for i in load(inv)['items'] if i['decision']=='remove'):
                inv = Path(plan['inventory'])
            keep = X/'lane2/keep_mask.png'
            if not keep.is_file():
                keep = Path(plan['keep'])
            dump(OUT/'scoring-inputs.json', {'inventory':str(inv), 'inventory_sha256':digest(inv),
                 'keep':str(keep), 'keep_sha256':digest(keep), 'lock_verified':check.returncode==0})
        def one(c):
            cmd = [sys.executable,'-B','-m',__spec__.name,'crop',c['crop_id'],*(['--final'] if a.final else []),
                   *(['--lane1'] if a.action=='lane1' else [])]
            proc = subprocess.run(cmd)
            if proc.returncode:
                print(f"Scoring blocked for {c['crop_id']}: exit {proc.returncode}",flush=True)
        crops = load(OUT/'plan.json')['crops']
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(one,[c for c in crops if a.action!='lane1' or ids.intersection(c['items_covered'])]))
        if a.action=='lane1':
            rows = [load(p) for p in sorted(root.glob('*/*/item-*/score.json'))]
            eligible = [r for r in rows if 'rank_key' in r]
            summary = {'coverage':{i:sum(r['item_id']==i for r in eligible) for i in sorted(ids)},
                       'held_legacy_ids': sorted(set(map(int,plan['items']))-ids),
                       'numeric_pass_ids':sorted({r['item_id'] for r in eligible if r['identity']['pass'] and r['leftover']['pass']}),
                       'blocked_count':len(rows)-len(eligible),'per_item_scores':rows}
            dump(root/'summary.json',summary)
            print({k:v for k,v in summary.items() if k!='per_item_scores'},flush=True)
        else:
            index()
    elif a.action=='crop':
        score_crop(a.cid,a.final,a.lane1)
    else:
        index()
