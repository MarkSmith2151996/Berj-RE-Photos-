"""Replay source PNGs, one subprocess/cohort. Emits private measurements only."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from .leftover import _measure, _score


COHORTS = ('controls','re008','re009a','re009b','gpt')
BASE = Path('review/RE-002/V1.png')


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def load(path, gray=False):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return im


def replay(x, cohort):
    cv2.setNumThreads(1)
    out = x/'round2'
    old = x.parents[1]
    base = load(BASE)
    kp, pp = out/'keep.png', out/'paint.png'
    keep, paint = load(kp,True), load(pp,True)
    assert keep.shape == paint.shape == base.shape[:2]
    rows = []

    def measure(name, box, patch, mask, source, mask_source, positive):
        a,b,c,d = box
        sl = np.s_[b:d,a:c]
        raw, meta, _, _ = _measure(base[sl],patch,mask,keep[sl],paint[sl])
        rows.append(dict(case=name, positive=positive, box=box, raw=raw, details=meta,
                         source=str(source), source_sha256=digest(source), mask=str(mask_source),
                         mask_sha256=digest(mask_source) if mask_source else None))

    if cohort == 'controls':
        box = [470,2110,570,2210]
        asphalt = base[2110:2210,470:570]
        mask = np.zeros(asphalt.shape[:2],np.uint8)
        cv2.ellipse(mask,(45,40),(18,12),0,0,360,255,-1)
        for positive in (True,False):
            patch = asphalt.copy()
            m = mask!=0
            patch[m] = np.roll(asphalt,7,axis=1)[m] if positive else np.clip(asphalt[m].astype(int)+40,0,255)
            measure('clean-asphalt-adjacent-texture' if positive else 'seam+40',box,patch,mask,BASE,None,positive)
    elif cohort == 'gpt':
        vision = read(x/'lane3/review/vision-summary.json')
        assert set(vision['vision_pass_ids']) == set('19 38 40 43 54 57 74'.split())
        boxes = {r['crop_id']:r['bbox'] for r in read(x/'lane3/candidates.json')['crops']}
        items = {str(r['id']):r for r in read(out/'lane1/items.json')}
        for i in vision['vision_pass_ids']:
            item = vision['items'][i]
            assert item['pass'] and items[i]['decision']=='remove'
            winner = Path(item['winner'])
            box = boxes[winner.parts[1]]
            a,b,c,d = box
            path = x/'lane3'/winner.parents[1]/'registered.png'
            mp = out/'removals'/f'{i}.png'
            mask = load(mp,True)
            assert mask.shape == keep.shape and np.count_nonzero(mask)==np.count_nonzero(mask[b:d,a:c])
            measure(f'GPT-{i}',box,load(path),mask[b:d,a:c],path,mp,True)
    else:
        cases = []
        re8, re9 = old/'RE-008',old/'RE-009'
        if cohort == 're008':
            for r in read(re8/'fill-results.json'):
                p = r.get('selected_path') or min(r['candidates'],key=lambda c:c['ghost_check']['score'])['path']
                cases.append((f'group-{r["number"]:02}',r['box'],Path(p),Path(r['crop_mask'])))
        elif cohort == 're009a':
            cases_a = read(re9/'A/attempts.json') + [dict(attempt=n,box=([220,2075,550,2215] if n<4 else [1480,2070,1810,2260])) for n in range(1,7)]
            for r in cases_a:
                name = f'attempt-{r["attempt"]:02}'
                cases.append((name,r['box'],re9/'A'/f'{name}.png',re9/'A'/f'{name}-mask.png'))
        else:
            for r in read(re9/'crops.json'):
                folder = re9/'B'/f'crop-{r["number"]:02}'
                for item in read(folder/'results.json')['items']:
                    cases.append((f'item-{item["number"]:02}',r['box'],Path(item['path']),Path(item['mask'])))
        for name,box,source,mp in cases:
            measure(f'{cohort}-{name}',box,load(source),load(mp,True),source,mp,False)
    return {'cohort':cohort,'base_sha256':digest(BASE),'keep_sha256':digest(kp),'paint_sha256':digest(pp),'rows':rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('exchange',type=Path)
    p.add_argument('--part',choices=COHORTS)
    p.add_argument('--collect',action='store_true')
    args = p.parse_args()
    dest = args.exchange/'round2/checks_v2'
    dest.mkdir(exist_ok=True,parents=True)
    if args.part:
        save(dest/f'{args.part}.json',replay(args.exchange,args.part))
        return
    if not args.collect:
        for cohort in COHORTS:
            subprocess.run([sys.executable,'-B','-m',__spec__.name,str(args.exchange),'--part',cohort],check=True)
    parts = [read(dest/f'{c}.json') for c in COHORTS]
    for key in ('base_sha256','keep_sha256','paint_sha256'):
        assert len({r[key] for r in parts})==1, f'input changed across cohorts: {key}'
    rows = [row for part in parts for row in part['rows']]
    pos = [r['raw'] for r in rows if r['positive']]
    assert len(pos)==8 and all(pos)
    floors = dict(blob_fraction=.01,color_offset=3.,grain_log_ratio=.15,retained_contrast=.0005,edge_transfer=.006,seam_jump_ratio=1.)
    neg = [r['raw'] for r in rows if not r['positive'] and r['raw']]
    limits = {}
    for k,v in floors.items():
        auc = np.mean([float(g[k]<b[k])+.5*(g[k]==b[k]) for g in pos for b in neg])
        limits[k] = dict(soft_limit=round(max(v,float(np.percentile([r[k] for r in pos],75))),6),
                         weight=round(max(.01, float(2*auc-1)),6))
    for row in rows:
        row['score'],row['limits_detail'] = _score(row['raw'],limits)
    good,bad = ([r['score'] for r in rows if r['positive']==v] for v in (True,False))
    summary = dict(positive_n=len(good),negative_n=len(bad),positive_median=float(np.median(good)),negative_median=float(np.median(bad)),
                   pairwise_rank_accuracy=float(np.mean([float(g<b)+.5*(g==b) for g in good for b in bad])),
                   method='Positive upper quartile with floors; nonnegative weights max(.01,2*per-feature-AUC-1) on historical labels. In-sample, no release threshold.')
    save(dest/'limits.json',limits)
    save(dest/'calibration.json',dict(summary=summary,limits=limits,rows=rows))
    print(json.dumps(dict(summary=summary,limits=limits)))


if __name__ == '__main__':
    main()
