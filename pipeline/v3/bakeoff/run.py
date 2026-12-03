"""Run the frozen Fraser experiment in bounded, fresh per-site processes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

from .cases import CASES, REAL, SEED, fake, real
from .external import blind, dump, sha
from .judges import classifier, copy_move, features, yardstick
from .methods import Context, METHODS, Unavailable, fill
from ..yardstick.metrics import BANDS

FROZEN = {'pipeline/v3/yardstick/fakehole.py':'a49be770c9228ad1d5806b1f616415d97a7f1748cae61bb88e8db9ddd596345b',
          'pipeline/v3/yardstick/metrics.py':'2868807e4faabbbdee50f6d8fd7619a16ffd59ecb319c1014527c1e0455161d9',
          'input/fraser/original.jpg':'94e39583f0f591dbf0287009f69dc9528f6ee17801c81a57ce3a057dd8799ff5',
          'review/RE-002/V1.png':'14fce25b15e65571a98cfb8626745eee83a1c5c68a549d8cefab54c318254252'}
JUDGE_FILES = ('pipeline/v3/bakeoff/judges.py','pipeline/v3/bakeoff/external.py',
               'pipeline/v3/yardstick/fakehole.py','pipeline/v3/yardstick/metrics.py',
               'pipeline/v3/yardstick/experiment.py','pipeline/v3/yardstick/package.py',
               'pipeline/v3/remover/rowfit.py')


def load(p):
    return json.loads(p.read_text())


def write_image(path, image):
    params=[cv2.IMWRITE_JPEG_QUALITY,96] if path.suffix=='.jpg' else [cv2.IMWRITE_PNG_COMPRESSION,2]
    if not cv2.imwrite(str(path), image, params):
        raise OSError(path)


def site(args):
    start=time.monotonic()
    n=args.site; dest=args.work/n; dest.mkdir(parents=True,exist_ok=True)
    before,image,c=real(n,args.masks) if n in REAL else fake(n)
    y,x=np.where(c.hole | c.shadow)
    sl=np.s_[max(0,y.min()-42):y.max()+43,max(0,x.min()-42):x.max()+43]
    data={'case':{'source':c.source,'kind':c.kind,'origin_xy':[c.x,c.y],'work_shape_wh':list(c.hole.shape[::-1]),
                  'target_ids':list(REAL.get(n,())),'seed':SEED,'fill_px':int(c.hole.sum()),
                  'shadow_px':int(c.shadow.sum()),'shadow_gain':c.shadow_gain,
                  'structure_known':c.structure_known,'tracks':list(k for k,*_ in c.tracks),
                  'clean_donor_px':int((~c.reject).sum())},'scores':{}}
    marked=before.copy(); marked[c.hole]=(115,20,150); marked[c.shadow]=(30,80,130)
    for k,v in [('before',before),('hole',marked)]:
        write_image(dest/(k+'.png'),v[sl])
    results={}
    for k in args.methods.split(','):
        context=Context(c,args.migan,args.gpt,tuple(args.combo.split(',')) if args.combo else None)
        try:
            t=time.perf_counter(); out=fill(image,c.hole,context,k); secs=time.perf_counter()-t
            assert np.array_equal(out[~(c.hole|c.shadow)],before[~(c.hole|c.shadow)])
            assert np.array_equal(out[c.keep],before[c.keep])
            score=yardstick(before,out,c); copied=copy_move(out,c)
            feat=features(out,c)
            if c.shadow.any() and c.shadow_gain is None:
                score['failed'].append('unverified_shadow_edge_gain'); score['pass']=False
            results[k]={'yardstick':score,'copy_move':copied,'features':feat,'seconds':secs,
                        'per_input_mp':secs/(c.hole.size/1e6),'per_mask_mp':secs/(c.hole.sum()/1e6),
                        'outside_mask_changed':0,'kept_changed':0,'method_audit':context.audit}
            write_image(dest/(k+'.png'),out[sl])
        except (Unavailable, ImportError, RuntimeError) as exc:
            results[k]={'blocked':str(exc)}
    details=dest/'local.json'
    if details.exists():
        data['scores']=load(details)['scores']
    data['scores'].update(results)
    data['last_partition_seconds']=time.monotonic()-start
    dump(details,data)


def lock(out):
    for p,digest in FROZEN.items():
        if sha(Path(p))!=digest:
            raise ValueError(f'frozen SHA-256 mismatch: {p}')
    hashes={p:sha(Path(p)) for p in JUDGE_FILES}
    receipt=out/'judge_sha256.json'
    if receipt.exists():
        assert hashes==load(receipt)['judges'], 'judge code changed after freeze'
    else:
        dump(receipt,{'judges':hashes,'sources':{k:v for k,v in FROZEN.items() if k not in hashes}})
        receipt.chmod(0o444)
    # Freeze an auditable, read-only snapshot; scoring imports hash-checked repo source.
    directory=out/'frozen_judges'; directory.mkdir(exist_ok=True)
    for p,digest in hashes.items():
        target=directory/p.replace('/','__')
        if not target.exists():
            shutil.copyfile(p,target); target.chmod(0o444)
        if sha(target)!=digest:
            raise ValueError(f'judge snapshot mismatch: {target}')


def load_scores(work):
    data={n:load(work/n/'local.json') for n in CASES}
    for k in METHODS:
        for photo in {v['case']['source'] for v in data.values()}:
            use={n:v['scores'][k]['features'] for n,v in data.items() if v['case']['source']==photo
                 and 'features' in v['scores'].get(k,{})}
            for n,s in classifier(use).items():
                data[n]['scores'][k]['detector']=s
    for v in data.values():
        for score in v['scores'].values():
            score.pop('features',None)
    return data


def choose_combo(data):
    """Select independently from all objective results before round-two scoring."""
    def mean(vals):
        return float(np.mean(vals)) if vals else 0.
    table={}
    for k in METHODS:
        vals=[(n,v['case'],v['scores'].get(k,{})) for n,v in data.items()]
        next_=[(n,c,s) for n,c,s in vals if 'yardstick' in s]
        if len(next_)<len(vals):
            continue
        structure=[]; texture=[]
        for n,c,s in next_:
            a=s['yardstick']; tracks=[t['connected'] for t in a['continuity'] if t.get('truth_connected',True)]
            if tracks:
                structure.append(mean(tracks))
            if c['kind'] in ('stall','hatch','large'):
                structure.append(mean([a['paint_recall'] or 0,a['paint_precision'] or 0]))
            err=mean([abs(np.log(max(a[b] or .03,.03))) for b in BANDS]);
            texture.append(err+.25*(s['copy_move']['pass'] is False)+.20*(s['detector']['pass'] is False))
        table[k]={'structure':mean(structure),'texture_cost':mean(texture)}
    return {'components':[max(table,key=lambda k:table[k]['structure']),min(table,key=lambda k:table[k]['texture_cost'])],
            'objective_selection':table}


def render(labels, dest, *, blind_grid=False):
    if not labels:
        return
    w,h=labels[0][1].shape[1],labels[0][1].shape[0]
    cols=4 if len(labels)>8 else 3
    tiles=[]
    for label,img in labels:
        head=np.full((26,w,3),30,np.uint8)
        cv2.putText(head,label,(7,18),0,.54,(245,245,245),1,cv2.LINE_AA)
        tiles.append(np.vstack((head,img)))
    pad=np.full((h+26,w,3),28,np.uint8)
    tiles += [pad]*((-len(tiles))%cols)
    write_image(dest,np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)]))


def sheets(work,out,data):
    keys={}
    for i,(n,v) in enumerate(data.items()):
        path=work/n
        names=[k for k,r in v['scores'].items() if 'yardstick' in r]
        images={k:cv2.imread(str(path/(k+'.png'))) for k in ['before','hole',*names]}
        render([('Before' if n in REAL else 'Truth',images['before']),('Hole / edit mask',images['hole']),
                *[(k,images[k]) for k in names]],out/f'sheet_{n}.jpg')
        random.Random(SEED+i).shuffle(names)
        key={f'{j+1:02}':k for j,k in enumerate(names)}
        keys[n]=key
        render([(j,images[k]) for j,k in key.items()],out/f'blind_{n}.jpg',blind_grid=True)
    dump(out/'blind_key.json',keys)
    return keys


def vision(out,work,keys,workers):
    def one(job):
        n,key=job
        ref=out/f'blind_{n}.jpg'
        directory=work/'vision'/n; directory.mkdir(parents=True,exist_ok=True)
        blind_input=directory/'grid.jpg'; shutil.copyfile(ref,blind_input)
        path=directory/'vision.json'
        if path.exists():
            v=load(path)
            if v['image_sha256']==sha(ref) and 'rank' in v:
                return n,v
        return n,blind(directory,blind_input,list(key))
    with ThreadPoolExecutor(workers) as pool:
        return dict(pool.map(one,keys.items()))


def dispatch(args):
    common=['--out',str(args.out),'--work',str(args.work),'--masks',str(args.masks)]
    for flag in ('migan','gpt'):
        if getattr(args,flag):
            common.extend(['--'+flag,str(getattr(args,flag))])
    def run_partition(n,methods,combo=None):
        cl=[sys.executable,'-m','pipeline.v3.bakeoff.run',*common,'--site',n,'--methods',methods]
        if combo:
            cl.extend(['--combo',','.join(combo)])
        subprocess.run(cl,check=True,timeout=240)
        print(n,methods,flush=True)
    if args.phase in ('initial','gpt'):
        chosen='gpt' if args.phase=='gpt' else ','.join(x for x in METHODS if x not in ('gpt','hybrid'))
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(lambda n:run_partition(n,chosen),CASES))
        return
    if args.phase=='hybrid':
        combo=choose_combo(load_scores(args.work))
        dump(args.out/'combo_selection.json',combo)
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(lambda n:run_partition(n,'hybrid',combo['components']),CASES))
        return
    data=load_scores(args.work)
    keys=sheets(args.work,args.out,data)
    verdicts=vision(args.out,args.work,keys,args.workers)
    for n,v in verdicts.items():
        for anon,k in keys[n].items():
            entry=data[n]['scores'][k]
            if 'rank' not in v:
                entry['vision']={'pass':None,'blocked':v.get('error','No verdict')}
                continue
            entry['vision']={'rank':v['rank'].index(anon)+1,'pass':anon in v['pass'],'note':v['notes'][anon]}
            entry['vision']['n_ranked']=len(v['rank'])
    dump(args.out/'vision_receipts.json',verdicts)
    dump(args.out/'scores.json',data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('out','work','masks','migan','gpt'):
        p.add_argument('--'+key,type=lambda s:Path(s).resolve(),required=key in ('out','work','masks'))
    p.add_argument('--site',choices=CASES); p.add_argument('--methods'); p.add_argument('--combo')
    p.add_argument('--phase',choices=('initial','gpt','hybrid','vision'),default='initial'); p.add_argument('--workers',type=int,default=3)
    args=p.parse_args(); cv2.setNumThreads(2)
    if args.site:
        site(args)
    else:
        lock(args.out); dispatch(args)


if __name__=='__main__':
    main()
