"""Bounded Fraser assembly: one subprocess per car, followed by verified stacking."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import cv2 as cv
import numpy as np
from PIL import Image

from .common import CFG, ORIGINAL, V1, V3, X, digest, image, load, png, save

R = X/'round2'
SMOKE = (21,65,27)  # Garbage truck is #65 in the frozen source inventory.


def finish(run, rows):
    from checks.identity import check_identity
    from checks.sheet import write_sheet
    from lane4.markings_repair import restore_markings
    from .color import grade
    base=image(V1); frame=base.copy(); keep=image(R/'keep.png',True); paint=image(R/'paint.png',True)
    guard=keep|paint; union=np.zeros_like(keep)
    for row in rows:
        layer=cv.imread(row['path'],-1); x,y=row['origin']; h,w=layer.shape[:2]; sl=np.s_[y:y+h,x:x+w]
        m=image(R/f"removals/{row['id']}.png",True)
        if not np.array_equal(layer[...,3],m[sl]) or cv.countNonZero(m)!=cv.countNonZero(layer[...,3]):
            raise ValueError('Layer alpha differs from authorization')
        np.copyto(frame[sl],layer[...,:3],where=(m[sl]!=0)[...,None]); union|=m
    segments=[s for s in load(X/'lane2/markings_map.json').get('segments',[]) if 'homography' in s and 'strips' in s]
    repaired,changes,flags=restore_markings(frame,union,dict(source_image=base,paint_mask=paint,forbidden=guard,
        segments=segments,flags=[] if segments else ['No certified two-sided or pattern strips; no paint invented']))
    markings=np.uint8(np.any(frame!=repaired,axis=2))*255
    del frame
    repaired[guard!=0]=base[guard!=0]
    identity=check_identity(base,repaired,[union],guard,run/'checks/removal')
    if not identity['pass']: raise ValueError(identity)
    png(run/'removals-only.png',repaired); save(run/'markings.json',dict(changes=changes,flags=flags))
    edited=image(X/'lane6/edited-master.png'); windows=np.zeros_like(union)
    for name in ('windows','glass','lamps'): windows|=image(X/f'lane6/{name}_mask.png',True)
    wmask=np.uint8(np.any(edited!=base,axis=2))*255
    if np.any(wmask & ~windows): raise ValueError('Lane6 master not contained against V1')
    wmask &= ~guard & ~union; stacked=repaired.copy(); stacked[wmask!=0]=edited[wmask!=0]; del edited
    wincheck=check_identity(repaired,stacked,[wmask],guard,run/'checks/windows')
    if not wincheck['pass']: raise ValueError(wincheck)
    final=grade(stacked,CFG['grade']['medium']); png(run/'grade-medium.png',final)
    for row in rows:
        key=f"item-{row['id']}";write_sheet([base,repaired,final],{key:row['box']},['V1','Removal','Medium finish'],run/'before-afters'/f'{key}.png')
    psd=write_psd(run,rows,base,repaired,stacked,final,markings,keep,paint,wmask)
    save(run/'verification.json',dict(removals=identity['metrics'],windows=wincheck['metrics'],
        inside_paint_changed=int(np.any(base[paint!=0]!=repaired[paint!=0],axis=1).sum()),psd=psd,
        v1_sha256=digest(V1),original_sha256=digest(ORIGINAL),ids=[r['id'] for r in rows],
        vision_attempts=sum(r['kind']=='vision' for r in load(run/'calls.json')),
        imagegen_sessions=sum(r['kind']=='fill' for r in load(run/'calls.json')),
        imagegen_tool_calls=sum(len(load(p).get('tool_calls',[])) for p in run.rglob('*.receipt.json'))))


def write_psd(run,rows,base,repaired,stacked,final,markings,keep,paint,windows):
    """Grade as signed color deltas: toggling a vehicle layer actually reveals V1."""
    from psd_tools import PSDImage
    from psd_tools.api.layers import PixelLayer
    from psd_tools.constants import BlendMode
    def rgb(img): return Image.fromarray(cv.cvtColor(img,cv.COLOR_BGR2RGB))
    doc=PSDImage.frompil(rgb(final)); names=[]
    def add(name,img,x=0,y=0,mode=BlendMode.NORMAL):
        layer=PixelLayer.frompil(img,doc,name=name,left=x,top=y);layer.blend_mode=mode;names.append(name)
    def patch(name,src,mask):
        x,y,w,h=cv.boundingRect(mask)
        if not w: add(name,Image.new('RGBA',(1,1))); return
        sl=np.s_[y:y+h,x:x+w]; im=rgb(src[sl]); im.putalpha(Image.fromarray(mask[sl])); add(name,im,x,y)
    add('Frozen daylight V1',rgb(base))
    for row in rows:
        with Image.open(row['path']) as im: add(f"Removal {row['id']} - {'released' if row['released'] else 'Berj review'}",im,*row['origin'])
    patch('Evidence-backed markings',repaired,markings);patch('Protected fixtures',base,keep);patch('Visible paint',base,paint)
    patch('Lane 6 windows and lamps',stacked,windows)
    add('Medium grade - light',rgb(cv.subtract(final,stacked)),mode=BlendMode.LINEAR_DODGE)
    add('Medium grade - shade',rgb(cv.subtract(stacked,final)),mode=BlendMode.SUBTRACT)
    path=run/'Fraser.psd'; doc._update_record()
    # The known final is already the merged preview. Avoid a 20MP float compositor.
    with path.open('wb') as f: doc._record.write(f)
    del doc
    checked=PSDImage.open(path)
    if names!=[l.name for l in checked] or not np.array_equal(np.asarray(checked.topil()),final[...,::-1]):
        raise ValueError('PSD preview or layer ordering differs')
    work=base.copy(); pregrade=False
    for layer in checked:
        if not layer.visible: raise ValueError('Unexpected hidden layer')
        data=np.asarray(layer.topil().convert('RGBA')); pixels=data[...,:3][...,::-1]; x,y,u,v=layer.bbox; target=work[y:v,x:u]
        alpha=data[...,3] if not layer.has_mask() else np.asarray(layer.mask.topil()) & data[...,3]
        if layer.blend_mode==BlendMode.NORMAL:
            if np.any((alpha!=0)&(alpha!=255)): raise ValueError('Unexpected fractional layer alpha')
            np.copyto(target,pixels,where=(alpha!=0)[...,None])
        elif layer.blend_mode==BlendMode.LINEAR_DODGE:
            pregrade=np.array_equal(work,stacked);target[:]=cv.add(target,pixels)
        elif layer.blend_mode==BlendMode.SUBTRACT: target[:]=cv.subtract(target,pixels)
        else: raise ValueError('Unexpected PSD blend')
    if not pregrade or not np.array_equal(work,final): raise ValueError('Decoded PSD layers do not reconstruct finish')
    return dict(path=str(path),layers=names,sha256=digest(path),preview_different_pixels=0,recomposed_different_pixels=0)


def main(argv):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=('smoke','all'))
    p.add_argument('--worker',type=int,help=argparse.SUPPRESS); args=p.parse_args(argv)
    cv.setNumThreads(2); run=R/('smoke' if args.mode=='smoke' else 'all-cars'); run.mkdir(exist_ok=True)
    CFG['budget'].update(fill=10,vision=4 if args.mode=='smoke' else 200)
    inv=load(R/'lane1/items.json'); ids=[r['id'] for r in inv if r['decision']=='remove']; by_id={r['id']:r for r in inv}
    if len(by_id)!=len(inv): raise ValueError('Duplicate item ID')
    if args.mode=='smoke':
        if not set(SMOKE)<=set(ids): raise ValueError('Missing one or more authorized smoke items')
        ids=list(SMOKE)
    if args.worker is not None:
        if args.worker not in ids: raise ValueError('Invalid worker id')
        from .assembly import select
        item=by_id[args.worker]; keep=image(R/'keep.png',True); paint=image(R/'paint.png',True)
        select(run,item,image(V1),keep,paint,image(run/'donor-exclusions.png',True),image(run/'road.png',True),load(X/'lane3/candidates.json'));return
    with (run/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        srcs=[V1,ORIGINAL,R/'lane1/items.json',R/'keep.png',R/'paint.png',V3/'checks_v2/leftover.py',V3/'checks_v2/limits.json',X/'lane3/candidates.json',X/'lane6/edited-master.png',X/'lane2/markings_map.json']
        srcs.extend(R/f'removals/{iid}.png' for iid in ids)
        prov={str(path):digest(path) for path in srcs}; cache=run/'inputs.json'
        if cache.exists() and load(cache)!=prov: raise ValueError('Round2 input changed: do not reuse stale decisions')
        save(cache,prov)
        from checks.verify_lock import verify_lock
        if not verify_lock(X/'checks.lock.json',run/'checks/lock')['pass']: raise ValueError('V1 lock failed')
        if not (run/'calls.json').exists(): save(run/'calls.json',[])
        excluded=image(R/'keep.png',True)|image(R/'paint.png',True)
        for item in inv:
            if item.get('envelope'): excluded|=image(R/'lane1'/item['envelope'],True)
        old=X.parents[1]/'RE-007/masks'; labels=cv.imread(str(old/'semantic-labels.png'),-1)
        codes=load(old/'ade-0-0.meta.json')['labels']; road=np.uint8(np.isin(labels,[int(k) for k,v in codes.items() if v in ('road','parking lot')]))*255
        if road.shape!=excluded.shape: raise ValueError('Road frame mismatch')
        png(run/'donor-exclusions.png',excluded);png(run/'road.png',road); del excluded,labels,road
        for iid in ids:
            receipt=run/f'items/{iid}/decision.json'
            if not receipt.exists():
                subprocess.run([sys.executable,'-B',str(V3/'lane5/stages.py'),'--round2',args.mode,'--worker',str(iid)],check=True,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1'))
        rows=[load(run/f'items/{iid}/decision.json') for iid in ids]; save(run/'assembly.json',rows)
        save(run/'needs_berj.json',[{k:r[k] for k in ('id','score','winner','reason','issues')} for r in sorted(rows,key=lambda r:-r['score']) if not r['released']])
        finish(run,rows)
        for f in ('donor-exclusions.png','road.png'): (run/f).unlink()
        print(run/'verification.json',flush=True)
