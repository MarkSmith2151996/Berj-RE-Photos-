"""Standalone inspector. The manifest specifies masks/detections, never answers."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from .checks import area, components, flag, objects, overlap, pavement, sl
from ..cleanslate.concrete import dilate, image
from ..cleanslate.whole_lot import dump, sha


def load(path):
    return json.loads(Path(path).read_text())


def windows(shape, bounds, size, step):
    h,w=shape[:2]; l,t,r,b=bounds
    def starts(lo,hi,limit):
        lo=max(0,min(lo,limit-size)); hi=max(lo,min(limit-size,hi-size))
        return sorted(set([*range(lo,hi,step),hi]))
    return [(x,y,min(x+size,w),min(y+size,h))
            for y in starts(t,b,h) for x in starts(l,r,w)]


def bbox(mask, padding=0):
    x,y,w,h=cv.boundingRect(mask.astype('uint8'))
    return max(0,x-padding),max(0,y-padding),min(mask.shape[1],x+w+padding),min(mask.shape[0],y+h+padding)


def same_object(a, b, dedup):
    """Whether two detections are one object seen twice (overlapping tiles, two class names).

    ``box`` compares boxes, as tuned on a top-down photo. ``mask`` compares the outlines:
    parked cars seen at an angle overlap as boxes while their outlines stay apart.
    """
    shared = overlap(a['box'],b['box'])
    if dedup == 'box' or not shared:
        return shared > .55*min(area(a['box']),area(b['box']))
    l,t = min(a['box'][0],b['box'][0]), min(a['box'][1],b['box'][1])
    shape = (max(a['box'][3],b['box'][3])-t+1, max(a['box'][2],b['box'][2])-l+1)
    fill = lambda r: cv.fillPoly(np.zeros(shape,np.uint8),[np.asarray(r['polygon'],np.int32)-(l,t)],1)>0
    ma, mb = fill(a), fill(b)
    return (ma & mb).sum() > .55*max(1,min(ma.sum(),mb.sum()))


def detect(path, weights, allowed, output, *, size=1536, dedup='box'):
    if dedup not in ('box','mask'): raise ValueError('dedup is box or mask')
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(5)
    im=image(path); model=YOLO(str(weights)); rows=[]
    for box in windows(im.shape,bbox(allowed,180),size,size-512):
        x,y,_,_=box; tile=im[sl(box)]
        prediction=model.predict(tile,imgsz=size,device='cpu',conf=.13,
                 classes=[0,1,2,3,5,7],retina_masks=True,verbose=False)[0]
        if prediction.masks is None: continue
        for masks,b in zip(prediction.masks.data.cpu().numpy(),prediction.boxes):
            polys,_=cv.findContours(masks.astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
            if not polys: continue
            largest=max(polys,key=cv.contourArea); p=largest.reshape(-1,2)
            if len(p)<3: continue
            l,t,w,h=cv.boundingRect(p)
            # A post in front of an object cuts its outline in pieces. The largest stays ``polygon``
            # (and sets ``box``); the rest are listed in ``parts`` for callers that want the whole object.
            floor=max(12.,.02*cv.contourArea(largest))
            parts=[(q.reshape(-1,2)+[x,y]).tolist() for q in polys if q is not largest and len(q)>=3 and cv.contourArea(q)>=floor]
            rows.append(dict(box=[l+x,t+y,l+x+w,t+y+h],polygon=(p+[x,y]).tolist(),parts=parts,
                 conf=float(b.conf[0]),cls=model.names[int(b.cls[0])],
                 clipped=min(l,t,tile.shape[1]-l-w,tile.shape[0]-t-h)<3))
    chosen=[]
    for r in sorted(rows,key=lambda q:(q['clipped'],-q['conf'])):
        if not any(same_object(r,p,dedup) for p in chosen):
            chosen.append(r)
    chosen.sort(key=lambda r:(r['box'][1],r['box'][0]))
    for i,row in enumerate(chosen,1): row['id']=i
    dump(output,dict(image_sha256=sha(Path(path)),weights_sha256=sha(Path(weights)),imgsz=size,dedup=dedup,
                     candidates=len(rows),detections=chosen))


def mask(path, shape):
    if not path: return np.zeros(shape,bool)
    m=image(Path(path),0)>0
    if m.shape!=shape: raise ValueError(f'Mask misregistered: {path}')
    return m


def dedup(rows):
    out=[]
    for row in sorted(rows,key=lambda r:(r['check']!='codex_vision',-r['score'])):
        b=row['box']
        other=next((r for r in out if r['type']==row['type'] and overlap(b,r['box'])>.4*max(area(b),area(r['box']))),None)
        if other is not None:
            other.setdefault('also',[]).append({k:row[k] for k in ('check','box','score')})
        else:
            out.append(row)
    return out


def overlay(im,rows,dest,key=()):
    out=Image.fromarray(im[:,:,::-1]); w,h=out.size
    scale=min(1,1400/w); out=out.resize((round(w*scale),round(h*scale)),Image.Resampling.LANCZOS)
    d=ImageDraw.Draw(out)
    for r in rows:
        b=[round(x*scale) for x in r['box']]; d.rectangle(b,outline='#ff5b72',width=2)
    for r in key:
        b=[round(x*scale) for x in r['box']]; d.rectangle(b,outline='#64ecf8',width=2); d.text((b[0],b[1]-11),r['id'],fill='#64ecf8',stroke_width=1,stroke_fill='black')
    out.save(dest,quality=93,subsampling=0)


def inspect(spec, dest, tuned=True):
    src=image(Path(spec['base'])); dst=image(Path(spec['result']))
    if src.shape!=dst.shape: raise ValueError('Base and result must share a native frame')
    h,w=shape=src.shape[:2]
    allowed=mask(spec['edit'],shape); paint=mask(spec.get('paint'),shape)
    fixed=mask(spec.get('fixtures'),shape); detected=spec.get('base_detections'); reviewed=spec.get('result_detections')
    changed=np.any(src!=dst,axis=2); active=dilate(allowed,6) & dilate(changed,4)
    dest.mkdir(parents=True, exist_ok=True); (dest/'crops').mkdir(exist_ok=True)
    allflags=[]; ledger=[]
    for box,_ in components(changed & ~allowed):
        allflags.append(flag('outside_edit',box,1,'exact_diff'))
    signs={k:int(changed[sl(box)].sum()) for k,box in spec.get('signs',{}).items()}
    for k,n in signs.items():
        if n: allflags.append(flag('sign_change',spec['signs'][k],1,'exact_diff',sign=k,pixels=n))
    if detected or reviewed:
        read_det=lambda p: load(p)['detections'] if p else []
        fs,ledger=objects(src,dst,allowed,read_det(detected),read_det(reviewed),tuned); allflags+=fs
    if active.any():
        x,y,r,b=bbox(active,80); s=sl((x,y,r,b))
        layers=[]
        for row in spec.get('layers',[]):
            if 'box' in row:
                q=np.zeros((b-y,r-x),bool); l,t,rr,bb=row['box']
                l,t,rr,bb=max(x,l),max(y,t),min(r,rr),min(b,bb)
                if l<rr and t<bb: q[t-y:bb-y,l-x:rr-x]=True
            elif 'xy' in row:
                q=np.zeros(shape,bool); px=image(Path(row['path']),cv.IMREAD_UNCHANGED)
                l,t=row['xy']; hh,ww=px.shape[:2]; q[t:t+hh,l:l+ww]=px[:,:,3]>0; q=q[s].copy()
            else: q=mask(row['path'],shape)[s].copy()
            layers.append((row['name'],q))
        for f in pavement(src[s],dst[s],active[s],paint[s],fixed[s],layers,tuned):
            f['box']=[v+(x if j%2==0 else y) for j,v in enumerate(f['box'])]; allflags.append(f)
    if spec.get('vision'):
        allflags+=load(spec['vision'])['flags']
    rows=[]
    for f in allflags:
        x,y,r,b=f['box']; f['box']=[max(0,x),max(0,y),min(w,r),min(h,b)]
        if f['box'][0]<f['box'][2] and f['box'][1]<f['box'][3]: rows.append(f)
    rows=dedup(rows)
    for i,f in enumerate(rows,1):
        f['id']=i; x,y,r,b=f['box']; s=sl((max(0,x-12),max(0,y-12),min(w,r+12),min(h,b+12)))
        pair=np.vstack((src[s],dst[s])); im=Image.fromarray(pair[:,:,::-1]); im.thumbnail((1400,1400))
        f['crop']=f'crops/{i:04}.jpg'; im.save(dest/f['crop'],quality=92,subsampling=0)
    overlay(dst,rows,dest/'flags_overlay.jpg')
    report=dict(frame=[w,h],preset='tuned' if tuned else 'initial',base_sha256=sha(Path(spec['base'])),result_sha256=sha(Path(spec['result'])),
         outside_changed_pixels=int((changed & ~allowed).sum()),sign_changed_pixels=signs,
         coverage={k:bool(spec.get(k)) for k in ('base_detections','result_detections','vision','paint','fixtures','layers')}, flags=rows,objects=ledger)
    dump(dest/'flags.json',report)
    return report


def main():
    p=argparse.ArgumentParser(__doc__); p.add_argument('mode',choices=['inspect','detect','vision','score'])
    p.add_argument('input',type=Path); p.add_argument('out',type=Path); p.add_argument('--initial',action='store_true')
    p.add_argument('--weights',type=Path); p.add_argument('--edit',type=Path); p.add_argument('--key',type=Path)
    p.add_argument('--result',type=Path); p.add_argument('--references',type=Path,nargs='*',default=[])
    a=p.parse_args(); cv.setNumThreads(4)
    if a.mode=='inspect': inspect(load(a.input),a.out,not a.initial)
    elif a.mode=='detect': detect(a.input,a.weights,image(a.edit,0)>0,a.out)
    elif a.mode=='vision':
        from .vision import review
        review(load(a.input),a.out,a.references)
    else:
        from .score import score
        score(a.input,a.key,a.result,a.out)


if __name__=='__main__': main()
