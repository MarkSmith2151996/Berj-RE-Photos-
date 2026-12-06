"""CPU-only parking-line placement review from a calibrated photo and overhead vectors."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import cv2 as cv
import numpy as np
from PIL import Image

from .fit import fit_rows, layout, project, register, stats


def image(path, flags=cv.IMREAD_COLOR):
    a=cv.imread(str(path),flags)
    if a is None:
        raise ValueError(f'Cannot decode {path}')
    return a


def json_read(path):
    return json.loads(path.read_text()) if path else None


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def maps(photo,lot,unknown,forbidden,h,alternate=None):
    contours=cv.findContours(lot.astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        raise ValueError('Lot mask is empty')
    p=np.concatenate(contours)[:,0]
    signed=np.c_[p,np.ones(len(p))]@h[2]
    if signed.min()*signed.max()<=0:
        raise ValueError('Lot mask crosses camera horizon')
    q=project(h,p); cell=.23
    lo=np.floor((q.min(axis=0)-8)/cell); hi=np.ceil((q.max(axis=0)+8)/cell)
    size=tuple((hi-lo+1).astype(int))
    if max(size)>10000 or np.prod(size)>20_000_000:
        raise ValueError(f'Metric frame too large: {size}')
    frame=np.array([[1/cell,0,-lo[0]],[0,1/cell,-lo[1]],[0,0,1]])
    def warp(a,flags=cv.INTER_LINEAR):
        return cv.warpPerspective(a,frame@h,size,flags=flags)
    scale=photo.shape[1]/5280
    k=lambda n:max(3,round(n*scale)|1)
    ex=cv.dilate(unknown.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(k(9),k(9))))>0
    valid=(warp((lot & ~ex & ~forbidden).astype('uint8'),cv.INTER_NEAREST)>0)
    neg=warp(forbidden.astype('uint8'),cv.INTER_NEAREST).astype('float32')
    def ridge(src):
        b,g,r=cv.split(src)
        gray=cv.cvtColor(src,cv.COLOR_BGR2GRAY)
        yellow=cv.subtract(cv.addWeighted(r,.5,g,.5,0),b)
        a=cv.max(cv.subtract(gray,cv.medianBlur(gray,k(15))),cv.subtract(gray,cv.medianBlur(gray,k(41))))
        chroma=cv.subtract(yellow,cv.medianBlur(yellow,k(15)))
        paint=cv.addWeighted(a,1.,chroma,.58,0)
        paint[ex | ~lot | forbidden]=0
        metric=warp(paint).astype('float32')
        metric[~valid]=0
        return metric
    base=ridge(photo)
    return base, None if alternate is None else cv.max(base,ridge(alternate)),valid.astype('uint8'),neg,frame


def summarize(fitted,ev):
    return dict(rows=dict(Counter(r['status'] for r in fitted.values())),
                lines=dict(Counter(s for r in fitted.values() for s in r['states'])),
                own_measured=sum(len(r['measured']) for r in fitted.values() if r['status']=='green'),
                **{k:stats([e for r in ev.values() for e in r[k]]) for k in ('hidden','end_trend','end_base')})


def run(args):
    t=monotonic(); cv.setNumThreads(args.threads)
    photo=image(args.image); shape=photo.shape[:2]
    mask=lambda p:image(p,cv.IMREAD_GRAYSCALE)>127
    lot,body,keep=map(mask,(args.lot,args.cars,args.keep))
    alt=image(args.dusk) if args.dusk else None
    if any(m.shape!=shape for m in (lot,body,keep)) or (alt is not None and alt.shape!=photo.shape):
        raise ValueError('Masks and optional dusk photo must be pixel-aligned with image')
    with Image.open(args.color_map) as im:
        cm=np.array(im.convert('RGB'))
    forbidden=np.zeros(cm.shape[:2],bool)
    for rgb in ((0,255,255),(0,0,255),(0,255,0)):
        forbidden |= np.all(cm==rgb,axis=2)
    forbidden=cv.resize(forbidden.astype('uint8'),shape[::-1],interpolation=cv.INTER_NEAREST).astype(bool)
    buildings=cv.resize(np.all(cm==[255,255,0],axis=2).astype('uint8'),shape[::-1],interpolation=cv.INTER_NEAREST)>0
    cal=json_read(args.camera); h=np.asarray(cal['photo_to_feet'],float)
    if h.shape!=(3,3) or not np.isfinite(h).all() or abs(np.linalg.det(h))<1e-12:
        raise ValueError('camera.photo_to_feet must be finite and invertible (3×3)')
    rows,zones=layout(json_read(args.pattern),json_read(args.graph))
    if not rows:
        raise ValueError('Layout contains no rows')
    args.out.mkdir(parents=True,exist_ok=True)
    ridge,combo,valid,neg,frame=maps(photo,lot,body|keep|buildings,forbidden,h,alt)
    x,score=register(rows,zones,ridge,valid,neg,frame,not (args.baseline or args.narrow_replay))
    print('registered',x,score,flush=True)
    fitted,zt,ev=fit_rows(rows,zones,ridge,valid,neg,frame,x,False)
    summary=summarize(fitted,ev); print('unmodified',summary,flush=True)
    dump(args.out/'baseline_metrics.json',dict(summary,seconds=monotonic()-t,registration=x.tolist()))
    if args.baseline:
        return
    from .review import finish
    finish(args,photo,body,rows,zones,cal,h,x,score,ridge,combo,valid,neg,frame,fitted,zt,ev,summary,t)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('image','lot','cars','keep','color-map','pattern','camera','out'):
        p.add_argument('--'+name,type=Path,required=True)
    for name in ('graph','dusk'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--tree-line',type=float,help='Observed skyline row at image center, for comparison only')
    p.add_argument('--baseline',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--narrow-replay',action='store_true',help=argparse.SUPPRESS)
    run(p.parse_args(argv))


if __name__=='__main__':
    main()
