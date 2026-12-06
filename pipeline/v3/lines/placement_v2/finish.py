"""Connected placement, checker, review and painting orchestration."""
from collections import Counter

import cv2 as cv
import numpy as np

from ...outline.lot_outline_lines import read_map
from .__main__ import dump, image, load
from .connected import audit, build, mask_polygon, segs
from .deliver import COL, PathName, write
from .painter import Painter, finish, wipe


def overlay(photo,layout,allowed):
    im=photo.copy(); th=max(1,round(photo.shape[1]/1500))
    def draw(p,color):
        a,b=np.rint(np.clip(p,-1e6,1e6)).astype(int).reshape(2,2)
        cv.line(im,a,b,color,th,cv.LINE_AA)
    for r in layout['rows'].values():
        for p in r['px']: draw(p,COL[r['status']])
    for d in layout['dividers'].values():
        for p in d['px']: draw(p,(245,230,85))
    for h in layout['zones'].values():
        for p in [*segs(h['outline_px']),*h['stripes_px']]: draw(p,COL[h['status']])
    im[~allowed]=photo[~allowed]
    return im


def save(layout,checker,args,photo,allowed):
    dump(args.out/'placement.json',layout)
    dump(args.out/'row_ledger.json',layout['rows'])
    dump(args.out/'zone_ledger.json',layout['zones'])
    dump(args.out/'rules.json',checker)
    im=overlay(photo,layout,allowed); write(args.out/'full.jpg',im)
    if args.views:
        h,w=im.shape[:2]
        for key,(l,t,r,b) in load(args.views).items():
            if key!=PathName(key) or not (0<=l<r<=w and 0<=t<b<=h): raise ValueError(f'Invalid crop {key}')
            write(args.out/f'{key}.jpg',im[t:b,l:r])


def run(args,model,x,z,rs,zs,maps,photo,lot,buildings,keep):
    categories=read_map(args.color_map)
    concrete=cv.resize((categories==1).astype('uint8'),lot.shape[::-1],interpolation=cv.INTER_NEAREST)>0
    allowed=lot&~buildings
    curb=concrete|buildings|(lot ^ (cv.erode(lot.astype('uint8'),np.ones((3,3),'uint8'))>0))
    layout,checker=build(model,x,z,rs,zs,maps,photo,allowed,curb,keep)
    save(layout,checker,args,photo,allowed)
    print('Rule counts:',checker['counts'],flush=True)
    if args.slab:
        slab=image(args.slab)
        if slab.shape!=photo.shape: raise ValueError('Slab must align to source photo')
        permit=allowed&~keep
        slab,n=wipe(slab,image(args.wipe_layer,cv.IMREAD_UNCHANGED) if args.wipe_layer else None,permit)
        painter=Painter(slab,photo,permit,maps['vis'])
        # Publish the deterministic paint/residual results even if vision errors.
        paint=finish(painter,layout,args.out)
        dump(args.out/'paint.json',dict(paint,wipe_pixels=n,wipe_supplied=bool(args.wipe_layer)))
        if args.vision_limit:
            from .reviewer import run as review
            allowed_geom=mask_polygon(allowed)
            visual=args.out/'vision'; visual.mkdir(exist_ok=True)
            layout,ledger=review(layout,painter,model,x,z,maps,allowed_geom,visual,args.vision_limit,args.vision_workers)
            dump(args.out/'reviewer.json',ledger)
            final=audit(layout['rows'],layout['zones'],layout['dividers'],allowed_geom,model,x,z,maps)
            checker['after_reviewer']=final; checker['counts']['after_reviewer']=dict(Counter(f['rule'] for f in final))
            save(layout,checker,args,photo,allowed)
            if ledger['applied']:
                paint=finish(painter,layout,args.out)
                dump(args.out/'paint.json',dict(paint,wipe_pixels=n,wipe_supplied=bool(args.wipe_layer)))
