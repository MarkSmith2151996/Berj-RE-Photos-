"""Rasterize metric strokes with subpixel coverage and slab-conditioned paint."""
import cv2 as cv
import numpy as np

from ..lotmodel.camera import project
from .wipe import blend, px


def polygons(element, inverse):
    q=np.array(element['feet'],float)
    if element['fill']:
        return [project(inverse,q)]
    paths=[]
    for a,b in zip(q,q[1:]):
        d=b-a; length=np.linalg.norm(d)
        if length<1e-6: continue
        n=d[::-1]*[-1,1]/length*element['width_ft']/2
        paths.append(project(inverse,[a-n,b-n,b+n,a+n]))
    return paths


def raster(element,inverse,shape,ss=4):
    paths=polygons(element,inverse)
    if not paths: return None,None
    pts=np.concatenate(paths)
    x,y=np.maximum(np.floor(pts.min(axis=0))-px(shape[1],2),0).astype(int)
    r,b=np.minimum(np.ceil(pts.max(axis=0))+px(shape[1],3),shape[::-1]).astype(int)
    if x>=r or y>=b: return None,None
    alpha=np.zeros(((b-y)*ss,(r-x)*ss),np.uint8)
    for p in paths:
        cv.fillPoly(alpha,[np.rint((p-[x,y]+.5)*ss-.5).astype(np.int32)],255)
    return np.s_[y:b,x:r],cv.resize(alpha,(r-x,b-y),interpolation=cv.INTER_AREA)


def render(clean, source, allowed, layout, look):
    inverse=np.linalg.inv(layout['photo_to_feet'])
    canvas=clean.copy(); layer=np.zeros((*clean.shape[:2],4),np.uint8)
    support=[]
    gray=cv.cvtColor(clean,cv.COLOR_BGR2GRAY)
    def square(n): return (px(clean.shape[1],n)|1,)*2
    near=cv.blur(gray,square(13))
    broad=cv.blur(gray,square(91))
    source_gray=cv.cvtColor(source,cv.COLOR_BGR2GRAY)
    source_low=cv.GaussianBlur(source_gray,(0,0),max(.3,.9*clean.shape[1]/5280))
    rng=np.random.default_rng(37)
    for el in layout['elements']:
        sl,a=raster(el,inverse,allowed.shape)
        if sl is None:
            support.append({'id':el['id'],'pixels':0}); continue
        a[~allowed[sl]]=0
        # Estimate illumination from the slab, not from the V1 cars/shadows.
        lit=np.clip((near[sl].astype(np.float32)+10)/(broad[sl].astype(np.float32)+10),.51,1.14)
        grain=np.clip(source_gray[sl].astype(np.float32)-source_low[sl],-13,13)
        pavement_grain=gray[sl].astype(np.float32)-near[sl]
        if el['source']!='visible': grain=pavement_grain
        rgb=np.asarray(layout['palette_bgr'][el['color']],np.float32)*lit[...,None]
        rgb=rgb+(grain*.4+pavement_grain*.38)[...,None]
        strength,wear=(.95,.08) if look=='fresh' else (.77,.30)
        strength=min(1.,strength*el.get('paint_gain',1.))
        wear_map=rng.random(a.shape,dtype=np.float32)
        variation=(1-wear*wear_map)*(1-.43*wear*(a<180))
        a=np.rint(a*strength*variation).astype(np.uint8)
        rgb=np.rint(rgb).clip(0,255).astype(np.uint8)
        take=a>layer[sl][...,3]
        layer[sl][...,:3][take]=rgb[take]; layer[sl][...,3][take]=a[take]
        support.append({'id':el['id'],'pixels':int(np.count_nonzero(a))})
    canvas=blend(canvas,layer[...,:3],layer[...,3])
    return canvas,layer,support


def render_lines(photo):
    import json
    from .photo import decode, dump, save
    src,slab,lot,keep=photo.load()
    clean=decode(photo.out/'clean.png'); allowed=lot&~keep
    layout=json.loads((photo.out/'layout.json').read_text()); checks={}
    for look in ('fresh','matched'):
        canvas,layer,support=render(clean,src,allowed,layout,look)
        canvas[keep]=slab[keep]
        diff=np.any(canvas!=slab,axis=-1)
        assert not np.any(diff&~allowed)
        for name,pixels in ((look+'.png',canvas),(look+'.jpg',canvas),(look+'-lines.png',layer)):
            save(photo.out/name,pixels)
        checks[look]=dict(elements=support,outside=int((diff&~lot).sum()),kept=int((diff&keep).sum()))
    dump(photo.out/'checks.json',checks)
