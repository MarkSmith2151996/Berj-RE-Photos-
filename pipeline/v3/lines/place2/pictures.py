"""Native-frame overlays and paired review cards; SVGs contain no source pixels."""
from pathlib import Path

import cv2 as cv
import numpy as np

from .__main__ import COLORS, im
from ..natural.ground import Ground, apply
from ..replay.place import load, save


def rgb(value):
    return tuple(bytes.fromhex(value[1:])[::-1])


def draw(img, marks, origin=(0,0), width=2):
    img=img.copy()
    for m in marks:
        p=np.rint(np.subtract(m['pts'],origin)*16).astype(np.int32)
        cv.polylines(img,[p],False,(24,24,24),width+2,cv.LINE_AA,4)
        cv.polylines(img,[p],False,rgb(COLORS[m['source']]),width,cv.LINE_AA,4)
    return img


def bounds(points, size, pad):
    p=np.vstack(points)
    a=np.maximum(0,np.floor(p.min(0)).astype(int)-pad); b=np.minimum(size,np.ceil(p.max(0)).astype(int)+pad)
    if np.any(a>=b): return None
    return (*a,*b)


def header(img, text, legend=False):
    h,w=img.shape[:2]; band=max(32,int(w/92)); scale=band/35
    result=np.full((h+band,w,3),25,np.uint8); result[band:]=img
    cv.putText(result,text,(9,int(band*.70)),cv.FONT_HERSHEY_SIMPLEX,.57*scale,(250,250,250),max(1,band//25),cv.LINE_AA)
    if legend:
        for i,(k,c) in enumerate(COLORS.items()):
            x=int(w*(.49+i*.126)); col=rgb(c)
            cv.line(result,(x,band//2),(x+band//3,band//2),col,3,cv.LINE_AA)
            cv.putText(result,{'aerial':'aerial only','drone':'drone only'}.get(k,k),(x+band//2,int(band*.7)),0,.53*scale,col,max(1,band//26),cv.LINE_AA)
    return result


def svg(path, size, marks):
    w,h=size
    lines=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">']
    for tag,c in COLORS.items():
        lines.append(f'<g id="{tag}" stroke="{c}" stroke-width="2" fill="none" stroke-linecap="round">')
        for m in marks:
            if m['source']!=tag: continue
            points=' '.join(f'{x:.2f},{y:.2f}' for x,y in m['pts'])
            lines.append(f'<polyline points="{points}"/>')
        lines.append('</g>')
    path.write_text('\n'.join(lines+['</svg>'])+'\n')


def jpg(path, img):
    if not cv.imwrite(str(path),img,[cv.IMWRITE_JPEG_QUALITY,94]): raise OSError(path)


def pictures(c, work):
    out=work/'private'; out.mkdir(exist_ok=True)
    vectors=work/'vectors'; vectors.mkdir(exist_ok=True)
    b=load(work/'before.json')['marks']; a=load(work/'placed.json')['marks']
    photo=im(c['photo']); slab=im(c['slab']); size=photo.shape[1::-1]
    if slab.shape!=photo.shape: raise ValueError('slab and photo dimensions differ')
    jpg(out/'before.jpg',header(draw(photo,b,width=3),'BEFORE | Camera map',True))
    jpg(out/'after.jpg',header(draw(photo,a,width=3),'AFTER | Two-view placement',True))
    jpg(out/'clean-slab.jpg',header(draw(slab,a,width=3),'AFTER | Clean slab overlay',True))
    svg(vectors/'before.svg',size,b); svg(vectors/'after.svg',size,a)
    for key,groups in c.get('spots',{}).items():
        sel=[m for m in b+a if m['group'] in groups]
        if not sel: continue
        xy=c.get('crop_boxes',{}).get(key) or bounds([m['pts'] for m in sel],size,60)
        if xy is None: continue
        x,y,u,v=xy; crop=photo[y:v,x:u]; pad=(x,y)
        w=crop.shape[1]
        # Show all nearby lines so removed roof hits still have their before/after context.
        views=[draw(crop,b,pad),draw(crop,a,pad)]
        if w>1300: views=[cv.resize(vw,None,fx=1300/w,fy=1300/w,interpolation=cv.INTER_AREA) for vw in views]
        joined=np.hstack([header(vw,text) for vw,text in zip(views,('BEFORE  /  '+key,'AFTER  /  '+key))])
        jpg(out/f'{key}.jpg',joined)
        cropped=lambda ms:[dict(m,pts=np.subtract(m['pts'],pad).tolist()) for m in ms]
        svg(vectors/f'{key}-before.svg',(u-x,v-y),cropped(b)); svg(vectors/f'{key}-after.svg',(u-x,v-y),cropped(a))


def review(c, work):
    judge=work/'judge'; judge.mkdir(exist_ok=True)
    aer=im(c['screenshot']); photo=im(c['photo']); camera=Ground.load(c['camera'])
    inv=np.linalg.inv(load(work/'plan.json')['screenshot_to_ground']); rows=load(work/'measurements.json')['groups']
    b=load(work/'before.json')['marks']; index=[]
    for row in rows:
        if not row['conflict'] and row['group'] not in c.get('review_extra',[]): continue
        marks=[m for m in b if m['group']==row['group']]
        drone=[m['drone'] for m in row['match_detail'] if max(m['before_ft'])>1.]
        aer_marks=[dict(m,pts=apply(inv,m['ground_ft']).tolist()) for m in marks]
        proposal=[dict(m,pts=camera.to_photo(np.add(m['ground_ft'],row['proposal_ft'])).tolist(),source='both') for m in marks]
        hits=[dict(pts=camera.to_photo(p).tolist(),source='drone') for p in drone]
        left=bounds([m['pts'] for m in aer_marks],aer.shape[1::-1],20)
        right=bounds([m['pts'] for m in marks+proposal+hits],photo.shape[1::-1],55)
        if left is None or right is None: continue
        def card(img, xy, ms, caption):
            x,y,u,v=xy; raw=img[y:v,x:u]; over=draw(raw,ms,(x,y),1)
            factor=min(720/raw.shape[1],370/raw.shape[0],2.7)
            raw,over=[cv.resize(q,None,fx=factor,fy=factor,interpolation=cv.INTER_CUBIC) for q in (raw,over)]
            return np.vstack([header(raw,caption),header(over,'Same crop with guides')])
        l=card(aer,left,aer_marks,'AERIAL | raw source'); r=card(photo,right,marks+proposal+hits,'DRONE | raw source')
        pad=lambda a:cv.copyMakeBorder(a,0,max(l.shape[0],r.shape[0])-a.shape[0],0,0,cv.BORDER_CONSTANT,value=(25,25,25))
        name=f"{row['id']}.jpg"; jpg(judge/name,np.hstack([pad(l),pad(r)]))
        index.append(dict(id=row['id'],file=name,group=row['group'],proposal_ft=row['proposal_ft'],
                          conflicts=[dict(id=m['id'],offsets_ft=m['before_ft']) for m in row['match_detail'] if max(m['before_ft'])>1.]))
    save(judge/'index.json',index)
