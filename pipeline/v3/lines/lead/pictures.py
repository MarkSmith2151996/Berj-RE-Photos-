"""Vector-only export and diagnostic contact sheets."""
from pathlib import Path
import shutil
import cv2 as cv
import numpy as np
from ..natural.ground import apply
from ..droneagent.compare import image,write,Frame,svg,draw


def vectors(ms,transform):
    return [(m['id'],transform(m['pts']),'#36dcff' if m.get('owner')=='aerial' else '#ff812e') for m in ms]


def label(img,text):
    result=cv.copyMakeBorder(img,42,0,0,0,cv.BORDER_CONSTANT,value=(30,25,20))
    cv.putText(result,text,(10,29),0,.68,(255,255,255),1,cv.LINE_AA)
    return result


def publish(root,c,g,f,plan,h,raw,result,aerial,drops,rejected,mode):
    photo=image(c['photo'])
    private=root/'pictures';private.mkdir(exist_ok=True)
    out=Path(c['out'])/'vectors'
    if mode=='merged': out.mkdir(exist_ok=True,parents=True)
    for key,job in plan['jobs'].items():
        a,b=np.asarray(job['bounds'])
        size=(b-a)*f.res
        scale=min(12.,2200/max(size))
        frame=Frame(f.g0+a*f.res,1/scale,np.ceil(scale*size).astype(int),f.R)
        src=frame.from_photo_img(photo,g)
        vec=vectors(result,frame.to_px)
        merged=draw(src,vec,2)
        if mode=='initial':
            folder=root/f'review{key}';folder.mkdir(exist_ok=True)
            write(folder/'raw.jpg',src);write(folder/'merged.jpg',merged)
        else:
            svg(out/f'sector-{key}.svg',src.shape,vec)
            alone=draw(src,vectors(raw,frame.to_px),2)
            write(private/f'sector-{key}.jpg',np.hstack([label(img,t) for img,t in zip((src,alone,merged),('Drone','Trace','Merged'))]))
    if mode=='initial': return
    shutil.copyfile(root/'sharp.jpg',private/'sharpness.jpg')
    vec=vectors(result,g.to_photo)
    svg(out/'photo.svg',photo.shape,vec)
    write(private/'lot.jpg',label(draw(photo,vec,3),'Orange: drone    /    Cyan: aerial fill or unconfirmed'))
    full=Frame(f.g0,f.res/2,[f.w*2,f.h*2],f.R)
    td=full.from_photo_img(photo,g)
    vec=vectors(result,full.to_px)
    svg(out/'skeleton.svg',td.shape,vec)
    sheet=np.hstack([label(td,'Drone'),label(draw(np.full_like(td,24),vec,2),'Ground drawing')])
    write(private/'skeleton.jpg',sheet)
    write(root/'preview.jpg',cv.resize(sheet,(1200,round(1200*sheet.shape[0]/sheet.shape[1]))))
    overhead=image(c['aerial']);overhead=overhead[:,:overhead.shape[1]//c['panels']]
    for name,ms,keys in [('aerial',aerial,drops),('audit',raw,rejected)]:
        panels=[]
        for m in ms:
            if m['id'] not in keys: continue
            p=m['pts'];width=420
            scale=width/(np.ptp(p,axis=0).max()+12)
            center=(p.max(0)+p.min(0))/2
            view=Frame(center-width/scale/2,1/scale,[width,width],np.eye(2))
            drone=view.from_photo_img(photo,g)
            left=cv.warpPerspective(overhead,view.s@h,(width,width)) if name=='aerial' else drone
            if name=='aerial' and m.get('source')=='coarse': left=np.zeros_like(drone)
            panels.append(label(np.hstack([draw(left,vectors([m],view.to_px),2),drone]),m['id']+' : '+str(keys[m['id']])))
        for i in range(0,len(panels),6): write(private/f'{name}-{i//6+1}.jpg',np.vstack(panels[i:i+6]))
