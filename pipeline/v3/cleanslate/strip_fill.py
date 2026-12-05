"""Native same-row donors scored on an unedited surrounding ring."""
import cv2 as cv
import numpy as np

from .concrete import crop, dilate, inward, u8


def donor(frame, box, core, support, ground, forbidden, preferred=()):
    x,y,r,b=box; cur=frame[y:b,x:r]; sit=ground[y:b,x:r]&~forbidden[y:b,x:r]
    ring=dilate(support,12)&~support&sit
    if not core.any() or ring.sum()<24: return None
    offsets=[*preferred,*((dx,dy) for dy in (0,-6,6,-14,14,-26,26,-42,42)
                        for dx in (-250,-180,-132,-96,-64,-40,0,40,64,96,132,180,250))]
    best=None
    for dx,dy in dict.fromkeys(offsets):
        if not(dx or dy): continue
        target=(x+dx,y+dy,r+dx,b+dy)
        valid=crop(ground,target)&~crop(forbidden,target,True)
        if not valid[support].all(): continue
        pairs=ring&valid
        if pairs.sum()<.5*ring.sum(): continue
        pix=crop(frame,target); s=pix[pairs].astype(np.float32); t=cur[pairs].astype(np.float32)
        # Additive adaptation matches local color while keeping texture gain exactly 1.
        delta=np.clip(np.median(t-s,axis=0),-24,24)
        err=float(np.median(np.mean(abs(t-s-delta),axis=1)))
        grade=err+.025*abs(dy)+.003*abs(dx)
        if (dx,dy) in preferred: grade-=.75
        if best is None or grade<best[0]: best=(grade,pix,delta,dx,dy,err)
    if best is None or best[-1]>25: return None
    _,pix,delta,dx,dy,err=best
    a=inward(support,10); a[core&support]=255
    return u8(pix.astype(np.float32)+delta),a,dict(dx=dx,dy=dy,ring_error=round(err,2),tone_offset=delta.tolist(),gain=1)
