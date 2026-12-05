"""Local paint screening and same-depth copy/blend for registered slabs."""
import cv2 as cv
import numpy as np


def spread(mask, r):
    return cv.dilate(mask.astype(np.uint8),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0


def px(width, nominal): return max(1,round(width*nominal/5280))


def signals(im):
    f=im.astype(np.float32)
    b,g,r=cv.split(f)
    l=cv.cvtColor(f,cv.COLOR_BGR2GRAY)
    side=px(im.shape[1],27)|1
    return [cv.subtract(a,cv.blur(a,(side,side))) for a in ((r+g)/2-b,l,b-r)]


def scan(im, allowed, prior, flagged):
    y,w,b=signals(im)
    saturation=np.maximum(np.maximum(im[...,0],im[...,1]),im[...,2])-np.minimum(np.minimum(im[...,0],im[...,1]),im[...,2])
    strong=(y>8)|(b>8)|((w>12)&(saturation<48))
    weak=(y>4)|(b>4)|((w>7)&(saturation<44))
    corroborated=prior|flagged
    seeds=allowed & (strong | (weak & corroborated))
    n,labels,stats,_=cv.connectedComponentsWithStats(seeds.astype(np.uint8),connectivity=8)
    result=np.zeros_like(allowed)
    a_scale=(im.shape[1]/5280)**2
    minimum=lambda a:max(2,round(a*a_scale))
    for i,(x,z,width,height,area) in enumerate(stats[1:],1):
        if area<minimum(7):
            continue
        sl=np.s_[z:z+height,x:x+width]; m=labels[sl]==i
        near=corroborated[sl][m].mean()
        chrom=np.maximum(y[sl][m],b[sl][m])
        if (area>=minimum(15) and (near>.16 or (max(height,width)>=px(im.shape[1],14) and np.median(chrom)>7))) or (area>=minimum(8) and near>.6 and chrom.max()>10):
            result[sl]|=m
    return result & allowed


def blend(base, rgb, alpha):
    a=alpha.astype(np.uint16)[...,None]
    return ((base.astype(np.uint16)*(255-a)+rgb.astype(np.uint16)*a+127)//255).astype(np.uint8)


def wipe(im, allowed, prior, flagged):
    core=scan(im,allowed,prior,flagged)
    unit=lambda n:px(im.shape[1],n)
    target=spread(core,unit(4))&allowed
    unsafe=spread(target,unit(3))|~allowed
    out=im.copy()
    n,labels,stats,_=cv.connectedComponentsWithStats(target.astype(np.uint8),connectivity=8)
    ledger=[]
    opacity=np.zeros(target.shape,np.uint8)
    offsets=[(dx,dy) for d in map(unit,(10,18,29,43,63,106)) for dx,dy in
             ((d,0),(-d,0),(0,d),(0,-d),(d,d//2),(-d,-d//2))]
    h,w=target.shape
    chunks=[]
    depths=cv.distanceTransform(target.astype(np.uint8),cv.DIST_L2,5)
    side=unit(96); pad=unit(6)
    for k,(x,y,bw,bh,_) in enumerate(stats[1:],1):
        for z in range(y,y+bh,side):
            for u in range(x,x+bw,side):
                bw_,bh_=min(side,x+bw-u),min(side,y+bh-z)
                if (labels[z:z+bh_,u:u+bw_]==k).any(): chunks.append((k,u,z,bw_,bh_))
    for k,x,y,bw,bh in chunks:
        a,b,c,d=max(0,x-pad),max(0,y-pad),min(w,x+bw+pad),min(h,y+bh+pad)
        sl=np.s_[b:d,a:c]; m=np.zeros((d-b,c-a),bool)
        m[y-b:y-b+bh,x-a:x-a+bw]=(labels[y:y+bh,x:x+bw]==k)
        ring=spread(m,unit(5))&~unsafe[sl]
        source=im[sl].astype(np.float32)
        best=None
        for dx,dy in offsets:
            if a+dx<0 or c+dx>w or b+dy<0 or d+dy>h:
                continue
            s=np.s_[b+dy:d+dy,a+dx:c+dx]
            bad=unsafe[s]; valid=ring&~bad
            if bad[m].any() or valid.sum()<12:
                continue
            patch=im[s].astype(np.float32)
            error=(source-patch)[valid][::max(1,int(valid.sum())//160)]; tone=np.median(error,axis=0)
            score=np.mean(np.abs(error-tone))+.26*np.max(np.abs(tone))+.035*abs(dy)+.012*abs(dx)
            if best is None or score<best[0]:
                best=(score,patch+tone,dx,dy)
        if best is None:
            # Split/partial donor fallback: nearest permitted same-surface pixels,
            # with a larger distance cost vertically (perspective changes with depth).
            choices=[]
            for dx,dy in offsets:
                if 0<=a+dx and c+dx<=w and 0<=b+dy and d+dy<=h:
                    s=np.s_[b+dy:d+dy,a+dx:c+dx]; valid=ring&~unsafe[s]
                    if valid.sum()<12: continue
                    p=im[s].astype(np.float32); err=(source-p)[valid][::max(1,int(valid.sum())//160)]; tone=np.median(err,axis=0)
                    choices.append((np.mean(np.abs(err-tone))+.035*abs(dy)+.012*abs(dx),p+tone,~unsafe[s]))
            patch=source.copy(); remaining=m.copy()
            for _,p,valid in sorted(choices,key=lambda t:t[0]):
                take=remaining&valid; patch[take]=p[take]; remaining[take]=False
                if not remaining.any(): break
            alpha_support=m&~remaining; direction=None
        else:
            _,patch,dx,dy=best; alpha_support=m; direction=[dx,dy]
        alpha=np.clip(depths[sl]/unit(3),0,1); alpha[~alpha_support]=0
        opacity[sl][m]=np.rint(255*alpha[m]).astype(np.uint8)
        donor=np.rint(patch).clip(0,255).astype(np.uint8)
        out[sl][m]=blend(im[sl],donor,opacity[sl])[m]
        ledger.append(dict(box=[int(x),int(y),int(x+bw),int(y+bh)],donor_shift=direction,
                           painted_core=int((core[sl]&m).sum()),unfilled=int((m&~alpha_support).sum())))
    return out,opacity,ledger


def paint_wipe(photo):
    from .photo import save,dump
    _,slab,lot,keep=photo.load(); allowed=lot&~keep
    prior=photo.get_mask(photo.paint,lot.shape)
    flagged=np.zeros_like(lot)
    for x,y,r,b in photo.data().get('paint_flag_boxes',[]): flagged[y:b,x:r]=True
    clean,_,patches=wipe(slab,allowed,prior,flagged)
    diff=np.any(clean!=slab,axis=2)
    assert not (diff&~allowed).any()
    save(photo.out/'clean.png',clean)
    save(photo.out/'wipe.png',np.dstack((clean,diff.astype(np.uint8)*255)))
    dump(photo.out/'paint_wipe.json',dict(patches=patches,changed_pixels=int(diff.sum()),
        residual_scan_pixels=int(scan(clean,allowed,prior,flagged).sum())))
