"""All contenders use fill(image, hole, context); the image has an erased hole."""
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .cases import Case, SEED, draw_tracks
from ..remover import fraser_center as r
from ..remover.rowfit import warp_stalls
from ..yardstick import fakehole as f


class Unavailable(RuntimeError):
    pass


@dataclass
class Context:
    case: Case
    migan: Path | None = None
    gpt_dir: Path | None = None
    combo: tuple | None = None
    audit: dict = field(default_factory=dict)


def blur(a, s):
    return cv2.GaussianBlur(a.astype('float32'),(0,0),s)


def contain(image, hole, values):
    out = image.copy()
    out[hole] = np.clip(np.rint(values[hole]),0,255).astype('uint8')
    return out


def telea(image,hole,c):
    return cv2.inpaint(image,hole.astype('uint8')*255,6,cv2.INPAINT_TELEA)


def shifted(image,hole,c):
    case=c.case
    if case.ddx is not None:
        donor=np.roll(image,-case.ddx,axis=1)
        assert not np.any(np.roll(hole,-case.ddx,axis=1)&hole)
        return donor
    # New real scenarios have no RE-026 measured asphalt shift. Choose the
    # same-depth side with maximal support, and fill gaps with baseline Telea.
    best=None
    for offset in range(60,image.shape[1],12):
        for d in (offset,-offset):
            safe=~np.roll(case.reject,-d,axis=1)
            if d>0:
                safe[:, -d:]=False
            else:
                safe[:, :-d]=False
            n=int((safe&hole).sum())
            if best is None or n>best[0]:
                best=(n,d,safe&hole)
    _,d,use=best
    c.audit['same_depth_shift']=d
    out=telea(image,hole,c); out[use]=np.roll(image,-d,axis=1)[use]
    return out


def asphalt_only(image,hole,c):
    return f.paste_with_tone(image,shifted(image,hole,c),hole)


def fixed_shift(image,hole,c):
    p=c.case.fixed
    if p is None:
        p=f.row_period(f.lab_l(image),(0,0,image.shape[1],image.shape[0]),hole | c.case.keep)[:2]
    c.audit['fixed_period']=p
    donor,_=f.stall_copy(image,hole | c.case.keep | c.case.shadow,p)
    missing=hole & ~donor.any(axis=2)
    if missing.any():
        donor[missing]=shifted(image,hole,c)[missing]
    return f.paste_with_tone(image,donor,hole)


def row_fit(image,hole,c):
    case=c.case
    if case.real:
        args={**case.row_legacy}; sl=args.pop('sl')
        result, proof=r.build(**args)
        c.audit['legacy_mapped_px']=proof[4]
        return result[sl]
    donor,mapped=warp_stalls(image,hole,hole,case.row,y_range=case.yr) if case.row else (image.copy(),np.zeros_like(hole))
    if case.strip:
        lo,hi=case.strip
        phase=np.arange(hole.shape[1])%(2*(hi-lo))
        dx=lo+np.minimum(phase,2*(hi-lo)-phase)
        plain=image[:,dx].astype('float32')
        overlap=hole[:,dx] & hole
        if overlap.any():
            plain[overlap]=shifted(image,hole,c)[overlap]
    else:
        plain=shifted(image,hole,c).astype('float32')
    detail=np.clip(plain-blur(plain,6),-5,4)
    base=f.tone_from_surroundings(image,hole | f.dil(f.paint(f.lab_l(image)) & ~hole,3))
    stripe=f.paste_with_tone(image,donor,hole).astype('float32')
    g=draw_tracks(hole.shape,case.row.tracks(),7) if case.row else np.zeros_like(hole)
    blend=(blur(g,1)*mapped)[...,None]
    fill=(base+detail)*(1-blend)+stripe*blend
    if case.row is None:
        for p in case.profiles:
            r.clone_profile(fill,hole,p,np.ones_like(hole))
    return contain(image,hole,fill)


def tone(image,hole,c):
    safe=~c.case.reject
    base=f.tone_from_surroundings(image,~safe,sigma=14)
    if not safe.any():
        raise Unavailable('no clean pavement tone support')
    poor=base.mean(axis=2) < 10
    base[poor]=np.median(image[safe],axis=0)
    return base


def cut(cost):
    """Minimum-error path across a top or left overlap, one step per column."""
    h,w=cost.shape
    a=cost[:,0].copy(); pred=np.zeros((h,w),np.int16)
    for i in range(1,w):
        prev=np.vstack((np.r_[np.inf,a[:-1]],a,np.r_[a[1:],np.inf]))
        choice=prev.argmin(axis=0)
        pred[:,i]=np.arange(h)+choice-1
        a=cost[:,i]+prev.min(axis=0)
    j=int(np.argmin(a)); path=np.empty(w,int)
    for i in range(w-1,-1,-1):
        path[i]=j; j=pred[j,i]
    return np.arange(h)[:,None] >= path


def quilt(src,image,hole,c):
    """Same-depth 64/16 overlap quilting; shrink only when clean donor support runs out."""
    safe=~c.case.reject
    rng=np.random.default_rng(SEED)
    yy,xx=np.where(hole); H,W=hole.shape
    field=np.zeros_like(src); seen=np.zeros_like(hole); size_used={}
    # Size fallback chosen per case before constructing its grid; never use forbidden donors.
    for size in (64,48,32,24,16,12):
        sy,sx=np.where(cv2.boxFilter(safe.astype('float32'),-1,(size,size),normalize=False,anchor=(0,0))
                       [:H-size+1,:W-size+1] >= size*size-.5)
        if not len(sx):
            continue
        bins=np.arange(yy.min(),yy.max()+1,8)
        if np.max(np.min(abs(bins[:,None]-(sy+size//2)[None,:]),axis=1)) <= 48 or size==12:
            break
    else:
        raise Unavailable('no clean quilting donors as small as 12 px')
    overlap=min(16,size//3) if size!=64 else 16
    hop=size-overlap
    for y in range(int(max(0,yy.min()-overlap)),int(yy.max())+1,hop):
        for x in range(int(max(0,xx.min()-overlap)),int(xx.max())+1,hop):
            dh,dw=min(size,H-y),min(size,W-x); sl=np.s_[y:y+dh,x:x+dw]
            if not hole[sl].any():
                continue
            dest=field[sl]; old=seen[sl]; both=old.copy()
            depth=np.abs(sy+size//2-(y+dh//2))
            pool=np.flatnonzero(depth<=max(28,int(depth.min())+10))
            pool=rng.choice(pool,min(96,len(pool)),replace=False)
            tiles=src[sy[pool,None,None]+np.arange(dh)[None,:,None],sx[pool,None,None]+np.arange(dw)[None,None,:]]
            error=np.mean((tiles[:,both]-dest[both])**2,axis=(1,2)) if both.any() else np.zeros(len(pool))
            loss=error+.025*depth[pool]
            j=int(rng.choice(np.argsort(loss)[:8])); tile=tiles[j]
            cost=np.mean((tile-dest)**2,axis=2); use=np.ones((dh,dw),bool)
            top,left=min(overlap,dh),min(overlap,dw)
            if old[0].any():
                use[:top]&=cut(np.where(old[:top],cost[:top],0))
            if old[:,0].any():
                use[:,:left]&=cut(np.where(old[:,:left],cost[:,:left],0).T).T
            use |= ~old
            dest[use]=tile[use]; old[:]=True
            size_used[int(size)]=size_used.get(int(size),0)+1
    assert seen[hole].all()
    c.audit['quilt_patch_sizes']=size_used
    return np.where(seen[...,None],field,src)


def strip_lines(values,hole,c,enabled=None):
    case=c.case
    for profile in case.profiles:
        label=profile[0]
        if enabled is not None and not enabled(label):
            continue
        hatch=case.hatch if case.hatch is not None else np.ones_like(hole)
        r.clone_profile(values,hole,profile,hatch)
    return values


def grain(image,hole,c,kind):
    img=image.astype('float32'); base=tone(image,hole,c)
    filled=np.where(c.case.reject[...,None],base,img)
    if kind=='patchmatch':
        import patchmatch as pm
        pm.set_random_seed(SEED)
        pm.set_verbose(False)
        # Keep unknown/paint/obstacles out of the donor pool; use a depth regularity guide.
        yy,xx=np.indices(hole.shape,dtype='float32')
        coord=np.stack((xx*.12, yy*2, yy*0),axis=-1)
        plate=pm.inpaint_regularity(np.clip(np.rint(filled),0,255).astype('uint8'),hole,coord,
                     global_mask=c.case.reject & ~hole,patch_size=3,guide_weight=1.0).astype('float32')
        p=np.where(hole[...,None],plate,filled)
        ret=np.zeros_like(p); safe=~c.case.reject
        inner=hole & ~f.dil(~hole,6)
        y=np.where(hole)[0]; near=(np.arange(hole.shape[0])[:,None]>=y.min()) & (np.arange(hole.shape[0])[:,None]<=y.max())
        use=safe & near
        for lo,hi in ((0,1.5),(1.5,4),(4,12)):
            band=(blur(p,lo) if lo else p)-blur(p,hi)
            gain=np.clip(band[use].std(axis=0)/np.maximum(band[inner].std(axis=0),.08),.6,3)
            ret+=band*gain
        return np.clip(ret,-12,12)
    if kind=='surface':
        # Quilt the native texture surface, then Laplacian-pyramid seam blend
        # against the exposed pixels. Normalize low-frequency donor lighting.
        q=quilt(filled,image,hole,c)
        q=q-blur(q,16)+base
        exposed=np.where(c.case.reject[...,None],base,img)
        return pyramid_blend(q,exposed,hole)-base
    residual=np.clip(filled-blur(filled,12),-10,10)
    return quilt(residual,image,hole,c)


def pyramid_blend(a,b,hole):
    gp=[hole.astype('float32')]; aa=[a]; bb=[b]
    for _ in range(3):
        gp.append(cv2.pyrDown(gp[-1])); aa.append(cv2.pyrDown(aa[-1])); bb.append(cv2.pyrDown(bb[-1]))
    out=aa[-1]*gp[-1][...,None]+bb[-1]*(1-gp[-1][...,None])
    for i in range(2,-1,-1):
        size=aa[i].shape[1::-1]; w=gp[i][...,None]
        out=cv2.pyrUp(out,dstsize=size)+(aa[i]-cv2.pyrUp(aa[i+1],dstsize=size))*w+(bb[i]-cv2.pyrUp(bb[i+1],dstsize=size))*(1-w)
    return out


def integer_stalls(image,hole,c):
    case=c.case
    if case.row is None:
        # No stall segments: measured integer lateral asphalt transfer only.
        d=shifted(image,hole,c).astype('float32'); base=tone(image,hole,c)
        return contain(image,hole,strip_lines(base+np.clip(d-blur(d,12),-12,12),hole,c))
    row=case.row; H,W=hole.shape; xx=np.arange(W)-row.origin
    z=row.lines[:,0,None]+row.lines[:,1,None]*xx
    donor=image.astype('float32').copy(); valid=np.zeros_like(hole)
    avoid=f.dil(hole|case.keep|case.shadow,2)
    ys,xs=np.where(hole); segment=(ys[None,:]>=z[:,xs]).sum(axis=0)-1
    for start in range(int(xs.min()),int(xs.max())+1,36):
        center=min(W-1,start+18)
        for s in np.unique(segment):
            for k in (1,-1,2,-2,3,-3,4,-4,5,-5):
                if not 0<=s<len(z) or not 0<=s+k<len(z):
                    continue
                d=int(round(z[s+k,center]-z[s,center]))
                use=(xs>=start)&(xs<start+36)&(segment==s)&(ys+d>=0)&(ys+d<H)&~valid[ys,xs]
                use[use]&=~avoid[ys[use]+d,xs[use]]
                donor[ys[use],xs[use]]=image[ys[use]+d,xs[use]]; valid[ys[use],xs[use]]=True
    base=tone(image,hole,c); residual=grain(image,hole,c,'residual')
    d=f.paste_with_tone(image,donor,hole).astype('float32')-f.tone_from_surroundings(image,hole)
    mix=np.clip(blur(valid,1.25),0,1)[...,None]
    values=base+np.where(valid[...,None],d*mix+residual*(1-mix),residual)
    c.audit['integer_copy_px']=int(valid.sum())
    return contain(image,hole,strip_lines(values,hole,c,lambda k: k.startswith(('wire','hatch'))))


@lru_cache(maxsize=1)
def onnx(path):
    import onnxruntime as ort
    opts=ort.SessionOptions(); opts.intra_op_num_threads=2
    return ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])


def low_structure(image,hole,c,method):
    base=tone(image,hole,c)
    if method=='migan':
        if not c.migan or not c.migan.is_file():
            raise Unavailable('MI-GAN ONNX weights unavailable')
        p=onnx(c.migan).run(None,{'image':np.ascontiguousarray(image[...,::-1].transpose(2,0,1)[None]),
                        'mask':(~hole)[None,None].astype('uint8')*255})[0][0].transpose(1,2,0)[...,::-1]
        return base+np.clip(blur(p,11)-base,-12,12)*.65
    from .external import gpt_plate
    p, use, metadata=gpt_plate(c.gpt_dir,c.case,image)
    c.audit.update(metadata)
    good=use & ~c.case.reject
    if good.sum() < 128:
        raise Unavailable('GPT crop has insufficient unmasked clean pavement for gains')
    gains=np.clip(((p[good]*image[good]).sum(axis=0)/np.maximum((p[good]**2).sum(axis=0),1)),.65,1.5)
    c.audit['gpt_bgr_gain']=gains.tolist()
    return base+np.clip(blur(np.where(use[...,None],p*gains,base),11)-base,-14,14)


def layered(image,hole,c,kind):
    base=low_structure(image,hole,c,kind) if kind in ('migan','gpt') else tone(image,hole,c)
    texture=grain(image,hole,c,kind if kind in ('patchmatch','surface') else 'residual')
    return contain(image,hole,strip_lines(base+texture,hole,c))


def components(image,hole,c,structure,texture):
    base=tone(image,hole,c)
    # Hybrid uses the selected structure candidate's measured corridor signal
    # and the selected texture candidate's non-structural high/mid bands.
    s=METHODS[structure](image,hole,c).astype('float32')
    t=METHODS[texture](image,hole,c).astype('float32')
    t=np.where(hole[...,None],t,np.where(c.case.reject[...,None],base,image))
    texture=np.clip(t-blur(t,12),-12,12)
    # Suppress the selected texture candidate's own lines in a guard corridor.
    q=grain(image,hole,c,'residual')
    corridor=np.clip(blur(f.dil(c.case.trace,4),1.1),0,1)[...,None]
    texture=texture*(1-corridor)+q*corridor
    ridge=np.clip(s-blur(s,6),-32,45)
    structure=np.clip((blur(s,14)-base),-9,9)
    return contain(image,hole,base+.70*structure+texture+ridge*corridor)


def hybrid(image,hole,c):
    return components(image,hole,c,*c.combo)


METHODS={'telea':telea,'asphalt_only':asphalt_only,'fixed_shift':fixed_shift,'row_fit':row_fit,
         'row_real_grain':lambda i,h,c:layered(i,h,c,'residual'),'integer_stalls':integer_stalls,
         'one_surface':lambda i,h,c:layered(i,h,c,'surface'),'pypatchmatch':lambda i,h,c:layered(i,h,c,'patchmatch'),
         'migan':lambda i,h,c:layered(i,h,c,'migan'),'gpt':lambda i,h,c:layered(i,h,c,'gpt'),'hybrid':hybrid}


def fill(image,hole,context,method):
    """Adapter enforces erased input, uint8 native output and exact exterior."""
    assert hole.any() and not image[hole].any()
    values=METHODS[method](image,hole,context)
    assert values.shape==image.shape
    out=values.copy(); out[~hole]=image[~hole]
    return out
