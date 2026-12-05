"""Native paint ridge extraction and per-row metric slot interpolation."""
import math

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares

from ..lotmodel.camera import ground, project
from .wipe import px


def evidence(im):
    b,g,r=cv.split(im.astype(np.float32)); l=(b+g+r)/3
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(px(im.shape[1],19)|1,)*2)
    def top(a): return cv.morphologyEx(a,cv.MORPH_TOPHAT,kernel)
    return {'white':top(l), 'yellow':.72*top(l)+.8*top((r+g)/2-b),
            'blue':top(b-r)+.25*top(b)}


def ridge(p, ink, allowed, radius=12, min_contrast=8):
    """Locate subpixel centerline from contrast across the stroke, not its edge."""
    p=np.asarray(p,float); d=p[1]-p[0]; length=np.linalg.norm(d)
    if length<4: return p,0.,np.empty((0,2)),None
    normal=d[::-1]*[-1,1]/length
    ts=np.linspace(.015,.985,max(8,min(170,int(length/1.5))))
    offsets=np.arange(-radius,radius+1,dtype=float)
    q=p[0]+ts[:,None]*d
    xy=(q[None,:,:]+offsets[:,None,None]*normal).astype(np.float32)
    vals=cv.remap(ink,xy[...,0],xy[...,1],cv.INTER_LINEAR)
    nearest=cv.remap(allowed,xy[...,0],xy[...,1],cv.INTER_NEAREST)>0
    # Ignore one-sided long object boundaries and prefer the interior of narrow ridges.
    v=np.maximum(0,vals-.42*(np.roll(vals,4,axis=0)+np.roll(vals,-4,axis=0)))
    v=np.where(nearest,v,0)
    rt=np.linspace(0,len(ts)-1,len(ts),dtype=int)
    t=np.linspace(0,1,len(ts))
    n=len(offsets)
    ia,ib=np.meshgrid(np.arange(n),np.arange(n)); ia,ib=ia.ravel(),ib.ravel()
    slopes=np.abs(ia-ib)<=max(5,radius)
    ia,ib=ia[slopes],ib[slopes]
    idx=np.rint(ia[:,None]*(1-t)+ib[:,None]*t).astype(int)
    strength=v[idx,rt]
    useful=nearest[idx,rt]
    score=(np.minimum(strength,23).sum(axis=1)/np.maximum(useful.sum(axis=1),.65*len(ts))
           -.036*(abs(ia-radius)+abs(ib-radius))-.035*abs(ia-ib))
    j=score.argmax(); center=idx[j]
    winners=np.argmax(v[np.clip(center[None,:]+np.arange(-2,3)[:,None],0,n-1),rt],axis=0)-2+center
    winners=winners.clip(0,n-1)
    good=(v[winners,rt]>=min_contrast)&(np.abs(winners-center)<=1)
    pixels=xy[winners,rt][good]
    support=float(good.mean())
    if len(pixels)>=5 and np.ptp(ts[good])>=.15:
        model=np.linalg.lstsq(np.c_[1-ts[good],ts[good]],offsets[winners[good]],rcond=None)[0]
        if np.max(np.abs(model))<=radius+2:
            p=p+model[:,None]*normal
    return p,support,pixels,(ts[good].min(),ts[good].max()) if good.any() else None


def solve_camera(shape, focal_prior, samples, *, height_ft, pitch_deg, yaw_deg, spacing_ft, span_ft):
    """Solve height/roll/pitch/focal from indexed visible stalls; yaw is DJI prior."""
    h,w=shape
    def rect(p):
        f,ht,pitch,roll=p
        return np.diag([ht,ht,1])@ground(shape,f,h/2-f*np.tan(pitch),np.tan(roll))
    def residual(p):
        hh=rect(p); err=[]
        for indices,lines in samples:
            q=project(hh,lines).reshape(-1,2,2)
            mids=q.mean(axis=1); span=q[:,1]-q[:,0]
            rates=np.diff(mids,axis=0)/np.diff(indices)[:,None]
            mean=np.median(rates,axis=0)
            err.extend((np.linalg.norm(rates,axis=1)-spacing_ft)/max(.5,spacing_ft*.11))
            err.extend(((rates-mean)/.8).ravel())
            err.extend(((span-np.median(span,axis=0))/1.3).ravel())
            # Earlier endpoint traces can be partial, so depth is an approximate prior.
            err.extend((np.linalg.norm(span,axis=1)-span_ft)/max(1.,span_ft*.22))
        f,ht,pitch,roll=p
        return np.r_[err,(f-focal_prior)/(w*.07),(ht-height_ft)/max(1,height_ft*.32),
                     (pitch-math.radians(pitch_deg))/.04,roll/.04]
    pitch0=np.clip(math.radians(pitch_deg),.035,1.54)
    opt=least_squares(residual,[focal_prior,height_ft,pitch0,0],
                      bounds=([focal_prior*.7,height_ft*.4,.025,-.25],[focal_prior*1.4,height_ft*2.6,1.56,.25]),
                      loss='soft_l1')
    f,ht,pitch,roll=opt.x
    yaw=math.radians(yaw_deg)
    en=np.array([[math.cos(yaw),math.sin(yaw),0],[-math.sin(yaw),math.cos(yaw),0],[0,0,1.]])
    raw=rect(opt.x)
    spacing=[]; depths=[]; angles=[]
    for indices,lines in samples:
        q=project(raw,lines).reshape(-1,2,2); mid=q.mean(axis=1); span=q[:,1]-q[:,0]
        rate=np.diff(mid,axis=0)/np.diff(indices)[:,None]
        spacing.extend(np.linalg.norm(rate,axis=1)); depths.extend(np.linalg.norm(span,axis=1))
        axis=np.median(rate,axis=0); cos=np.abs(span@axis)/(np.linalg.norm(span,axis=1)*np.linalg.norm(axis))
        angles.extend(np.degrees(np.arccos(np.clip(cos,0,1))))
    return en@raw,dict(focal_px=float(f),focal_prior_px=focal_prior,height_ft=float(ht),height_m=float(ht*.3048),
                       pitch_deg=float(-np.degrees(pitch)),roll_deg=float(np.degrees(roll)),yaw_seed_deg=yaw_deg,
                       sample_count=sum(len(x) for x,_ in samples),median_spacing_ft=float(np.median(spacing)),
                       median_seed_span_ft=float(np.median(depths)),median_acute_angle_deg=float(np.median(angles)))


def pattern(indices, observed, count, photo_to_feet):
    """Robust independent endpoint tracks; predict only indexed slots of an evidenced row."""
    q=project(photo_to_feet,observed).reshape(-1,2,2)
    x=np.asarray(indices,float)
    d=np.c_[np.ones(len(x)),x]
    initial=np.linalg.lstsq(d,q.reshape(-1,4),rcond=None)[0]
    fit=least_squares(lambda a:(d@a.reshape(2,4)-q.reshape(-1,4)).ravel(),initial.ravel(),
                      loss='soft_l1',f_scale=1.5)
    target=(np.c_[np.ones(count),np.arange(count)]@fit.x.reshape(2,4)).reshape(-1,2)
    return project(np.linalg.inv(photo_to_feet),target).reshape(-1,2,2)


def discover(src, allowed):
    """Conservative native-streak proposals; geometry without evidence is not extrapolated."""
    width=src.shape[1]; peaks=evidence(src); gray=cv.cvtColor(src,cv.COLOR_BGR2GRAY)
    lines=cv.createLineSegmentDetector().detect(gray)[0]; out=[]
    if lines is None: return out
    lines=sorted(lines.reshape(-1,2,2),key=lambda p:-np.linalg.norm(p[1]-p[0]))
    used=np.zeros(allowed.shape,np.uint8); support=allowed.astype(np.uint8)*255
    for p in lines:
        length=np.linalg.norm(p[1]-p[0])
        if length<px(width,32): break
        xy=np.rint(np.linspace(*p,24)).astype(int); x,y=xy.T
        if (x<0).any() or (y<0).any() or (x>=width).any() or (y>=len(src)).any(): continue
        if not allowed[y,x].all() or (used[y,x]>0).mean()>.33: continue
        b,g,r=np.median(src[y,x],axis=0)
        color='yellow' if (r+g)/2-b>23 else 'blue' if b-r>23 else 'white'
        q,score,points,_=ridge(p,peaks[color],support,px(width,5),8)
        if score<.67: continue
        out.append(dict(photo_px=q.tolist(),type='paint_fragment',color=color,source='visible',
                        native_samples_px=points[::max(1,len(points)//28)].tolist()))
        cv.polylines(used,[np.rint(q).astype(np.int32)],False,255,px(width,10))
    return out


def row_tracks(marks):
    """Greedy collinear parallel families; track only rows evidenced by at least four strokes."""
    candidates=[m for m in marks if len(m['photo_px'])==2 and m.get('type') in ('paint_fragment','stall_line')]
    rem=set(range(len(candidates))); rows=[]
    while rem:
        i=min(rem); rem.remove(i)
        p=np.asarray(candidates[i]['photo_px'],float); d=p[1]-p[0]; length=np.linalg.norm(d)
        if length<1: continue
        d/=length; normal=d[::-1]*[-1,1]; origin=p.mean(axis=0); seq=[(0.,i,p)]
        for j in sorted(rem):
            q=np.asarray(candidates[j]['photo_px'],float)
            if candidates[j]['color']!=candidates[i]['color']: continue
            delta=q[1]-q[0]; span=np.linalg.norm(delta)
            if not .63*length<span<1.57*length or abs(delta@d/span)<.985: continue
            rel=q.mean(axis=0)-origin; off=rel@normal
            if abs(rel@d)>.38*length or abs(off)>9*length or abs(off)<.13*length: continue
            seq.append((off,j,q if delta@d>0 else q[::-1]))
        seq.sort(key=lambda t:t[0]); filtered=[seq[0]]
        for item in seq[1:]:
            if item[0]-filtered[-1][0]>.13*length: filtered.append(item)
        if len(filtered)<4: continue
        dif=np.diff([r[0] for r in filtered]); spacing=np.median(dif)
        slots=np.r_[0,np.cumsum(np.maximum(1,np.rint(dif/spacing)).astype(int))]
        if np.mean(np.abs(dif/spacing-np.rint(dif/spacing)))>.29: continue
        for _,j,_ in filtered: rem.discard(j)
        rows.append((slots,[t[2] for t in filtered],candidates[i]['color']))
    return rows


def build_layout(photo):
    from .photo import dump, save
    from .registration import photo_registration
    src,_,lot,keep=photo.load(); conf=photo.data(); occ=photo.get_mask(photo.occlusion,lot.shape)
    allowed=lot&~keep; seen=allowed&~occ
    marks=conf.get('visible_markings'); marks=discover(src,seen) if marks is None else marks
    marks=[dict(m,source='visible') for m in marks]
    if 'rows' in conf:
        rows=[(np.asarray(r['indices']),np.asarray(r['lines_px']),r['color']) for r in conf['rows'] if len(r['indices'])>=2]
    else: rows=row_tracks(marks)
    H,reg,sat,sat_transform=photo_registration(photo,src,allowed,rows)
    inverse=np.linalg.inv(H); valid=seen.astype(np.uint8)*255
    for slots,lines,color in rows:
        if len(slots)<3: continue
        predicted=pattern(slots,lines,int(slots.max())+1,H)
        for i in range(int(slots.min()),int(slots.max())):
            if i in slots: continue
            v=predicted[i]
            xy=np.rint(np.linspace(*v,31)).astype(int); x,y=xy.T
            if (x<0).any() or (x>=src.shape[1]).any() or (y<0).any() or (y>=len(src)).any(): continue
            if not allowed[y,x].any() or occ[y,x].mean()<.2: continue
            provenance='pattern'
            if sat is not None and reg['accepted']:
                q,score,_,_=ridge(project(sat_transform,v),evidence(sat)[color],np.full(sat.shape[:2],255,np.uint8),3,5)
                if score>.55: v=project(np.linalg.inv(sat_transform),q); provenance='satellite'
            marks.append(dict(type='stall_line',color=color,source=provenance,photo_px=v.tolist()))
    from .render import raster
    samples={}; elements=[]
    for m in marks:
        p=np.asarray(m['photo_px'],float)
        if not len(p)>=2 or not np.isfinite(p).all() or (np.c_[p,np.ones(len(p))]@H[2]<=0).any(): continue
        color=m['color']; q=project(H,p)
        e=dict(m,id=f'P{len(elements)+1:03d}',feet=q.tolist(),width_ft=1/3,fill=m.get('fill',False))
        sl,a=raster(e,inverse,lot.shape)
        if sl is None or not np.any((a>0)&allowed[sl]): continue
        if e['source']=='visible':
            pts=[p] if len(p)>2 else [np.linspace(*p,25)]
            x,y=np.rint(np.vstack(pts)).astype(int).T
            ok=(x>=0)&(y>=0)&(x<src.shape[1])&(y<len(src))
            x,y=x[ok],y[ok]; ok=valid[y,x]>0
            samples.setdefault(color,[]).extend(src[y[ok],x[ok]].tolist())
        if not samples.get(color) and e['source']!='visible': continue
        elements.append(e)
    palette={k:np.percentile(v,62,axis=0).round().astype(int).tolist() for k,v in samples.items() if v}
    elements=[e for e in elements if e['color'] in palette]
    measured=[]
    for slots,lines,color in rows:
        q=project(H,lines).reshape(-1,2,2); delta=np.diff(q.mean(axis=1),axis=0)/np.diff(slots)[:,None]
        axis=np.median(delta,axis=0); vec=q[:,1]-q[:,0]; span=np.linalg.norm(vec,axis=1)
        cosine=np.abs(vec@axis)/np.maximum(1e-8,span*np.linalg.norm(axis))
        measured.append(dict(color=color,spacing=float(np.median(np.linalg.norm(delta,axis=1))),
            length=float(np.median(span)),angle_deg=float(np.median(np.degrees(np.arccos(cosine.clip(0,1))))),
            row_axis=axis.tolist(),endpoints_px=[np.asarray(lines[0]).tolist(),np.asarray(lines[-1]).tolist()]))
    layout=dict(frame=list(lot.shape[::-1]),photo_to_feet=H.tolist(),units=reg['units'],
        palette_bgr=palette,elements=elements,rows=measured,registration=reg,
        fallback='no visible paint; no lines drawn' if not elements else None)
    dump(photo.out/'layout.json',layout)
    overlay=src.copy()
    for e in elements:
        color={'visible':(65,230,70),'pattern':(80,90,250),'satellite':(240,175,45)}[e['source']]
        p=np.asarray(e['photo_px']); cv.polylines(overlay,[p.round().astype(np.int32)],e['fill'],color,px(src.shape[1],3),cv.LINE_AA)
        if sat is not None: cv.polylines(sat,[project(sat_transform,p).round().astype(np.int32)],e['fill'],color,1,cv.LINE_AA)
    save(photo.out/'layout_on_image.jpg',overlay)
    if sat is not None: save(photo.out/'layout_on_satellite.jpg',sat)
