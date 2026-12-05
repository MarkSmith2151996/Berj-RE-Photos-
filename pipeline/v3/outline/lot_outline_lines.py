"""Scaled pipeline port of the outline-proto LSD/RTrees line assembly."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

PALETTE = np.uint8([[255,0,255],[0,255,255],[255,255,0],[0,0,255],[0,255,0],[255,128,0],[0,0,0]])
TYPES = ('lot', 'concrete', 'building', 'street', 'grass', 'other property', 'other')


def read_map(path):
    with Image.open(path) as im:
        a = np.asarray(im)
        if a.ndim == 2 and a.max() <= 6:
            return a.copy()
        rgb = np.asarray(im.convert('RGB'), dtype=np.int32)
    return np.stack([((rgb-col)**2).sum(2) for col in PALETTE]).argmin(0).astype(np.uint8)


def px(n, s):
    return max(1, round(n*s))


def morph(mask, n, fn=cv.erode):
    return fn(mask.astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*n+1, 2*n+1))) > 0


def edge(mask):
    return mask & ~morph(mask, 1)


def up(idx, c, shape, sigma):
    return cv.GaussianBlur(cv.resize((idx == c).astype(np.float32), shape[::-1]), (0,0), sigma)


def take(im, points):
    a = np.asarray(points, dtype=np.float32)
    return cv.remap(im, a[...,0].reshape(len(a),-1), a[...,1].reshape(len(a),-1),
                    cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def surface(img, idx, cars, y0, s):
    lab = cv.cvtColor(img[y0:], cv.COLOR_BGR2LAB).astype(np.float32)
    l = lab[...,0]
    blur = lambda a, sig: cv.GaussianBlur(a,(0,0),sig*s)
    f = [blur(lab,t) for t in (1,4)]
    for t in (3,8):
        f.append(np.sqrt(np.maximum(blur(l*l,t)-blur(l,t)**2,0))[...,None])
    f.append((l-blur(l,25))[...,None])
    f = np.concatenate(f, 2)
    p = [up(idx,c,img.shape[:2],3*s)[y0:] for c in range(7)]
    carz = morph(cars[y0:],px(10,s),cv.dilate)
    masks = [morph(v>.5,px(n,s)) for v,n in zip((p[0]+p[3]+p[5],p[1],p[2],p[4]),(30,9,25,15))]
    masks[0] &= ~carz; masks[1] &= ~carz
    rng = np.random.default_rng(0)
    cv.setRNGSeed(0)
    def fit():
        xs, ys = [], []
        for c,m in enumerate(masks):
            ids = np.flatnonzero(m)
            ids = rng.choice(ids, min(120000,len(ids)),replace=False)
            xs.append(f.reshape(-1,f.shape[2])[ids]); ys.append(np.full(len(ids),c,np.int32))
        if sum(bool(len(y)) for y in ys) < 2 or not len(ys[0]):
            return None
        rt = cv.ml.RTrees_create(); rt.setMaxDepth(14); rt.setMinSampleCount(20); rt.setActiveVarCount(3)
        rt.setTermCriteria((cv.TERM_CRITERIA_MAX_ITER,60,0))
        rt.train(np.concatenate(xs), cv.ml.ROW_SAMPLE, np.concatenate(ys))
        return rt
    def votes(rt, z):
        result = np.zeros((len(z),4), np.float32)
        if rt is not None:
            for i in range(0,len(z),100000):
                raw = rt.getVotes(np.ascontiguousarray(z[i:i+100000]),0)
                val = raw[1:].astype(np.float32)
                result[i:i+len(val),raw[0]] = val / np.maximum(val.sum(1,keepdims=True),1)
        return result
    rt = fit()
    yy,xx = np.where(p[1]>.5)
    if len(xx) and rt is not None:
        ok = votes(rt,f[yy,xx])[:,1] > .6
        masks[1][:] = False; masks[1][yy[ok],xx[ok]] = True; masks[1] &= ~carz
        rt = fit()
    lot = p[0]>.5
    prob = np.zeros(img.shape[:2]+(4,),np.float32)
    yy,xx = np.where(morph(edge(lot),px(90,s),cv.dilate))
    for i in range(0,len(xx),100000):
        j = slice(i,i+100000)
        prob[y0+yy[j],xx[j]] = votes(rt,f[yy[j],xx[j]])
    return prob


def contours(idx, shape, s):
    h,w = shape
    g = up(idx,0,shape,3*s) > .5
    soft = [up(idx,c,shape,4*s) for c in range(1,7)]
    cs,hier = cv.findContours(g.astype(np.uint8), cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
    out = []
    for i,cnt in enumerate(cs):
        p = cnt[:,0].astype(np.float32)
        if len(p)<3:
            continue
        small = len(p)<px(80,s)
        ps = p if small else gaussian_filter1d(p,5*s,axis=0,mode='wrap')
        t = np.roll(ps,-px(4,s),axis=0) - np.roll(ps,px(4,s),axis=0)
        n = np.c_[t[:,1],-t[:,0]]; n /= np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-6)
        q = np.clip(np.round(ps+5*s*n).astype(int),0,[w-1,h-1])
        n[g[q[:,1],q[:,0]]] *= -1
        sample = ps[:,None] + np.arange(6,29)[None,:,None]*s*n[:,None]
        typ = 1+np.stack([take(a,sample).mean(1) for a in soft],axis=1).argmax(1)
        typ = np.stack([sum(np.roll(typ==j,k) for k in range(-px(15,s),px(15,s)+1)) for j in range(1,7)]).argmax(0)+1
        border = (ps[:,0]<3*s)|(ps[:,0]>w-1-3*s)|(ps[:,1]>h-1-3*s)|(ps[:,1]<3*s)
        out.append(dict(ps=ps,nrm=n,typ=typ,hole=hier[0,i,3]>=0,small=small,q=ps.copy(),
                        src=np.zeros(len(p),np.uint8),border=border,lines=[]))
    return out


def segments(img, y0, s):
    gray = cv.GaussianBlur(cv.cvtColor(img[y0:],cv.COLOR_BGR2GRAY),(0,0),s)
    seg = cv.createLineSegmentDetector(cv.LSD_REFINE_STD).detect(gray)[0]
    if seg is None:
        return np.empty((0,4),np.float32)
    seg = seg.reshape(-1,4); seg[:,[1,3]] += y0
    return seg[np.linalg.norm(seg[:,2:]-seg[:,:2],axis=1)>=30*s]


def assembly(cs, seg, ev, lab, s):
    v = seg[:,2:]-seg[:,:2]; lens = np.linalg.norm(v,axis=1)
    ang = np.degrees(np.arctan2(v[:,1],v[:,0])) % 180
    mids = (seg[:,:2]+seg[:,2:])/2
    for c in cs:
        if c['small']:
            continue
        p,n,q,typ,src = (c[k] for k in ('ps','nrm','q','typ','src'))
        npts = len(p)
        vs = cv.approxPolyDP(p.reshape(-1,1,2),8*s,True)[:,0]
        ids = sorted({int(np.argmin(((p-z)**2).sum(1))) for z in vs})
        for start,end in zip(ids,ids[1:]+[ids[0]+npts]):
            ix = np.arange(start,end+1)%npts
            tc = np.bincount(typ[ix]).argmax()
            if len(ix)<90*s or tc not in ev or (typ[ix]==tc).mean()<.7 or c['border'][ix].mean()>.3:
                continue
            a,b = p[ix[[0,-1]]]; length = np.linalg.norm(b-a)
            if length<90*s:
                continue
            u = (b-a)/length; nv = np.array([-u[1],u[0]]); nv *= np.sign(nv@n[ix].mean(0))
            da = abs((ang-np.degrees(np.arctan2(u[1],u[0]))+90)%180-90)
            along, off = (mids-a)@u,(mids-a)@nv
            keep = np.flatnonzero((da<=7)&(abs(off)<=36*s)&(along>-.25*lens)&(along<length+.25*lens))
            if not len(keep):
                continue
            keep = keep[np.argsort(off[keep])]; best = None
            for group in np.split(keep,np.flatnonzero(np.diff(off[keep])>2.5*s)+1):
                cov = np.zeros(int(length/s)+1,bool)
                for j in group:
                    lo,hi = np.sort(np.clip((seg[j].reshape(2,2)-a)@u/s,0,length/s)).astype(int)
                    cov[lo:hi+1] = True
                if cov.mean()<.4:
                    continue
                pts = np.r_[seg[group,:2],seg[group,2:]]; w = np.tile(lens[group],2)
                mu = np.average(pts,axis=0,weights=w)
                du = np.linalg.svd((pts-mu)*np.sqrt(w[:,None]),full_matrices=False)[2][0]; du *= np.sign(du@u)
                dn = np.array([-du[1],du[0]]); dn *= np.sign(dn@nv)
                pos = mu+np.linspace((a-mu)@du,(b-mu)@du,max(2,int(length/(2*s))))[:,None]*du
                band = np.arange(3,12,2)[None,:,None]*s*dn
                trimmed = lambda v: np.mean(np.sort(v.mean(1))[int(.1*len(v)):max(1,int(.9*len(v)))])
                delta = trimmed(take(ev[tc],pos[:,None]-band))-trimmed(take(ev[tc],pos[:,None]+band))
                score = cov.mean()*delta-.004*abs(off[group].mean()/s)
                if delta>=.25 and (best is None or score>best[0]):
                    best = score,mu,du,dn,float(cov.mean()),float(delta)
            if best is not None:
                _,mu,du,dn,coverage,delta = best
                q[ix] = mu+((q[ix]-mu)@du)[:,None]*du; src[ix] = 2
                c['lines'].append(dict(mu=mu,du=du,dn=dn,tc=int(tc),start=start,end=end,coverage=coverage,contrast=delta))
        best_d = np.full(npts,np.inf); best_q = q.copy()
        for ln in c['lines']:
            mu,du,dn,tc,start,end = (ln[k] for k in ('mu','du','dn','tc','start','end'))
            own = (p[[start%npts,end%npts]]-mu)@du
            lo,hi = int(own.min())-px(1600,s),int(own.max())+px(1600,s)
            ss = np.arange(lo,hi+1); pts = mu+ss[:,None]*du
            band = (np.arange(1,5)+.5)[None,:,None]*s*dn
            strength = gaussian_filter1d(np.linalg.norm(take(lab,pts[:,None]+band).mean(1)-take(lab,pts[:,None]-band).mean(1),axis=1),6*s)
            ref = strength[(ss>=own.min())&(ss<=own.max())]
            ok = (strength>=max(5,.4*np.median(ref))) & np.all((pts>2*s)&(pts<np.array(lab.shape[1::-1])-3*s),axis=1)
            ok = cv.morphologyEx(ok[None].astype(np.uint8),cv.MORPH_CLOSE,np.ones((1,2*px(40,s)+1),np.uint8))[0]>0
            for direction, origin in ((1,end),(-1,start)):
                for step in range(1,min(npts,px(2500,s))):
                    j = (origin+step*direction)%npts
                    d, along = abs((p[j]-mu)@dn), (p[j]-mu)@du
                    k = round(along)-lo
                    if src[j]==2 or c['border'][j] or typ[j] not in (1,2,4) or d>(80 if tc==2 else 30)*s or not 0<=k<len(ok) or not ok[k]:
                        break
                    if d<best_d[j]:
                        best_d[j]=d; best_q[j]=mu+along*du
        got = np.isfinite(best_d); q[got] = best_q[got]; src[got] = 3


def mask(cs, shape, key='q'):
    out = np.zeros(shape,np.uint8)
    for hole in (False,True):
        for c in cs:
            if c['hole'] == hole:
                cv.fillPoly(out,[np.round(c[key]).astype(np.int32)],0 if hole else 255)
    return out


def run(img, idx, cars, *, scale=None):
    if not (idx==0).any():
        raise ValueError('Color map contains no lot pixels')
    s = img.shape[1]/5280 if scale is None else scale
    y0 = max(0,int(np.flatnonzero((idx==0).any(1))[0]*img.shape[0]/idx.shape[0])-px(200,s))
    prob = surface(img,idx,cars,y0,s)
    cs = contours(idx,img.shape[:2],s); seg = segments(img,y0,s)
    lab = cv.cvtColor(cv.GaussianBlur(img,(0,0),s),cv.COLOR_BGR2LAB).astype(np.float32)
    car = cv.GaussianBlur(cars.astype(np.float32),(0,0),s)
    assembly(cs,seg,{1:np.maximum(prob[...,0],car),2:np.maximum(1-prob[...,2],car)},lab,s)
    return cs,prob,lab,seg


def inputs(image, colormap, cars):
    img = cv.imread(str(image)); idx = read_map(colormap)
    if img is None or min(img.shape[:2])<24:
        raise ValueError('Missing or undersized source image')
    if abs((img.shape[1]/img.shape[0])/(idx.shape[1]/idx.shape[0])-1)>.015:
        raise ValueError('Source and color map framing/aspect mismatch')
    body = np.zeros(img.shape[:2],bool) if cars is None else np.asarray(Image.open(cars).convert('L'))>0
    if body.shape != img.shape[:2]:
        raise ValueError('Vehicle mask must match the source frame')
    return img,idx,body


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('image','colormap','out','cars'):
        parser.add_argument('--'+field,type=Path,required=field!='cars')
    parser.add_argument('--clf',choices=['rtrees'],default='rtrees')
    a = parser.parse_args(); img,idx,cars = inputs(a.image,a.colormap,a.cars)
    cs,_,_,_ = run(img,idx,cars)
    cv.imwrite(str(a.out),mask(cs,img.shape[:2]))
    print(json.dumps({name:{'samples':sum(int((c['typ']==i).sum()) for c in cs),
                            'line':sum(int(((c['typ']==i)&(c['src']>=2)).sum()) for c in cs)}
                      for i,name in enumerate(TYPES)}))
