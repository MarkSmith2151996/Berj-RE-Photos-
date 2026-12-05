"""Source-only ground-feature proposals, signed contrast checks and tight replay."""
import cv2 as cv
import numpy as np

from .concrete import dilate, u8
from .outline import polygon, rim


def ellipse(r):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*r+1,)*2)


def luminance(im):
    return cv.cvtColor(im, cv.COLOR_BGR2LAB)[:,:,0].astype(np.float32)


def proposals(src, lot, vehicles, paint, water):
    """Compact bright/dark regions against masked half-scale local background."""
    half=lambda m: cv.resize(m.astype(np.uint8),None,fx=.5,fy=.5,interpolation=cv.INTER_NEAREST)>0
    g=cv.resize(luminance(src),None,fx=.5,fy=.5,interpolation=cv.INTER_AREA)
    sm=cv.medianBlur(u8(g),5).astype(np.float32)
    valid=half(dilate(lot,10)&~dilate(vehicles,12)&~water); p=half(dilate(paint,4)); ground=half(lot)
    ok=(valid&~p).astype(np.float32)
    d=(sm-cv.GaussianBlur(sm*ok,(0,0),45)/np.maximum(cv.GaussianBlur(ok,(0,0),45),.001))*valid
    grad=np.hypot(cv.Sobel(sm,cv.CV_32F,1,0),cv.Sobel(sm,cv.CV_32F,0,1))
    result=[]
    for sign,is_pad in [(1,True),(-1,True),(-1,False),(1,False)]:
        q=(d*sign>(8 if is_pad else 12)) & valid & (True if is_pad else ~p)
        q=cv.morphologyEx(q.astype(np.uint8),cv.MORPH_OPEN,ellipse(6 if is_pad else 1))
        q=cv.morphologyEx(q,cv.MORPH_CLOSE,ellipse(3 if is_pad else 2))
        contours,_=cv.findContours(q,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area=cv.contourArea(c)*4
            if not ((4800<=area<=38000) if is_pad else (65<=area<3000)): continue
            x,y,w,h=cv.boundingRect(c); s=np.s_[y:y+h,x:x+w]
            m=polygon((h,w),c[:,0,:],(x,y)); solidity=area/max(4*cv.contourArea(cv.convexHull(c)),1)
            a,b=cv.minAreaRect(c)[1]; rect=area/max(4*a*b,1); aspect=max(a,b)/max(min(a,b),1)
            ell=False
            if len(c)>=5:
                ea,eb=cv.fitEllipse(c)[1]; ell=.7<=area/max(np.pi*ea*eb,1)<=1.25
            contrast=float(np.median(d[s][m])*sign); sharp=float(np.median(grad[s][rim(m)]))
            if not (ground[s][m].mean()>=.70 and contrast>=20 and sharp>=(40 if is_pad else 35)): continue
            if not (solidity>=.78 and (rect>=.62 or ell) and aspect<=(5 if is_pad else 6)): continue
            result.append(dict(type='concrete_pad' if is_pad else ('elongated_fixture' if aspect>2.6 else 'cover_or_drain'),box=[2*x,2*y,2*(x+w),2*(y+h)],polygon=(2*c[:,0,:]).tolist(),polarity=sign,contrast=round(contrast,2),sharpness=round(sharp,2),found_by=['local_background']))
    return sorted(result,key=lambda r:(r['box'][1],r['box'][0]))


def component(src, row):
    """Fit a native component to reviewed box/seed; fill holes such as a pad's inset cover."""
    x,y,r,b=row['box']; h,w=src.shape[:2]
    box=(max(0,x-24),max(0,y-24),min(w,r+24),min(h,b+24)); l,t,a,z=box
    g=luminance(src[t:z,l:a]); hint=np.zeros(g.shape,bool); hint[y-t:b-t,x-l:r-l]=True
    if 'trace' in row:
        return box,polygon(g.shape,row['trace'],(l,t))
    pad=row['type'] in ('concrete_pad','panel'); sign=row.get('polarity',1 if pad else -1)
    candidate=(g-np.median(g[~dilate(hint,3)]))*sign > (8 if pad else 14)
    candidate &= dilate(hint,2)
    m=cv.morphologyEx(candidate.astype(np.uint8),cv.MORPH_OPEN,ellipse(5 if pad else 1))
    m=cv.morphologyEx(m,cv.MORPH_CLOSE,ellipse(4 if pad else 2))
    contours,_=cv.findContours(m,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    if not contours: return box,np.zeros_like(hint)
    return box,polygon(g.shape,max(contours,key=cv.contourArea)[:,0,:])


def presence(src, dst, m, ring):
    """Measure signed level retention and native structural agreement on the feature."""
    if m.sum()<6 or ring.sum()<8: return dict(ratio=None,correlation=None,present=False)
    g,h=luminance(src),luminance(dst)
    a=float(np.median(g[m])-np.median(g[ring])); b=float(np.median(h[m])-np.median(h[ring]))
    support=dilate(m,2); hp=lambda im:(im-cv.GaussianBlur(im,(0,0),2))[support]
    p,q=hp(g),hp(h); ncc=float(np.dot(p,q)/max(np.linalg.norm(p)*np.linalg.norm(q),.01))
    ratio=b/a if abs(a)>=8 else None
    ok=ncc>=.50 and (ratio is None or ratio>=.50)
    return dict(ratio=round(ratio,3) if ratio is not None else None,correlation=round(ncc,3),present=bool(ok))


def paste(src, dst, m, allowed, occlusion, paint, pad=False):
    """Paste source only where geometry is observable and permitted; no speculative fill."""
    ring=dilate(m,14)&~dilate(m,5)&allowed&~occlusion&~paint
    if not m.any() or (m&(~allowed|occlusion)).sum()>.40*m.sum() or ring.sum()<20:
        return None
    forbid=~allowed|occlusion|(False if pad else paint)
    if (m&forbid).any(): return None  # whole feature or no automatic replay
    a=cv.GaussianBlur(dilate(m,2).astype(np.float32),(9,9),2); a[m]=1; a[forbid]=0
    gain=np.clip(np.median(dst[ring],axis=0)/np.maximum(np.median(src[ring],axis=0),1),.85,1.15)
    return u8(src.astype(np.float32)*gain),u8(a*255),gain.tolist()
