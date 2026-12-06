"""Bounded photo-space camera candidates and a projective horizon cross-check."""
import cv2 as cv
import numpy as np
from scipy.optimize import minimize

from .fit import project, sample, segpoints, transform


def basis(pitch,roll):
    slope=np.tan(np.deg2rad(roll))
    n=np.array([-slope,1,-np.tan(np.deg2rad(pitch))]); n/=np.linalg.norm(n)
    u=np.array([1,slope,0]); u/=np.linalg.norm(u)
    return np.stack([u,np.cross(u,n),n])


def candidate(rows,cal,h,x,ridge,neg,m,start,shape):
    """Search in photo projection, sampling the same native evidence via the locked frame."""
    required=('pitch_deg','roll_deg','height_m','focal_px')
    if not all(k in cal for k in required) or any(cal[k] is None for k in required):
        return x,h,dict(state='no physical camera parameters')
    p,r,ht,f=(float(cal[k]) for k in required)
    cx,cy=cal.get('principal_px',(shape[1]/2,shape[0]/2))
    ki=np.array([[1/f,0,-cx/f],[0,1/f,-cy/f],[0,0,1.]])
    b0=basis(p,r); inv=np.linalg.inv(b0@ki)
    meta=cal.get('xmp',{}) if start=='metadata' else {}
    seed=np.array([meta.get('pitch_deg') or p,meta.get('roll_deg',r),meta.get('height_m') or ht],float)
    if not np.isfinite(seed).all():
        seed=np.array([p,r,ht])
    limit=np.array([2.8,1.25,ht*.13]); lock=np.array([p,r,ht])
    seed=np.clip(seed,lock-limit,lock+limit)
    points=np.concatenate([r['paths'] for r in rows.values()]); anchor=points.mean(axis=(0,1))
    q=segpoints(points-anchor,21)
    target=transform(anchor,x)
    def camera(v):
        pp,rr,hh=v
        return np.diag([hh/ht,hh/ht,1])@h@inv@basis(pp,rr)@ki
    guess=project(camera(seed)@np.linalg.inv(h),[target])[0]
    initial=np.r_[x[:2],guess,seed]
    probe=cv.GaussianBlur(ridge,(0,0),2)
    def objective(v):
        pix=m@h@np.linalg.inv(camera(v[4:]))
        good=sample(probe,pix,transform(q,v)); bad=sample(neg,pix,transform(q,v))
        return -(np.minimum(40,good)-15*bad).mean()+.065*np.sum(((v[4:]-lock)/limit)**2)
    bounds=[(x[0]-5,x[0]+5),(.92,1.08),*((a-28,a+28) for a in guess),*zip(lock-limit,lock+limit)]
    res=minimize(objective,initial,method='Nelder-Mead',bounds=bounds,
                 options=dict(maxiter=270,initial_simplex=np.vstack([initial,initial+np.diag([.45,.006,1,1,.25,.17,.38])]))).x
    tx=res[:4].copy(); tx[2:4]-=transform(anchor,[tx[0],tx[1],0,0]); ch=camera(res[4:])
    return tx,ch,dict(state='fit',params=res[4:].tolist(),score=float(-objective(res)))


def remap(ridge,valid,neg,m,h,ch):
    matrix=m@ch@np.linalg.inv(m@h); size=ridge.shape[::-1]
    return (cv.warpPerspective(ridge,matrix,size),cv.warpPerspective(valid,matrix,size,flags=cv.INTER_NEAREST),
            cv.warpPerspective(neg,matrix,size,flags=cv.INTER_NEAREST))


def horizon(fitted,h,locked,width,tree):
    """Intersect two fitted parallel families; homogeneous coordinates handle infinity."""
    greens=[r for r in fitted.values() if r['status']=='green']
    if not greens:
        return None
    r=max(greens,key=lambda r:len(r['measured'])); p=r['base']; i,j=0,len(p)-1
    inv=np.linalg.inv(h)
    def line(seg):
        a,b=np.c_[project(inv,seg),np.ones(2)]
        c=np.cross(a,b); return c/np.linalg.norm(c[:2])
    v=np.cross(line(p[i]),line(p[j])); w=np.cross(line(p[[i,j],0]),line(p[[i,j],1]))
    edge=np.cross(v,w)
    at=lambda l:float(-(l[0]*width/2+l[2])/l[1]) if abs(l[1])>1e-12 else None
    y0,y1=at(locked[2]),at(edge)
    vp=lambda a:(a/a[2]).tolist() if abs(a[2])>1e-10 else (a/np.linalg.norm(a)).tolist()
    return dict(stall_vp=vp(v),row_vp=vp(w),row_at_center=y1,locked_row_at_center=y0,
                difference_from_lock_px=y1-y0 if y1 is not None and y0 is not None else None,
                tree_line_px=tree,difference_from_tree_px=y1-tree if tree is not None and y1 is not None else None)
