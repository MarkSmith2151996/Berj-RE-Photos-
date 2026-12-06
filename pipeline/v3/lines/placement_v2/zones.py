"""Local hatch evidence, Fourier stripe phase and paint-boundary proposals."""
import cv2 as cv
import numpy as np
from scipy.optimize import minimize

from .fit import project, rotate, sample, segpoints
from ..templates import axis, stripes


def region(ridge,valid,m,p,pad=8):
    coords=project(m,p); px=pad*m[0,0]
    lo=np.maximum(0,np.floor(coords.min(axis=0)-px).astype(int))
    hi=np.minimum(ridge.shape[::-1],np.ceil(coords.max(axis=0)+px).astype(int))
    x,y=lo; X,Y=hi
    if x>=X or y>=Y:
        return None
    local=m.copy(); local[:2,2]-=lo
    return ridge[y:Y,x:X],valid[y:Y,x:X],local


def poly(p,m,shape):
    out=np.zeros(shape,np.uint8)
    cv.fillPoly(out,[np.rint(project(m,p)).astype('int32')],1)
    return out


def stripe_read(ink,valid,m,p,skip):
    k=max(3,round(.6*m[0,0])*2+1)
    inside=cv.erode(poly(p,m,ink.shape),np.ones((k,k),'uint8'),borderType=cv.BORDER_CONSTANT,borderValue=0)>0
    y,x=np.nonzero(inside & (valid>0))
    if len(x)<30:
        return None
    feet=project(np.linalg.inv(m),np.c_[x,y]); center=feet.mean(axis=0)
    values=np.maximum(ink[y,x]-5,0); ac=values-values.mean()
    if values.sum()<30:
        return None
    edges=np.roll(p,-1,axis=0)-p; long=edges[np.linalg.norm(edges,axis=1)>=3]
    edge_angle=np.rad2deg(np.arctan2(long[:,1],long[:,0])); best=None
    periods=np.arange(3.15,4.66,.1)
    for a in range(0,180,3):
        if skip and np.any(abs((a-edge_angle+90)%180-90)<10):
            continue
        n=axis(a+90); off=(feet-center)@n
        if np.ptp(off)<6:
            continue
        amps=np.exp((-2j*np.pi)*off[:,None]/periods).T @ ac
        i=int(abs(amps).argmax()); strength=float(abs(amps[i])/values.sum())
        if best is None or strength>best['strength']:
            period=float(periods[i]); phase=float((-np.angle(amps[i])*period/(2*np.pi)+center@n)%period)
            best=dict(angle_deg=a,spacing_ft=period,phase_ft=phase,strength=strength)
    return best


def fit_zones(zones,fitted,zt,ridge,valid,frame):
    result=[]
    for z in zones:
        s=z['settings']; striped=z['type']=='striped_zone'
        p=zt(z,np.asarray(s['outline_ft'] if striped else s['endpoints_ft'],float))
        if np.allclose(p[0],p[-1]): p=p[:-1]
        owner=z.get('row')
        if owner not in fitted:
            owner=min(fitted,key=lambda k:np.min(np.linalg.norm(fitted[k]['base'].mean(axis=1)-p.mean(axis=0),axis=1)))
        status='blue' if fitted[owner]['status']!='red' else 'red'
        record=dict(id=z['id'],type=z['type'],owner=owner,status=status,outline=p)
        result.append(record)
        if not striped:
            continue
        reg=region(ridge,valid,frame,p,14)
        record.update(before=None,after=None,trace=None)
        if reg is None:
            continue
        ink,v,m=reg; center=p.mean(axis=0)
        bright=np.maximum(ink-9,0)*(v>0)
        rim_kernel=np.ones((max(3,round(1.3*m[0,0])|1),)*2,'uint8')
        def strengths(q):
            inner=poly(q,m,ink.shape)
            ring=(cv.dilate(inner,rim_kernel)-inner)>0
            a=(inner>0)&(v>0); b=ring&(v>0)
            inside=bright[a].sum()/max(18,a.sum()); outside=bright[b].sum()/max(12,b.sum())
            edges=segpoints(np.stack([q,np.roll(q,-1,axis=0)],axis=1),25,0,1)
            edge=np.minimum(26,sample(bright,m,edges)).mean()
            return inside-outside, float(edge),float(a.sum()/max(1,inner.sum()))
        def shift(x): return rotate(p-center,x[0])+center+x[1:]
        def score(x):
            d,e,vis=strengths(shift(x))
            return -d-.6*e+.11*np.linalg.norm(x[1:])+.037*abs(x[0])+max(0,.32-vis)*12
        grid=[[0,x,y] for x in range(-6,7,2) for y in range(-6,7,2)]
        start=np.asarray(min(grid,key=score),float)
        x=minimize(score,start,method='Nelder-Mead',bounds=[(-10,10),(-7,7),(-7,7)],
                   options=dict(maxiter=80,initial_simplex=np.vstack([start,start+np.diag([2,.7,.7])]))).x
        q=shift(x); d,e,vis=strengths(q)
        record['fit']=dict(density_contrast=float(d),edge_strength=e,visible=vis)
        if vis>=.31 and d+.6*e>=3.1:
            record.update(status='green',outline=q)
            record['before']=stripe_read(ink,v,m,q,True)
            record['after']=stripe_read(ink,v,m,q,False)
            # Connect stripe ridges across gaps, then take the local dense component.
            h=poly(q,m,ink.shape)
            nearby=cv.dilate(h,np.ones((round(5*m[0,0])|1,)*2,'uint8'))>0
            binary=((bright>=8)&nearby).astype('uint8')
            k=max(3,round(3.5*m[0,0])|1)
            connected=cv.morphologyEx(binary,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(k,k)))
            contours=cv.findContours(connected,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
            old=sum(strengths(q)[:2]); trace=dict(before=old,after=None,accepted=False)
            if contours:
                contour=max(contours,key=cv.contourArea)
                approx=cv.approxPolyDP(contour,.46*m[0,0],True)[:,0]
                if len(approx)>=3:
                    traced=project(np.linalg.inv(m),approx)
                    candidate=sum(strengths(traced)[:2]); a0=cv.contourArea(q.astype('float32'))
                    ratio=cv.contourArea(traced.astype('float32'))/max(.01,a0)
                    cover=lambda s:float(bright[poly(s,m,ink.shape)>0].sum())
                    trace.update(after=candidate,area_ratio=ratio,paint_before=cover(q),paint_after=cover(traced))
                    if .55<=ratio<=2.1 and candidate>old and cover(traced)>cover(q)*1.025:
                        trace.update(accepted=True)
                        record['outline']=traced
                        record['traced_stripes']=[stripe_read(ink,v,m,traced,skip) for skip in (True,False)]
            record['trace']=trace
    compare=[r for r in result if r['status']=='green' and r.get('after')]
    strengths=lambda key:sum((r.get(key) or {}).get('strength',0) for r in compare)
    use_skip=strengths('before')>=strengths('after')
    for r in result:
        if r['type']!='striped_zone':
            continue
        p=r['outline']; chosen=r.get('before' if use_skip else 'after')
        if r.get('traced_stripes'):
            chosen=r['traced_stripes'][int(not use_skip)] or chosen
        z=next(z for z in zones if z['id']==r['id']); s=z['settings']
        if not chosen:
            e=p[1]-p[0]; q=np.asarray(s['outline_ft']); orig=q[1]-q[0]
            delta=np.rad2deg(np.arctan2(e[1],e[0])-np.arctan2(orig[1],orig[0])); a=(s['stripe_angle_deg']+delta)%180
            chosen=dict(angle_deg=float(a),spacing_ft=3.9,phase_ft=float(p.mean(axis=0)@axis(a+90)%3.9),strength=None)
        r['stripe']=chosen
        r['paths']=list(stripes(p,chosen['angle_deg'],chosen['spacing_ft'],chosen['phase_ft']))
    return result,dict(use_skip=use_skip,strength_before=strengths('before'),strength_after=strengths('after'),n=len(compare))
