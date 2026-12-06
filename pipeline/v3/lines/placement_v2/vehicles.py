"""Conservative contour-only tire-contact proxy and row-shift falsification."""
import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .fit import project


def contacts(mask,h):
    scale=mask.shape[1]/5280
    contours=cv.findContours(mask.astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0]
    results=[]
    for c in contours:
        _,_,w,ht=cv.boundingRect(c)
        if cv.contourArea(c)<1500*scale**2 or min(w,ht)<max(10,round(20*scale)) or w>330*scale:
            continue
        p=c[:,0]; x0=p[:,0].min(); bottom=np.full(w,-np.inf)
        np.maximum.at(bottom,p[:,0]-x0,p[:,1]); i=np.flatnonzero(np.isfinite(bottom))
        y=gaussian_filter1d(np.interp(np.arange(w),i,bottom[i]),max(1,2*scale))
        peak,properties=find_peaks(y,distance=max(2,int(.22*w)),prominence=max(1.6*scale,.028*ht))
        good=(peak>.06*w)&(peak<.94*w); peak=peak[good]; strength=properties['prominences'][good]
        if len(peak)<2:
            continue
        a,b=sorted(peak[np.argsort(strength)[-2:]])
        if not .22*w <= b-a <= .83*w:
            continue
        ground=project(h,[[x0+a,bottom[a]],[x0+b,bottom[b]]]); length=np.linalg.norm(np.diff(ground,axis=0))
        if np.isfinite(ground).all() and 3<=length<=16:
            results.append(ground)
    return np.asarray(results).reshape(-1,2,2)


def vehicle_check(fitted,pairs):
    results={}; shifts=(0.,-.5,.5,-1.,1.)
    for k,r in fitted.items():
        p=r['base']; base=p[0,0]; step=(p[-1,0]-base)/(len(p)-1); span=p[0,1]-base
        axis=span/np.linalg.norm(span)
        v=(pairs-base)@np.linalg.inv(np.stack([step,span],axis=1)).T
        delta=pairs[:,1]-pairs[:,0]
        alignment=np.abs(delta@axis)/np.maximum(1e-6,np.linalg.norm(delta,axis=1))
        local=((v[...,0]>=-1.25)&(v[...,0]<=len(p)+.25)&(v[...,1]>=-.15)&(v[...,1]<=1.15)).all(axis=1)
        n=int(local.sum()); values=[]
        for shift in shifts:
            off=v[local,:,0]-shift; band=np.floor(off)
            room=((v[local,:,1]>=0)&(v[local,:,1]<=1)&(off>=0)&(off<len(p)-1)).all(axis=1)
            centered=np.maximum(0,1-2*np.abs(off.mean(axis=1)-band[:,0]-.5))
            values.append(float(np.sum(room*(band[:,0]==band[:,1])*centered*alignment[local]**4)/max(1,n)))
        winner=int(np.argmax(values)); margin=float(values[winner]-sorted(values)[-2]); clear=n>=2 and values[winner]>=.18 and margin>=.075
        results[k]=dict(local_pairs=n,scores=dict(zip(map(str,shifts),values)),winner_stall_shift=shifts[winner],margin=margin,
                        correct_clearly_best=bool(clear and winner==0),clear=bool(clear))
    green=[k for k,r in fitted.items() if r['status']=='green']; hits=sum(results[k]['correct_clearly_best'] for k in green)
    passed=bool(green and hits/len(green)>=.8)
    if passed:
        for k,r in fitted.items():
            test=results[k]
            if r['status']!='red' or not test['clear']:
                continue
            p=r['base']; step=(p[-1,0]-p[0,0])/(len(p)-1)
            r.update(paths=p+test['winner_stall_shift']*step,status='blue',states=['blue']*len(p),car_promoted=True)
    return results,dict(candidate_pairs=len(pairs),correct=hits,green=len(green),passed=passed,
                        promoted=[k for k,r in fitted.items() if r.get('car_promoted')])
