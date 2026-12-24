"""Safety net around one stage. No coordinates, names or property values in here.
flag  : structure that was in the stage's input, is gone from its output, outside the stage's allowed area
fix   : put the stage's own input pixels back, only in that spot, never inside the allowed area"""
import cv2,numpy as np,json,sys,hashlib
W0=5280
def k(r):return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)
def dil(m,r):return cv2.dilate(m.astype('uint8'),k(r))>0
def guard(ref,*ims):
    for n,i in ims:
        if i is None or i.shape[:2]!=ref.shape[:2]: raise SystemExit(f'STOP: {n} is {None if i is None else i.shape[:2]}, photo is {ref.shape[:2]}')
def bp(im,s):
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype('float32')
    return cv2.GaussianBlur(lab,(0,0),1.0*s)-cv2.GaussianBlur(lab,(0,0),12*s)
def allowed(removed,shadow,paint,s):
    return dil(removed|shadow,max(2,round(6*s)))|dil(paint,max(2,round(5*s)))
def flag(before,after,allow,s,floor=None):
    a,b=bp(before,s),bp(after,s)
    lost=np.sqrt((a**2).sum(2))-np.sqrt((b**2).sum(2))           # contrast that was there and is not any more
    lost=cv2.GaussianBlur(lost,(0,0),2*s)
    ch=(cv2.absdiff(before,after).max(2)>0)
    pool=ch&~allow
    v=lost[pool]; med=np.median(v); mad=1.4826*np.median(np.abs(v-med))
    t=max(med+6*mad,10.0) if floor is None else floor            # 6 robust sigmas of this photo's own pavement change
    hot=(lost>t)&pool
    j=cv2.morphologyEx(hot.astype('uint8'),cv2.MORPH_CLOSE,k(max(2,round(14*s))))
    n,lab,st,_=cv2.connectedComponentsWithStats(j)
    out=[]
    for i in range(1,n):
        x,y,w,h,_=st[i]; sl=np.s_[y:y+h,x:x+w]; m=(lab[sl]==i)
        area=int((hot[sl]&m).sum())
        if area<250*s*s: continue
        out.append(dict(box=[int(x),int(y),int(x+w),int(y+h)],hot_px=area,strength=float(lost[sl][hot[sl]&m].sum()),label=i))
    out.sort(key=lambda o:-o['strength'])
    for q,o in enumerate(out,1):o['id']=f'S{q:02d}'
    return out,lab,hot,t,lost
