"""RE-114 shared box-to-outline step (B-box and C use exactly this file). Built from routines that already exist:
compact shapes  = thing() in the frozen fill.py (largest shape that differs from the ground around it, step 16)
surface marks   = the local-contrast rule in the frozen full.py (1.5 robust spreads)
standing lines  = thin_dark()/standing() in pipeline/v3/front/protect.py, same settings
wires           = a curve between two box corners on the strongest ridge; wires() in fill.py then follows it
ground classes  = the pipeline's own maps cut to the box.  No photo coordinates in here."""
import math,cv2,numpy as np
G=lambda a,q:cv2.GaussianBlur(a,(0,0),q)
K=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)
dil=lambda m,r:cv2.dilate(m.astype('uint8'),K(r))>0
STEP=16;PADSHARE=.35;MINAREA=.2;MINSPAN=.5;HID=.5;COVERED=.10   # settings, frozen before any render
class Ctx:
    def __init__(c,D,veh,lot,paint,maps,YB):
        c.D=D;c.veh=veh;c.paint=paint;c.maps=maps;c.YB=YB;c.H,c.W=veh.shape
        L=cv2.cvtColor(D,cv2.COLOR_BGR2LAB).astype('float32')[...,0];ok=(lot&~dil(veh,3)&~dil(paint,3)).astype('float32')
        s=.25;f=lambda x:cv2.resize(x,None,fx=s,fy=s,interpolation=cv2.INTER_AREA);w=G(f(ok),12.5);lo=G(f(L*ok),12.5)/np.maximum(w,1e-3)
        c.dl=G(L-cv2.resize(lo,(c.W,c.H)),.7);c.dl[cv2.resize(w,(c.W,c.H))<.01]=0;c.sdl=1.48*np.median(np.abs((L-cv2.resize(lo,(c.W,c.H)))[ok>0]))
        g=cv2.GaussianBlur(cv2.cvtColor(D,cv2.COLOR_BGR2GRAY),(0,0),.7);c.bh=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,K(4)).astype('float32');c.th=cv2.morphologyEx(g,cv2.MORPH_TOPHAT,K(4)).astype('float32')
        # standing-line reader, settings of protect.py at 5280 px: half width 10, length 49, leans -14..14, 5 spreads or 8
        hat=cv2.morphologyEx(np.uint8(L.clip(0,255)),cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_RECT,(21,1))).astype('float32');v=hat[ok>0];m=float(np.median(v));cut=max(8.,m+5*1.4826*float(np.median(np.abs(v-m))))
        thin=(hat>cut).astype('uint8');c.stand=np.zeros(thin.shape,bool)
        for t in(-14,-7,0,7,14):
            k=np.zeros((49,49),'uint8');dx,dy=math.sin(math.radians(t))*24,math.cos(math.radians(t))*24;cv2.line(k,(round(24-dx),round(24-dy)),(round(24+dx),round(24+dy)),1,1);c.stand|=cv2.morphologyEx(thin,cv2.MORPH_OPEN,k)>0
    def cut(c,b,p=0):
        x0,y0,x1,y1=b;x0=max(0,int(x0)-p);x1=min(c.W,int(x1)+p+1);y0=max(0,int(y0)-c.YB-p);y1=min(c.H,int(y1)-c.YB+p+1);return (np.s_[y0:y1,x0:x1],x0,y0) if x1>x0+1 and y1>y0+1 else None
def rings(c,m,x0,y0):
    cs,_=cv2.findContours(np.ascontiguousarray(m.astype('uint8')),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE);r=[[[int(p[0][0])+x0,int(p[0][1])+y0+c.YB] for p in q] for q in cs if len(q)>2];return r or None
def largest(q):
    n,l,st,_=cv2.connectedComponentsWithStats(q.astype('uint8'))
    if n<2:return None
    i=1+st[1:,4].argmax();z=(l==i).astype('uint8');cs,_=cv2.findContours(z,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cv2.drawContours(z,cs,-1,1,-1);return z>0,st[i]
def compact(c,b,surface=False):
    w,h=b[2]-b[0],b[3]-b[1];p=int(np.clip(PADSHARE*max(w,h),6,40));o=c.cut(b,p)
    if o is None:return None,'outside the working band'
    s,x0,y0=o;veh=c.veh[s];inn=np.zeros(veh.shape,bool);i,xx0,yy0=c.cut(b,3);inn[yy0-y0:yy0-y0+i[0].stop-i[0].start,xx0-x0:xx0-x0+i[1].stop-i[1].start]=True
    if veh[inn].mean()>HID:return None,'hidden by a removed vehicle'
    if surface:q=(c.dl[s]<-1.5*c.sdl)
    else:
        ring=~inn&~veh&~c.paint[s]
        if ring.sum()<40:ring=~inn&~veh
        if ring.sum()<40:return None,'ground around it not visible'
        v=G(c.D[s].astype('float32'),.6);q=np.abs(v-np.median(v[ring],0)).max(2)>STEP
    q=cv2.morphologyEx(cv2.morphologyEx((q&inn&~veh).astype('uint8'),cv2.MORPH_CLOSE,K(2)),cv2.MORPH_OPEN,K(1))>0;r=largest(q&inn)
    if r is None or r[1][4]<MINAREA*w*h or r[1][2]<MINSPAN*w or r[1][3]<MINSPAN*h:return None,'no clear shape in the box'
    return dict(rings=rings(c,r[0],x0,y0)),None
def pole(c,b):
    if b[3]-b[1]<49:return compact(c,b)
    o=c.cut(b,4)
    if o is None:return None,'outside the working band'
    s,x0,y0=o;q=c.stand[s];ys,xs=np.nonzero(q)
    if len(ys)<40:return None,'no standing line in the box'
    w_=np.ones(len(ys))
    for _ in range(12):f=np.polyfit(ys,xs,1,w=w_);e=xs-np.polyval(f,ys);w_=1/(1+(e/3)**2)
    k=np.abs(e)<8;rows=np.bincount(ys[k],minlength=q.shape[0]);on=np.nonzero(rows>=2)[0]
    if len(on)<.5*(b[3]-b[1]):return None,'standing line covers less than half the box'
    hw=float(np.clip(np.median(rows[on])/2,1.5,10));a0,a1=on[0],on[-1]
    if c.veh[s][min(a1+4,q.shape[0]-1),int(np.clip(np.polyval(f,a1),0,q.shape[1]-1))]:a1=q.shape[0]-1-4       # its foot is behind a removed vehicle: carry it to the end of the box
    X=lambda y:float(np.polyval(f,y))+x0;P=[[X(a0)-hw,a0],[X(a0)+hw,a0],[X(a1)+hw,a1],[X(a1)-hw,a1]]
    return dict(rings=[[[x,y+y0+c.YB] for x,y in P]],axis=[[X(a0),a0+y0+c.YB],[X(a1),a1+y0+c.YB]],width=2*hw),None
def wire(c,b):
    x0,y0,x1,y1=b;L=math.hypot(x1-x0,y1-y0)
    if L<60:return None,'too short to read'
    n=max(40,int(L/4));t=np.linspace(0,1,n);x=x0+(x1-x0)*t;ix=np.clip(np.round(x).astype(int),0,c.W-1);best=None
    sag,da,dz=[q.ravel()[:,None] for q in np.meshgrid(np.linspace(-.04,.04,17)*L,(-4,-2,0,2,4),(-4,-2,0,2,4),indexing='ij')]      # how far it hangs, and a small slack at each end
    for a,z in((y0,y1),(y1,y0)):
        Y=a+da+(z+dz-a-da)*t[None]+4*sag*(t*(1-t))[None];iy=np.round(Y-c.YB).astype(int);ok=(iy>=0)&(iy<c.H);iy=iy.clip(0,c.H-1);IX=np.broadcast_to(ix,iy.shape);ok&=~c.veh[iy,IX];k=ok.sum(1)
        for r_ in(c.bh,c.th):
            r=r_[iy,IX]*ok;m=np.where(k>=15,r.clip(0,20).sum(1)/np.maximum(k,1),-1);i=int(m.argmax())
            if best is None or m[i]>best[0]:best=(float(m[i]),float((r[i]>5).sum()/max(k[i],1)),x,Y[i])
    if best[1]<.6:return None,'no single line runs through the box'
    k=np.r_[0:len(t):5,len(t)-1];return dict(line=[[float(best[2][i]),float(best[3][i])] for i in k]),None
def crack(c,b):
    o=c.cut(b,2)
    if o is None:return None,'outside the working band'
    s,x0,y0=o;q=((c.bh[s]>5)&~c.veh[s]&~c.paint[s]).astype('uint8');n,l,st,_=cv2.connectedComponentsWithStats(q,connectivity=8);ok=st[:,4]>=12;ok[0]=False;q=ok[l];ys,xs=np.nonzero(q)
    if len(ys)<20 or (np.ptp(xs)<MINSPAN*(b[2]-b[0]) and np.ptp(ys)<MINSPAN*(b[3]-b[1])):return None,'no clear shape in the box'
    return dict(rings=rings(c,q,x0,y0)),None
def ground(c,b,names):
    o=c.cut(b)
    if o is None:return None,'outside the working band'
    s,x0,y0=o;q=np.zeros(c.veh[s].shape,bool)
    for n in names:q|=c.maps[n][s]
    return (dict(rings=rings(c,q,x0,y0)),None) if q.sum()>=200 else (None,'the ground map has nothing there')
def paintrings(c,b):
    o=c.cut(b)
    if o is None:return None
    s,x0,y0=o;return rings(c,c.paint[s]&~c.veh[s],x0,y0)
def outline(c,typ,b):
    if typ=='pole':return pole(c,b)
    if typ=='wire':return wire(c,b)
    if typ=='crack':return crack(c,b)
    if typ in('stain','wet','shade'):return compact(c,b,True)
    if typ=='curb':return ground(c,b,['concrete'])
    if typ=='grass':return ground(c,b,['grass'])
    if typ=='building':return ground(c,b,['building'])
    if typ=='concrete':
        o=c.cut(b)
        if o and c.maps['concrete'][o[0]].mean()>=.3:return ground(c,b,['concrete'])
    return compact(c,b)
