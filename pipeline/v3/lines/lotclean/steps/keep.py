"""RE-120: the four rules that keep run D from damaging what is not pavement. Each works only behind its own switch; without the switches nothing here is called.
General rules; no photo names, no places. Sizes are for a photo 5280 px wide, the size this code is written for."""
import json,cv2,numpy as np
G=lambda a,q:cv2.GaussianBlur(a,(0,0),q)
K=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)
dil=lambda m,r:cv2.dilate(m.astype('uint8'),K(r))>0
ero=lambda m,r:cv2.erode(m.astype('uint8'),K(r))>0
def comps(m,c=8):return cv2.connectedComponentsWithStats(m.astype('uint8'),connectivity=c)
def touching(m,seed,c=8):
    """the connected pieces of m that meet seed"""
    n,l,_,_=comps(m,c);k=np.zeros(n,bool);k[np.unique(l[seed&m])]=True;k[0]=False;return k[l]

# ---- 1. people (switch H)
def stands(i,on):
    """True when a removal must be cancelled: a false vehicle on a building. With the switch on, only a thing recorded as a vehicle can be one"""
    return i['decision']=='remove' and i['ground']=='building' and (not on or i.get('kind')=='vehicle')

def reach(area,box,others,YB):
    """all of the removed area that hangs together with this item, without the boxes of the other removals"""
    a=area.copy();x0,y0,x1,y1=box
    for u0,v0,u1,v1 in others:a[max(0,v0-YB-2):max(0,v1-YB+3),max(0,u0-2):u1+3]=False
    s=np.zeros_like(a);s[max(0,y0-YB):max(0,y1-YB+1),max(0,x0):x1+1]=True;a|=area&s;return touching(a,s)

# ---- 2. what the ground behind a removed thing is (switch B)
REACH=8;NEAR=12;PAD=160;GAMMA=.03
def feats(C):
    """colour, brightness and grain of every pixel of the cleared picture"""
    L=cv2.cvtColor(C,cv2.COLOR_BGR2LAB).astype('float32');s=G(L,1.2);hp=L[...,0]-G(L[...,0],3.);t=np.sqrt(G(hp*hp,4.));return np.dstack([s,2.*np.log1p(t)])
FLOOR=np.float32((3.,1.2,1.2,.25))
def model(X,k):
    """a few plain groups that describe one class of ground"""
    X=X[::max(1,len(X)//6000)];k=min(k,max(1,len(X)//40));cv2.setRNGSeed(7);_,l,_=cv2.kmeans((X/FLOOR).astype('float32'),k,None,(3,30,.05),3,cv2.KMEANS_PP_CENTERS);l=l.ravel();o=[]
    for i in range(k):
        q=X[l==i]
        if len(q)>=20:o.append((np.log(len(q)/len(X)),q.mean(0),np.maximum(q.std(0),FLOOR)))
    return o
def loglik(F,m):return np.max([w-.5*(((F-u)/s)**2).sum(-1)-np.log(s).sum() for w,u,s in m],0)
def walk_out(p,fixed,val,F,it=900):
    """soft labels that follow p where the ground is telling, run along even ground and stop at edges"""
    f=F[...,:3]/np.float32((5.,3.,3.));wx=np.exp(-((f[:,1:]-f[:,:-1])**2).sum(-1)*2)+.002;wy=np.exp(-((f[1:]-f[:-1])**2).sum(-1)*2)+.002
    l,r,u,d=[np.zeros(p.shape,'float32') for _ in range(4)];r[:,:-1]=wx;l[:,1:]=wx;d[:-1]=wy;u[1:]=wy;den=l+r+u+d+GAMMA;x=np.where(fixed,val,p).astype('float32')
    for _ in range(it):
        P=np.pad(x,1,mode='edge');y=(l*P[1:-1,:-2]+r*P[1:-1,2:]+u*P[:-2,1:-1]+d*P[2:,1:-1]+GAMMA*p)/den;x=np.where(fixed,val,y)
    return x
def behind(C,lot,off,body,paint,log=None):
    """The lot outline runs round parked cars, so behind a removed thing it is only a guess. There the cleared picture decides: ground that looks like the
    walk, curb or wall beside it, and hangs together with it, is not lot. off = ground that the maps call something else"""
    H,W=lot.shape;non=(~lot|off)&~dil(body,2);unk=lot&dil(body,REACH);near=dil(~lot|(off&~dil(body,2)),NEAR);out=np.zeros((H,W),bool);n,l,st,_=comps(unk)
    for i in range(1,n):
        x,y,w,h,a=st[i];q=np.s_[max(0,y-PAD):y+h+PAD,max(0,x-PAD):x+w+PAD];z=l[q]==i
        if a<60 or not (z&near[q]).any():continue
        F=feats(C[q]);no=non[q]|(~lot[q]);u=unk[q];ring=dil(z,PAD*3//4);yes=lot[q]&~dil(body[q],REACH+2)&~off[q]&~dil(paint[q],3)
        A,B=F[yes&ring],F[non[q]&ring]
        if len(B)<200:continue
        if len(A)<200:out[q]|=z;log is not None and log.append(dict(box=[int(v) for v in(x,y,w,h)],px=int(a),not_lot_px=int(a),why='no open lot beside it: today\'s cleared picture'));continue
        ma=model(A,4);la=loglik(F,ma);d=loglik(F,model(B,8))-la;odd=la<np.percentile(loglik(A[::max(1,len(A)//6000)],ma),.5)-4;d=np.where(odd,np.maximum(d,4),d);p=1/(1+np.exp(-.5*d.clip(-12,12)))
        # odd = like neither (a door seen only behind the car): never lot, the cleared picture stays
        e=.5;f2=lambda m,t=cv2.INTER_AREA:cv2.resize(m.astype('float32'),None,fx=e,fy=e,interpolation=t);fx=f2(~u)>.5
        s=walk_out(f2(p),fx,(f2(no&~u)>.5).astype('float32'),cv2.resize(F,None,fx=e,fy=e,interpolation=cv2.INTER_AREA));s=cv2.resize(s,(z.shape[1],z.shape[0]),interpolation=cv2.INTER_LINEAR)
        m=(s>.5)&u|(no&~u);m=touching(m,no&~u&dil(u,3),4)               # whole surfaces that hang together with the walk, curb or wall
        g=touching(~m,yes,4)|(~m&~u);m=(G((~g).astype('float32'),2.)>.5)&z;m=touching(m|(no&~u),no&~u,4)&z;out[q]|=m
        if log is not None:log.append(dict(box=[int(v) for v in(x,y,w,h)],px=int(a),not_lot_px=int(m.sum())))
    return out

# ---- 3. paint or fixture (switch S)
def halfwidth(layer,H):
    """half the width of a painted line at every row, read from the line layer itself (lines get thinner with distance)"""
    dt=cv2.distanceTransform(layer.astype('uint8'),cv2.DIST_L2,5);r=(dt>=1)&(dt>=cv2.dilate(dt,np.ones((3,3)))-1e-3);ys,xs=np.nonzero(r)
    if len(ys)<200:return np.full(H,3.5,'float32')
    v=dt[ys,xs];b=[(k*60+30,np.percentile(v[(ys//60)==k],75)) for k in range(H//60+1) if ((ys//60)==k).sum()>=30]
    if not b:return np.full(H,float(np.clip(np.median(v),1.5,7)),'float32')
    y,m=np.float32(b).T
    w=np.ones(len(y));f=np.array([0,np.median(m)])
    for _ in range(8):
        if len(y)>2:f=np.polyfit(y,m,1,w=w);e=np.abs(np.polyval(f,y)-m);w=1/(1+(e/.6)**2)
    return np.clip(np.polyval(f,np.arange(H)),max(1.5,m.min()),m.max()).astype('float32')
SOLID=1.5
def solids(tinted,hw):
    """bodies clearly thicker than a painted line at that distance"""
    R=np.round(SOLID*hw+1).astype(int);o=np.zeros(tinted.shape,bool);m=cv2.morphologyEx(tinted.astype('uint8'),cv2.MORPH_CLOSE,K(1))
    for r in np.unique(R):
        y=np.nonzero(R==r)[0];a,b=max(0,y[0]-4*r),y[-1]+4*r+1;q=cv2.morphologyEx(m[a:b],cv2.MORPH_OPEN,K(int(r)))>0;o[y]|=q[y-a]
    return dil(o,2)&(m>0)
def strokes(gl,gb,sdl,sdb,layer,hw,seed,barred):
    """The painted lines as the photo shows them. The line layer only gives the direction and says where to look; a stroke is a thin light or tinted run
    in that direction, darker ground on both sides, and it is followed as far as the photo shows it, also where the layer lies a little beside it or stops short"""
    H,W=layer.shape;l=G(layer.astype('float32'),1.5);x=cv2.Sobel(l,cv2.CV_32F,1,0);y=cv2.Sobel(l,cv2.CV_32F,0,1);s=22.
    a,b,c=G(x*x,s),G(y*y,s),G(x*y,s);an=.5*np.arctan2(2*c,a-b);coh=np.sqrt((a-b)**2+4*c*c)/np.maximum(a+b,1e-9);nx,ny=np.cos(an),np.sin(an);del x,y,a,b,c
    d=(1.6*hw+3)[:,None].astype('float32');X,Y=np.meshgrid(np.arange(W,dtype='float32'),np.arange(H,dtype='float32'));thin=np.zeros((H,W),bool)
    for ch,sd in((gl,sdl),(gb,sdb),(-gb,sdb)):
        ch=ch.astype('float32');q=[cv2.remap(ch,X+k*d*nx,Y+k*d*ny,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for k in(1,-1)];thin|=(ch>3*sd)&(ch-np.maximum(q[0],q[1])>.5*ch)
    far=int(round(10*float(np.median(hw))));thin&=(coh>.5)&dil(layer,min(far,45))&~barred;thin=cv2.morphologyEx(thin.astype('uint8'),cv2.MORPH_CLOSE,K(1))>0
    t_=thin.astype('float32');L=(hw/hw.max())[:,None].astype('float32')*8*float(hw.max())/9;run=[cv2.remap(t_,X-k*L*ny,Y+k*L*nx,cv2.INTER_LINEAR) for k in range(-9,10)];cs=np.cumsum([np.zeros_like(t_)]+run,0);thin&=np.max([cs[i+10]-cs[i] for i in(0,3,5,6,9)],0)>=8          # it must run on for eight half-widths in the direction of the line; the light top of a wheel stop runs another way
    del cs,run
    n,l,st,_=comps(thin);on=np.bincount(l[seed],minlength=n);ln=np.hypot(st[:,2],st[:,3]);w=hw[np.clip(st[:,1]+st[:,3]//2,0,H-1)];ok=(ln>=8*w)&(on>=.25*st[:,4])&(st[:,4]<=2.6*(w+1)*ln);ok[0]=False;return ok[l]
def fixture_or_paint(tinted,line,layer,fix,off,hw,same):
    """solid = bodies of fixtures: thick, long and straight, inside a named fixture, or outside the lot's edge where the cleared picture shows the same body and no line is traced.
    stroke = painted lines that run into a named fixture's outline and carry on past it"""
    s=solids(tinted&~dil(line,2),hw);n,l,st,_=comps(s);keep=np.zeros(n,bool);inf=np.bincount(l[fix],minlength=n);ed=np.bincount(l[off],minlength=n);pl=np.bincount(l[layer],minlength=n);small=np.zeros(n,bool);sm=np.bincount(l[same],minlength=n)
    for i in range(1,n):
        x,y,w,h,a=st[i];h_=float(hw[min(len(hw)-1,y+h//2)]);t=2*h_*SOLID;big=a>=3*t*t and max(w,h)>=12*h_;named=inf[i]>.5*a
        small[i]=inf[i]>.95*a                                    # any thick body that lies inside a named fixture keeps its protection, whatever its shape
        if not big or not (named or (ed[i]>.5*a and sm[i]>.6*a and pl[i]<.3*a)):continue
        if named:
            m=l[y:y+h,x:x+w]==i;ys,xs=np.nonzero(m);_,(rw,rh),g=cv2.minAreaRect(np.stack([xs,ys],1).astype('float32'));keep[i]=max(rw,rh)>=2.5*max(min(rw,rh),1)
            if keep[i]:                                          # the end of a line that meets the body sticks out of its long side only for a short way: not part of it
                g=np.radians(g if rw>=rh else g+90);k=int(min(24*h_,.6*max(rw,rh)))|1;c=(k-1)/2;e=np.zeros((k,k),'uint8');cv2.line(e,(round(c-c*np.cos(g)),round(c-c*np.sin(g))),(round(c+c*np.cos(g)),round(c+c*np.sin(g))),1,1);o=cv2.morphologyEx(np.pad(m.astype('uint8'),k),cv2.MORPH_OPEN,e)[k:-k,k:-k]>0
                if o.sum()>.6*m.sum():l[y:y+h,x:x+w][m&~dil(o,1)]=0
        else:keep[i]=True
    solid=keep[l]&(l>0);small&=~keep;body=solid|small[l];n,l,st,_=comps(line|(layer&~solid&dil(line,10)));l=np.where(line,l,0);past=np.bincount(l[~dil(fix,2)],minlength=n);inside=np.bincount(l[fix],minlength=n);w=hw[np.clip(st[:,1]+st[:,3]//2,0,len(hw)-1)];ok=(inside>0)&(past>=10*w*w)&(np.maximum(st[:,2],st[:,3])>=8*w);ok[0]=False
    lg=[[int(v) for v in st[i]]+[int(inside[i]),int(past[i]),bool(ok[i])] for i in np.nonzero(inside)[0] if i];g=ok[l]&(l>0);return solid,(dil(g,3)|(layer&dil(g,30)&dil(tinted,2)))&dil(fix,2)&~dil(body,1),lg

# ---- 4. the end of a removed thing's shadow (switch T)
def tip(dl,sdl,shadow,body,paint,never,log=None):
    """a car's shadow goes on past its mask as the same dark ground and only gets narrower. Dark ground that widens, runs on, or is larger than half the shadow is something else and stays"""
    H,W=dl.shape;out=np.zeros((H,W),bool);n,l,st,_=comps(shadow&~never);d=G(dl,1.)
    for i in range(1,n):
        x,y,w,h,a=st[i];hb=l[max(0,y-0):y+h,x:x+w]==i
        if a<400:continue
        rb=max(80,int(1.2*min(w,h)));q=np.s_[max(0,y-rb):y+h+rb,max(0,x-rb):x+w+rb];z=l[q]==i;b=body[q];p=paint[q];core=z&~dil(b,2)&~dil(p,1);dk=core&(d[q]<-1.5*sdl)      # its mask also holds a lighter rim round the car: only the dark part tells how dark this shadow is
        if dk.sum()<max(60,.2*core.sum()) or not (dil(b,8)&z).any():continue
        s0=float(np.median(d[q][dk]))
        if s0>-8:continue
        free=~shadow[q]&~dil(b,3)&~never[q];dark=(d[q]<.5*s0)&free;joined=(cv2.morphologyEx((dark|z).astype('uint8'),cv2.MORPH_CLOSE,K(5))>0)&p&free;edge=dil(z,5);m=touching((dark|joined)&~edge,dil(z,8),4)       # the soft rim all along the mask must not tie separate dark pieces together
        k,lm,sm,_=comps(m,4)
        for j in range(1,k):
            c=lm==j;aj=int(sm[j,4])
            if (c&dark).sum()<30:continue
            broad=float(ero(np.pad(c,9),4).any() and (cv2.morphologyEx(np.pad(c,9).astype('uint8'),cv2.MORPH_OPEN,K(4))>0).sum()/aj)       # a wire, crack or rail is thin; the end of a car's shadow is not
            # the mask must have cut through dark ground: just inside it, and in the rim between, the shadow is as dark as elsewhere. A stain beside a car has lighter ground in between
            by=dil(c,9)&edge&~z&~p;ins=dil(c,16)&z&~dil(b,2)&~dil(p,1);cut=[float(np.median(d[q][k_])) if k_.sum()>=8 else 0. for k_ in(by,ins)];joins=max(cut)<=.5*s0
            # width of the dark piece at growing distance from the mask
            dist=np.full(c.shape,-1,int);cur=dil(z,9)&c;seen=cur.copy();wid=[];t=0
            while cur.any() and t<200:
                wid.append(int(cur.sum()));cur=dil(cur,4)&c&~seen;seen|=cur;t+=1
            wd=np.float32(wid or [0])/4;w0=float(np.max(wd[:3])) if len(wd) else 0;wide=float(wd.max()) if len(wd) else 0;reach=4*len(wid)
            lv=float(np.median(d[q][c&dark]));hh,ww=c.shape;runs=(c[:3].any() and q[0].start>0)or(c[-3:].any() and q[0].start+hh<H)or(c[:,:3].any() and q[1].start>0)or(c[:,-3:].any() and q[1].start+ww<W)      # it goes on past the window: a pole's shadow or a dark band
            ok=lv<=.6*s0 and lv>=1.35*min(s0,cut[1]) and not runs and broad>=.6 and joins and len(wd)>0 and wide<=1.3*w0+2 and reach<=rb-4 and aj<=.5*a and reach<=6*w0+8
            if log is not None:log.append(dict(box=[int(x-(x-q[1].start)+sm[j,0]),int(q[0].start+sm[j,1]),int(sm[j,2]),int(sm[j,3])],px=aj,shadow_px=int(a),contact=round(w0,1),widest=round(wide,1),reach=reach,level=round(s0,1),piece=round(lv,1),broad=round(broad,2),rim=round(cut[0],1),inside=round(cut[1],1),ok=bool(ok)))
            if ok:out[q]|=c|(dil(c,8)&edge&(d[q]<.35*s0)&free)
    if not out.any():return out
    m=cv2.morphologyEx(out.astype('uint8'),cv2.MORPH_CLOSE,K(6));cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cv2.drawContours(m,cs,-1,1,-1);return (m>0)&~never
