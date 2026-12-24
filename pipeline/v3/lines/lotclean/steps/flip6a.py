"""Real photo everywhere except: vehicles, their shadows, and marks shaped like paint."""
import cv2,numpy as np
from net import dil,k
import os;I=os.environ['RE_IN']+'/';YL=int(np.nonzero((cv2.imread(I+'03-masks_lot.png',0)>0).any(1))[0][0])//10*10;YB=YL-70
z_=np.load('band.npz');body,DL,shadow2,S1,B1,lot=[z_[n] for n in('body','DL','shadow2','S1','B1','lot')];s=float(z_['s']);P=lambda v:max(1,round(v*s))
D_=cv2.imread(I+'01-daylight_daylight.png');d=D_[YB:].copy();c=cv2.imread(I+'04-clear_cleared.png')[YB:].copy()
f32=lambda a:a.astype('float32');gl=lambda m,q:cv2.GaussianBlur(m,(0,0),q*s)
lab_=lambda im:f32(cv2.cvtColor(im,cv2.COLOR_BGR2LAB))
dif=lab_(cv2.GaussianBlur(d,(0,0),.8*s))-lab_(cv2.GaussianBlur(c,(0,0),1.5*s))
def undrift(x):
    q=np.clip(x*4+128,0,255).astype('uint8');q[body]=128
    z=cv2.resize(q,None,fx=.125/s,fy=.125/s,interpolation=cv2.INTER_AREA);return x-(f32(cv2.resize(cv2.medianBlur(z,31),(x.shape[1],x.shape[0])))-128)/4
y0_,y1_=np.nonzero(lot.any(1))[0][[0,-1]]
def ridge(x,length=17):
    """Mean strength along the best short straight run: paint is straight, asphalt grain is not."""
    x=np.clip(x,0,60);x=cv2.subtract(x,cv2.morphologyEx(x,cv2.MORPH_OPEN,k(P(6))));x=np.minimum(x,25)
    out=np.zeros_like(x);n=P(length)
    for a in range(0,180,12):
        q=np.zeros((2*n+1,2*n+1),'uint8');dx,dy=np.cos(np.radians(a))*n/2,np.sin(np.radians(a))*n/2
        cv2.line(q,(int(round(n-dx)),int(round(n-dy))),(int(round(n+dx)),int(round(n+dy))),1,1);out=np.maximum(out,cv2.filter2D(x,-1,f32(q)/q.sum()))
    return out,x
line=np.zeros(lot.shape,bool);T=np.s_[max(0,y0_-20):y1_+20]
def hyst(r,x,lo,hi,area,length):
    m=(r>lo)&(x>lo*.6);n,l,st,_=cv2.connectedComponentsWithStats(m.astype('uint8'),connectivity=8)
    pk=np.zeros(n);np.maximum.at(pk,l.ravel(),r.ravel());ok=(pk>=hi)&(st[:,4]>=area*s*s)&(np.maximum(st[:,2],st[:,3])>=length*s);ok[0]=False;return ok[l]
Lx,ax,bx=[undrift(dif[...,i]) for i in range(3)]
for x,lo,hi in((Lx,5.5,10),(bx,3.2,6),(-bx,3.2,6)):
    r_,x_=ridge(x[T]);line[T]|=hyst(r_,x_,lo,hi,25,14)
line&=lot&~dil(body,P(1))
# small coloured marks (far arrows): compact, clearly yellow or blue
bs=gl(bx,1.2);n,l,st,_=cv2.connectedComponentsWithStats(((np.abs(bs)>5)&lot&~dil(body,P(3))).astype('uint8'));ok=(st[:,4]>=10*s*s)&(st[:,4]<=900*s*s);ok[0]=False;line|=ok[l]
# concrete: clearly lighter than what clear left there, solid and wide. Paint is narrow, so it can't pass
sm=cv2.GaussianBlur(Lx,(0,0),1.6*s);R_=cv2.imread(I+'00-photo_original.jpg')[YB:].copy();rl=f32(cv2.cvtColor(cv2.GaussianBlur(R_,(0,0),2*s),cv2.COLOR_BGR2LAB)[...,0]);z8=cv2.resize(rl.astype('uint8'),None,fx=.125,fy=.125,interpolation=cv2.INTER_AREA);RDL=rl-f32(cv2.resize(cv2.medianBlur(z8,41),(rl.shape[1],rl.shape[0])));n,l,st,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(((sm>6)&lot&~dil(body,P(1))).astype('uint8'),cv2.MORPH_OPEN,k(P(7))))
pad=np.zeros(lot.shape,bool);gd=gl(f32(cv2.cvtColor(d,cv2.COLOR_BGR2LAB)[...,0]),.8);gt=gd-cv2.morphologyEx(gd,cv2.MORPH_OPEN,k(P(7)))
for i in range(1,n):
    x,y,w,h,a_=st[i]
    if a_<330*s*s or x+w>=lot.shape[1]-2:continue
    q=np.s_[max(0,y-20):y+h+20,max(0,x-20):x+w+20];z=l[q]==i;med=float(np.median(sm[q][z]));edge=float(np.mean(sm[q][dil(z,P(6))&~dil(z,P(3))]))
    tnt=max(abs(float(np.median(gl(bx[q],1)[z]))),0);ln=float(np.mean(gt[q][z]>12));ok_=(med>=7 and med-edge>=3 and tnt<=(2.2 if a_>=4000*s*s else 1.8) and ln<=(.2 if a_>=4000*s*s else .08)) or (ln>=.7 and tnt<=2.2 and med>=15 and med-edge>=15);print('pad' if ok_ else '  -',(int(x),int(y+YB),int(w),int(h)),int(a_),round(med,1),round(med-edge,1),'tint %.1f line %.2f'%(tnt,ln)) if ok_ else None
    if ok_:
        m=cv2.morphologyEx(np.pad(z.astype('uint8'),40),cv2.MORPH_CLOSE,k(P(6)))[40:-40,40:-40];cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cv2.drawContours(m,cs,-1,1,-1);pad[q]|=m>0
line&=~dil(pad,P(3))
# dark ground that is not a car's shadow: wet patches (grey) and tree shade (bluish)
dk=((DL[...,0]<-11)&~dil(body,P(2))&lot).astype('uint8');dk=cv2.morphologyEx(cv2.morphologyEx(dk,cv2.MORPH_OPEN,k(P(2))),cv2.MORPH_CLOSE,k(P(4)))
n,l,st,_=cv2.connectedComponentsWithStats(dk);far=cv2.distanceTransform((~body).astype('uint8'),cv2.DIST_L2,5)>45*s
af=np.bincount(l[far],minlength=n);s1=np.bincount(l[S1],minlength=n);big=st[:,4]>=1500*s*s;big[0]=False
dd_=cv2.distanceTransform(dk,cv2.DIST_L2,5);rad=np.zeros(n);np.maximum.at(rad,l.ravel(),dd_.ravel());solid=(st[:,4]>=.22*st[:,2]*st[:,3])&(rad>=14*s)&(st[:,2]>st[:,3])   # ground patches lie flat; poles stand up
wet=big&solid&(af>=.4*st[:,4]);rd=np.bincount(l.ravel(),weights=RDL.ravel(),minlength=n)/np.maximum(np.bincount(l.ravel(),minlength=n),1);print('shade dark in original',[(tuple(map(int,st[i][:2])),round(float(rd[i]),1)) for i in np.nonzero(big&~wet&(s1<.1*st[:,4]))[0]]);shade=big&~wet&(s1<.1*st[:,4])&(rd<-7);fake=big&~wet&(s1<.1*st[:,4])&(rd>=-7);fakem=dil(fake[l],P(6));wetm=dil(wet[l],P(4));shm=dil(shade[l],P(4))&~dil(body,P(10))
line=dil(line&~wetm,P(2.5))&~pad
print('wet',[tuple(map(int,st[i])) for i in np.nonzero(wet)[0]],'shade',[tuple(map(int,st[i])) for i in np.nonzero(shade)[0]])
car=dil(body|B1,P(6));sh=dil(S1|shadow2,P(5))&~wetm&~shm
cor3=c;cr=cv2.morphologyEx((cv2.absdiff(cor3,c).max(2)>0).astype('uint8'),cv2.MORPH_CLOSE,k(P(6)))>0
czone=dil(cr,P(10));cbox=dil(cr,P(14))
corral_photo=dil(cr,P(40))&(cv2.absdiff(d,c).max(2)>25)      # the photo's own (see-through) corral parts must not show beside the rebuilt one
take=((car|sh|line|(fakem&lot))&(cv2.absdiff(d,c).max(2)>0))|czone|cbox
src=np.where(czone[...,None],cor3,c)
def compose():
    ground=~dil(take,P(4))&~dil(car|sh,P(13))&lot&(DL[...,0]>-9)&~dil(pad,P(5));w=f32(ground);df=f32(d)-f32(c)
    num=gl(df*w[...,None],18);den=gl(w,18);off=np.clip(np.where(den[...,None]>.02,num/np.maximum(den,.02)[...,None],0),-14,14)*np.minimum(1,den/.12)[...,None]
    fill=np.clip(f32(src)+off,0,255)
    # where a car stood on the edge of a wet patch, carry the patch's own texture a little way in, ending raggedly
    bad=dil(car|sh,P(3));dist,lb=cv2.distanceTransformWithLabels(bad.astype('uint8'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    ys,xs=np.nonzero(~bad);mp=np.zeros(lb.max()+1,int);mp[lb[ys,xs]]=np.arange(len(ys));Y_,X_=np.nonzero(bad&(dist<90*s));ii=mp[lb[Y_,X_]];ny,nx=ys[ii],xs[ii]
    sel=dil(wetm,P(2))[ny,nx];Y_,X_,ny,nx=Y_[sel],X_[sel],ny[sel],nx[sel]
    if len(Y_):
        my,mx=np.clip(2*ny-Y_,0,d.shape[0]-1),np.clip(2*nx-X_,0,d.shape[1]-1)
        rng=np.random.default_rng(5);h,wd=bad.shape
        noise=sum(cv2.resize(f32(rng.normal(size=(h//q+2,wd//q+2))),(wd,h),interpolation=cv2.INTER_CUBIC)*z for q,z in((34,10),(12,5),(4,2)))
        a=np.zeros(bad.shape,'float32');a[Y_,X_]=1/(1+np.exp(np.clip((dist[Y_,X_]-(40+noise[Y_,X_])*s)/(2.5*s),-30,30)))
        mir=fill.copy();mir[Y_,X_]=f32(d)[my,mx]
        okm=np.zeros(bad.shape,bool);okm[Y_,X_]=wetm[my,mx]&~bad[my,mx];a*=okm;a=gl(a,1)[...,None]*(bad&lot)[...,None];fill=fill*(1-a)+mir*a
    a=gl(f32(take),1.2);a=np.clip(a*2,0,1);a[take]=1;a*=(lot|car|czone)|take
    return (f32(d)*(1-a[...,None])+fill*a[...,None]).round().clip(0,255).astype('uint8')
if __name__=='__main__':
    o_=compose();full=D_.copy();full[YB:]=o_;out=full;cv2.imwrite('f6a.png',out);np.savez('m6.npz',car=car,sh=sh,wetm=wetm,shm=shm,pad=pad,czone=cbox,line=line);print('lot from clear: %.1f%%'%(100*(take&lot).sum()/lot.sum()),'as paint %.1f%%'%(100*(line&lot).sum()/lot.sum()))
