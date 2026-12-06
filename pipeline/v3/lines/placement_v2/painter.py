"""Render four-inch strokes against the wiped slab's illumination and grain."""
import cv2 as cv
import numpy as np

from .deliver import write
from .connected import segs


def markings(layout):
    for k,r in layout['rows'].items():
        if r['status']!='red': yield k,r['px'],r['ft_per_px'],False
    for k,d in layout['dividers'].items():
        yield k,d['px'],d['ft_per_px'],False
    for k,h in layout['zones'].items():
        if h['status']=='red': continue
        s=[*segs(h['outline_px']),*h['stripes_px']]
        yield k,s,[h['ft_per_px']]*len(s),True


def sample(a,p):
    x,y=np.rint(p).astype(int).T
    return a[np.clip(y,0,a.shape[0]-1),np.clip(x,0,a.shape[1]-1)]


def points(p):
    a,b=np.asarray(p).reshape(2,2); return np.linspace(a,b,max(4,min(500,round(np.linalg.norm(b-a)))))


def wipe(slab,layer,permit):
    if layer is None: return slab.copy(),0
    if layer.shape != (*slab.shape[:2],4): raise ValueError('Wipe must be a registered BGRA layer')
    out=slab.copy(); m=(layer[...,3]>0)&permit; alpha=layer[m,3:4].astype('float32')/255.
    out[m]=np.rint(out[m]*(1-alpha)+layer[m,:3]*alpha).astype('uint8')
    return out,int(np.any(out[m]!=slab[m],axis=1).sum())


class Painter:
    def __init__(self, slab, original, permit, vis):
        self.slab,self.original,self.permit,self.vis=slab,original,permit,vis
        lab=cv.cvtColor(original,cv.COLOR_BGR2LAB); s=slab.shape[1]/5280
        self.bg=cv.medianBlur(lab[...,0],max(3,round(15*s)|1))
        self.ridge=np.maximum(0,lab[...,0].astype('float32')-self.bg)
        self.yellow=lab[...,2].astype('int16')-cv.medianBlur(lab[...,2],max(3,round(41*s)|1))
        L=cv.cvtColor(slab,cv.COLOR_BGR2LAB)[...,0].astype('float32')
        low=cv.GaussianBlur(L,(0,0),max(1,25*s)); self.light=np.clip(low/max(1,np.median(low[permit])),.45,1.25)
        self.soft=cv.GaussianBlur(slab,(0,0),max(.65,2*s))
        self.base=cv.medianBlur(L.astype('uint8'),max(3,round(15*s)|1))

    def contrast(self, img, paths):
        L=cv.cvtColor(img,cv.COLOR_BGR2LAB)[...,0]
        return self._contrast(L,paths)

    def _contrast(self, L, paths):
        r=[]
        for p in paths:
            a,b=np.asarray(p).reshape(2,2); d=b-a; n=np.array([-d[1],d[0]])/max(1,np.linalg.norm(d)); P=points(p)
            m=sample(self.vis,P)>0
            bg=np.median([sample(L,P+i*n) for i in (-5,-3,3,5)],axis=0)
            if m.sum(): r.extend((sample(L,P)[m]-bg[m]).tolist())
        return float(np.percentile(r,75)) if r else None

    def make(self,layout,worn=False,gain=1.):
        out=self.slab.copy(); ink=np.zeros(self.permit.shape,'uint8'); rng=np.random.default_rng(7)
        for name,paths,scales,zone in markings(layout):
            if not len(paths): continue
            rgb=[]; ys=[]; strengths=[]
            for p in paths:
                q=points(p); r=sample(self.ridge,q); m=(sample(self.vis,q)>0)&(r>10)
                if m.any(): rgb.extend(sample(self.original,q[m])); ys.extend(sample(self.yellow,q[m]))
                if (sample(self.vis,q)>0).mean()>.6: strengths.append((r.mean(),r))
            yellow=np.median(ys)>6 if ys else zone
            col=np.array([70,190,228] if yellow else [228,232,236],dtype='float32')
            wear=None
            if worn and strengths:
                v=max(strengths,key=lambda q:q[0])[1]; v=cv.GaussianBlur(v[None,:],(0,0),1.5).ravel()
                wear=np.clip(v/max(np.percentile(v,90),1),.6,1.)
            if worn and rgb:
                col=.68*col+.32*np.median(rgb,axis=0)
            for s,f in zip(paths,scales):
                self.stroke(out,ink,s,f,col,wear,worn,gain,rng)
        return out,ink

    def stroke(self,out,ink,p,f,col,wear,worn,gain,rng):
        a,b=np.asarray(p).reshape(2,2); d=b-a; length=np.linalg.norm(d)
        if length<.2 or not np.isfinite(f) or f<=0: return
        width=np.clip((1/3)/f,.7,60.); u=d/length
        lo=np.maximum(np.floor(np.minimum(a,b)-width-2).astype(int),0)
        hi=np.minimum(np.ceil(np.maximum(a,b)+width+2).astype(int),self.permit.shape[::-1]); x,y=lo; r,q=hi
        if r<=x or q<=y: return
        yy,xx=np.ogrid[y:q,x:r]; t=(xx-a[0])*u[0]+(yy-a[1])*u[1]; side=-(xx-a[0])*u[1]+(yy-a[1])*u[0]
        alpha=np.clip(width/2+.5-abs(side),0,1)*np.clip(np.minimum(t+.5,length-t+.5),0,1)
        if worn:
            if wear is not None: alpha*=np.sqrt(np.interp(np.clip(t/length,0,1),np.linspace(0,1,len(wear)),wear))
            alpha*=np.clip(.94+.10*rng.standard_normal(alpha.shape),.65,1.)
        else: alpha*=.98
        sl=np.s_[y:q,x:r]; alpha*=self.permit[sl]; alpha=np.clip(alpha*(gain if worn else 1),0,1)
        slab=self.slab[sl].astype('float32'); grain=slab-self.soft[sl]; c=col*self.light[sl][...,None]+grain*(.9 if worn else .6)
        if worn: c=slab+(c-slab)*gain
        out[sl]=np.rint(np.clip(out[sl]*(1-alpha[...,None])+c*alpha[...,None],0,255)).astype('uint8')
        ink[sl]=np.maximum(ink[sl],np.rint(alpha*255).astype('uint8'))


def residual_screen(slab,permit,ink,out):
    lab=cv.cvtColor(slab,cv.COLOR_BGR2LAB)
    n=max(5,round(slab.shape[1]*19/5280)|1)
    white=lab[...,0].astype('int16')-cv.medianBlur(lab[...,0],n)
    yellow=lab[...,2].astype('int16')-cv.medianBlur(lab[...,2],n)
    hit=((white>=13)|(yellow>=8))&permit
    near=cv.dilate((ink>45).astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(17,17)))>0
    # Positive contrast rejects dark crack cores. Require a connected bright ribbon,
    # with length/elongation tests to avoid classifying ordinary grain as old paint.
    _,labels,stats,_=cv.connectedComponentsWithStats(hit.astype('uint8'))
    records=[]; tiles=[]
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<18 or max(w,h)<12 or min(w,h)<2 or max(w,h)>500: continue
        local=labels[y:y+h,x:x+w]==i
        yy,xx=np.nonzero(local)
        _,sigma,_=np.linalg.svd(np.c_[xx-xx.mean(),yy-yy.mean()],full_matrices=False)
        if sigma[0]<3*max(sigma[1],1) or np.mean(local)<.09 or not (near[y:y+h,x:x+w]&local).any(): continue
        records.append(dict(box=[int(v) for v in (x,y,x+w,y+h)],pixels=int(area),yellow_pixels=int(((yellow[y:y+h,x:x+w]>=8)&local).sum())))
    records.sort(key=lambda r:-r['pixels'])
    for r in records:
        l,t,x,b=r['box']; l,t=max(0,l-30),max(0,t-30); x,b=min(slab.shape[1],x+30),min(slab.shape[0],b+30)
        im=slab[t:b,l:x].copy(); p=r['box']; cv.rectangle(im,(p[0]-l,p[1]-t),(p[2]-l,p[3]-t),(0,165,255),1)
        tiles.append(im)
    if tiles:
        for i in range(0,len(tiles),24):
            rows=[]
            for j,im in enumerate(tiles[i:i+24],i+1):
                s=min(1,780/im.shape[1],105/im.shape[0]); im=cv.resize(im,None,fx=s,fy=s)
                tile=np.zeros((110,800,3),'uint8'); tile[:im.shape[0],20:20+im.shape[1]]=im
                cv.putText(tile,str(j),(2,18),cv.FONT_HERSHEY_SIMPLEX,.37,(255,255,255),1); rows.append(tile)
            write(out/f'residual-{i//24+1:02d}.jpg',np.vstack(rows))
    return dict(near_new_paint=records,positive_candidates=int(hit.sum()))


def finish(painter,layout,out):
    fresh,ink=painter.make(layout); worn,_=painter.make(layout,True)
    far=sorted([(float(np.mean(np.asarray(r['px']).reshape(-1,2)[:,1])),r) for r in layout['rows'].values()
                if r['status']=='green' and len(r['px'])],key=lambda q:q[0])
    segments=[p for _,r in far[:max(1,len(far)//3)] for s,p in zip(r['src'],r['px']) if s=='paint']
    reference=painter.contrast(painter.original,segments); current=painter.contrast(worn,segments)
    trials=[(1.,current)]
    if reference is not None and current is not None:
        direction = 1 if current < reference else -1
        for gain in ((1.15,1.35,1.6,1.9) if direction==1 else (.9,.8,.7,.6,.5)):
            if abs(current-reference)<=1: break
            trial,_=painter.make(layout,True,gain); v=painter.contrast(trial,segments); trials.append((gain,v))
            if abs(v-reference)<abs(current-reference): worn,current=trial,v
            if (v-reference)*direction>=0: break
    write(out/'fresh.jpg',fresh); write(out/'worn.jpg',worn)
    return dict(native_changed_outside=int(np.any(fresh[~painter.permit]!=painter.slab[~painter.permit],axis=1).sum()),
                far_segments=len(segments),v1_contrast=reference,worn_contrast=current,coverage_trials=trials,
                residual=residual_screen(painter.slab,painter.permit,ink,out))
