"""RE-117: the pipeline's wire mask -> wire paths. One general rule, no photo names or places. Sizes are for a 5280 px wide photo.
1. Follow the mask column by column into thin pieces (two wires that touch stay two pieces).
2. Join a piece's right end to another's left end when ONE smooth hanging curve runs through both: it fits both within 1.5 px, leaves
   each at its own slope, hangs down (never up), and where the ground between them is in the open the photo shows a thin dark line there.
3. The joined path keeps each piece's own measured line; only the gap takes the curve."""
import numpy as np,cv2
MINPIECE=40;GAP=600;END=300;FIT=1.5;SLOPE=.03;UP=2e-5;SAG=.03;OPEN=.4;MINPATH=96
def pieces(m):
    H,W=m.shape;m=m.astype('float32');live=[];done=[]
    cols=np.nonzero((m>0).any(0))[0]
    for x in cols:
        c=m[:,x];on=np.nonzero(c>0)[0];sp=np.split(on,np.nonzero(np.diff(on)>1)[0]+1);runs=[(float((r*c[r]).sum()/c[r].sum()),r[0],r[-1]) for r in sp]
        keep=[]
        for t in live:
            if x-t['x'][-1]>8:done.append(t)
            else:keep.append(t)
        live=keep;pair=[]
        for i,t in enumerate(live):
            n=min(len(t['x']),40);sl=(t['y'][-1]-t['y'][-n])/max(t['x'][-1]-t['x'][-n],1) if n>8 else None;px=x-t['x'][-1]
            for j,(y,a,b) in enumerate(runs):
                e=abs(y-t['y'][-1]-sl*px) if sl is not None else max(0,abs(y-t['y'][-1])-1.8*px)
                if e<=2.5:pair.append((e,i,j))
        ut,ur=set(),set()
        for e,i,j in sorted(pair):
            if i in ut or j in ur:continue
            ut.add(i);ur.add(j);live[i]['x'].append(int(x));live[i]['y'].append(runs[j][0])
        for j,r in enumerate(runs):
            if j not in ur:live.append(dict(x=[int(x)],y=[r[0]]))
    out=[]
    for t in done+live:
        x,y=np.array(t['x']),np.array(t['y'])
        if x[-1]-x[0]<MINPIECE:continue
        X=np.arange(x[0],x[-1]+1);Y=np.interp(X,x,y).astype('float32');k=min(41,(len(X)//2)*2-1);p=np.polyfit(X-X[0],Y,1);r=Y-np.polyval(p,X-X[0]);r=cv2.GaussianBlur(np.pad(r,k,mode='reflect',reflect_type='odd')[:,None],(1,k),6)[k:-k,0];out.append((X,r+np.polyval(p,X-X[0])))
    return out
def slope(X,Y,at,n=120):
    q=(X<=X[0]+n) if at=='l' else (X>=X[-1]-n);return float(np.polyfit(X[q]-X[q][0],Y[q],1)[0])
def joint(a,b,bh,veh):
    (xa,ya),(xb,yb)=a,b;g=xb[0]-xa[-1]
    if not 0<g<=GAP:return None
    qa=xa>=xa[-1]-END;qb=xb<=xb[0]+END;x=np.r_[xa[qa],xb[qb]].astype(float);y=np.r_[ya[qa],yb[qb]];w=np.r_[np.full(qa.sum(),1/np.sqrt(qa.sum())),np.full(qb.sum(),1/np.sqrt(qb.sum()))];x0=(xa[-1]+xb[0])/2
    p=np.polyfit(x-x0,y,2,w=w);er=np.abs(np.polyval(p,x-x0)-y);fit=max(np.percentile(er[:qa.sum()],85),np.percentile(er[qa.sum():],85))
    if fit>FIT or p[0]>UP or abs(p[0])*g/4>SAG:return None
    d=lambda v:2*p[0]*(v-x0)+p[1];na,nb=min(120,xa[-1]-xa[0]),min(120,xb[-1]-xb[0]);sm=max(abs(d(xa[-1]-na/2)-slope(xa,ya,'r')),abs(d(xb[0]+nb/2)-slope(xb,yb,'l')))
    if sm>SLOPE:return None
    G=np.arange(xa[-1]+1,xb[0]);P=np.polyval(p,G-x0);seen=1.
    if len(G):
        iy=np.round(P).astype(int);ok=(iy>=1)&(iy<bh.shape[0]-1);iy=iy.clip(1,bh.shape[0]-2);op=ok&~veh[iy,G]
        if op.sum()>=24:
            v=np.maximum(np.maximum(bh[iy-1,G],bh[iy,G]),bh[iy+1,G]);seen=float((v[op]>4).mean())
            if seen<OPEN:return None
    return fit+sm*40+g/400+(1-seen),(G,P)
def paths(mask,bh,veh):
    P=pieces(mask);C=[]
    for i,a in enumerate(P):
        for j,b in enumerate(P):
            if i!=j and 0<b[0][0]-a[0][-1]<=GAP and abs(b[1][0]-a[1][-1])<2.*(b[0][0]-a[0][-1])+4:
                r=joint(a,b,bh,veh)
                if r:C.append((r[0],i,j,r[1]))
    nx={};pv={}
    for c,i,j,g in sorted(C,key=lambda q:q[0]):
        if i in nx or j in pv:continue
        nx[i]=(j,g);pv[j]=i
    out=[]
    for i in range(len(P)):
        if i in pv:continue
        X,Y=[P[i][0]],[P[i][1]];parts=[i];k=i
        while k in nx:
            k,(G,V)=nx[k];X+=[G,P[k][0]];Y+=[V,P[k][1]];parts.append(k)
        X,Y=np.concatenate(X),np.concatenate(Y).astype('float32')
        if X[-1]-X[0]<MINPATH:continue
        out.append(dict(x=X,y=Y,pieces=[(int(P[k][0][0]),int(P[k][0][-1])) for k in parts]))
    return out,P
def rows(mask,bh,veh,YB):
    """things for the two name lists: the pixels were measured on the photo, so one source is enough"""
    out,P=paths(mask,bh,veh);L=[]
    for n,t in enumerate(out,1):
        k=np.unique(np.r_[np.arange(0,len(t['x']),6),len(t['x'])-1]);L.append(dict(type='wire',name=f'pipeline wire {n}',confidence=100,group=False,line=[[float(t['x'][i]),float(t['y'][i])+YB] for i in k],pieces=t['pieces']))
    return L,len(P)
