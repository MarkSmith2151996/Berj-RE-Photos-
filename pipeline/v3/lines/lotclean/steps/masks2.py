"""Better 'allowed to disappear' masks. General rules, sizes scale with photo width; no coordinates."""
from fix2 import *
def background(im):
    sm=cv2.resize(im,None,fx=.25/s,fy=.25/s,interpolation=cv2.INTER_AREA);l=cv2.cvtColor(sm,cv2.COLOR_BGR2LAB)
    return cv2.resize(np.dstack([cv2.medianBlur(q,41) for q in cv2.split(l)]),(im.shape[1],im.shape[0]),interpolation=cv2.INTER_LINEAR).astype('int16')
P=lambda v:max(1,round(v*s))
def paint_mask(before,dl):
    """Flat old paint: tinted yellow or blue, or a bright strip thinner than about a painted line is wide in the foreground."""
    L=cv2.cvtColor(before,cv2.COLOR_BGR2GRAY)
    a,b=[cv2.GaussianBlur(dl[...,i].astype('float32'),(0,0),1.5*s) for i in(1,2)]
    yellow=(b>=5)&(dl[...,0]>4)&(a<9);blue=(b<=-4)&(a<4)&(dl[...,0]>-8)
    thin=cv2.morphologyEx(L,cv2.MORPH_TOPHAT,k(P(7)))>13
    m=(yellow|blue|thin)
    n,l,st,_=cv2.connectedComponentsWithStats(m.astype('uint8'));big=st[:,4]>=round(30*s*s);big[0]=False
    return big[l],yellow|blue
def shadow_mask(dl,items):
    """Dark ground joined to a removed vehicle, no further out than half that vehicle's height."""
    dark=(dl[...,0]<-13);out=np.zeros(dark.shape,bool)
    for i in items:
        x0,y0,x1,y1=i['box'];r=max(P(12),int(.5*(y1-y0)));X0,Y0=max(0,x0-r),max(0,y0-r);q=np.s_[Y0:y1+r,X0:x1+r]
        bo=np.zeros(dark[q].shape,'uint8');bo[y0-Y0:y1-Y0,x0-X0:x1-X0]=body[y0:y1,x0:x1]
        near=cv2.distanceTransform(1-bo,cv2.DIST_L2,5)<=r
        z=((dark[q]&near)|(cv2.dilate(bo,k(P(6)))>0)).astype('uint8');n,l=cv2.connectedComponents(z)
        ids=np.unique(l[bo>0]);out[q]|=np.isin(l,ids[ids>0])&dark[q]
    return out
DL=cv2.cvtColor(d,cv2.COLOR_BGR2LAB).astype('int16')-background(d)
items=[i for i in json.load(open(I+'03-masks_items.json')) if i['decision']=='remove']
paint2,tint=paint_mask(d,DL);shadow2=shadow_mask(DL,items)
RIM=P(16)
al2=al|dil(body,RIM)|dil(paint2,P(2))|dil(shadow2,P(4))
sp2,lab2,hot2,t2,lost2=flag(d,c,al2,s)
if __name__=='__main__':
    res=json.load(open(O+'res.json'))['res'];old={o['id']:o for o in spots}
    hit={}
    for o in sp2:
        m=(lab2==o['label'])&hot2;ids=np.unique(lab[m]);nm=[q['id'] for q in spots if q['label'] in ids and ((lab==q['label'])&m).sum()>60]
        o['old']=nm;[hit.setdefault(n,[]).append(o['id']) for n in nm]
        print(o['id'],o['box'],o['hot_px'],nm,[res[n][:5] for n in nm])
    for z in('KEPT','UNRESOLVED','UNDONE'):
        a=[n for n in old if res[n]==z];print(z,'still flagged',sum(n in hit for n in a),'of',len(a),'lost:',[n for n in a if n not in hit])
    print('flags',len(spots),'->',len(sp2),'thr',t2)
