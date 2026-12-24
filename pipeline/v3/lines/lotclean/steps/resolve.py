"""RE-114: turns a version's names into the two lists the frozen code votes on, plus the keep-and-flag list. Same rules for B, B-box and C."""
import json,cv2,numpy as np,outline as O
from outline import dil,G
THR=dict(concrete=45,curb=50,grass=50,building=50,cover=50,patch=50,wet=55,fixture=55,pole_base=55,pole=55,shade=70,stain=45,crack=45,wire=0)   # the frozen code's own confidence limits
GRP=dict(cover='c',patch='c',fixture='f',pole_base='f',pole='p',concrete='k',curb='w',grass='w',wet='wet',stain='s',crack='x',shade='sh',wire='wire',building='b')
def iou(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]);h=min(a[3],b[3])-max(a[1],b[1])
    if w<=0 or h<=0:return 0,0
    i=w*h;A=max(1,(a[2]-a[0])*(a[3]-a[1]));B=max(1,(b[2]-b[0])*(b[3]-b[1]));return i/(A+B-i),i/min(A,B)
def bbox(t):
    P=t.get('line') or t.get('polygon') or [p for r in (t.get('rings') or []) for p in r];x=[p[0] for p in P];y=[p[1] for p in P];return [min(x),min(y),max(x),max(y)]
def fill(t,H,W,YB,wd=5):
    """(window, mask) of one thing, only as large as the thing"""
    b=bbox(t);p=12;x0,x1=[int(np.clip(v,0,W)) for v in(b[0]-p,b[2]+p+1)];y0,y1=[int(np.clip(v-YB,0,H)) for v in(b[1]-p,b[3]+p+1)]
    if x1<=x0 or y1<=y0:return np.s_[0:1,0:1],np.zeros((1,1),bool)
    m=np.zeros((y1-y0,x1-x0),'uint8');off=(x0,YB+y0);f=lambda P:np.round((np.float32(P)-off)*8).astype(int)
    if t.get('line'):cv2.polylines(m,[np.round(np.float32(t['line'])-off).astype(int)],False,1,wd)
    elif t.get('rings'):cv2.fillPoly(m,[f(r) for r in t['rings']],1,shift=3)
    elif t.get('polygon') and len(t['polygon'])>2:cv2.fillPoly(m,[f(t['polygon'])],1,shift=3)
    return np.s_[y0:y1,x0:x1],m>0
class Flags(list):
    def put(s,**k):
        for o in s:
            if GRP.get(o['type'])==GRP.get(k['type']) and o['reason']==k['reason'] and max(iou(o['box'],k['box'])[1:])>.6 and iou(o['box'],k['box'])[0]>.25:return
        k['box']=[round(float(v),1) for v in k['box']];s.append(k)
def hidden(F,HB,typ,name,b,why):
    p=10;F.put(type=typ,name=name,box=b,reason=why)
    q=[int(b[0])-p,int(b[1])-p,int(b[2])+p,int(b[3])+p]
    if all(iou(q,o)[0]<.5 for o in HB):HB.append(q)
def foot(F,HB,name,x,y,w,body,YB):
    """a standing thing whose lower end meets a removed vehicle: its foot is hidden. Looked for in the cleared picture within 3 widths either side and 6 below"""
    H,W=body.shape;yy=int(y)-YB;q=body[max(0,yy-4):yy+9,max(0,int(x-w)):int(x+w)+1]
    if q.size and q.mean()>.3:hidden(F,HB,'pole_base','foot of '+name,[x-3*w,y,x+3*w,y+6*w],'hidden by a removed vehicle')
def from_labels(LST,body,veh,YB):
    """B: the labellers' own outlines; only the flag list is added"""
    H,W=veh.shape;F=Flags();HB=[]
    for w,o in('AB','BA'):
        oth={}
        for t in LST[w]:
            g=GRP.get(t['type'])
            if g is None or g=='b' or not (t.get('polygon') or t.get('line')):continue
            b=bbox(t)
            if b[3]<YB:continue
            if g not in oth:
                q=np.zeros((H,W),bool)
                for u in LST[o]:
                    if GRP.get(u['type'])==g and u['confidence']>=THR[u['type']]:s_,k_=fill(u,H,W,YB);q[s_]|=k_
                oth[g]=dil(q,3)
            s_,m=fill(t,H,W,YB,3);n=max(1,m.sum())
            if t['confidence']<THR[t['type']]:F.put(type=t['type'],name=t['name'],box=b,reason='not sure',t=t)
            elif (m&oth[g][s_]).sum()<.4*n:F.put(type=t['type'],name=t['name'],box=b,reason='only one labeller named it',t=t)
            tall=t['type']=='pole' and b[3]-b[1]>=49
            if g in 'cf' or (g=='p' and not tall):
                if (m&veh[s_]).sum()>O.COVERED*n:hidden(F,HB,t['type'],t['name'],b,'hidden by a removed vehicle')
            if tall:
                P=np.float32(t['polygon']);e=P[P[:,1]>b[3]-6];foot(F,HB,t['name'],float(e[:,0].mean()),b[3],float(np.clip(cv2.contourArea(P)/(b[3]-b[1]),3,20)),body,YB)
    return F,HB
def from_rows(rows,c,body):
    """B-box and C: names and boxes only. Rows of one group whose boxes agree are one thing; its outline is found by outline.py"""
    F=Flags();HB=[];LST={'A':[],'B':[]};log=[];src=sorted({r['src'] for r in rows});H,W=c.H,c.W
    P=[r for r in rows if r['type']=='paint'];R=[r for r in rows if r['type'] in GRP and r['box'][3]>=c.YB]
    for r in P:
        if r['conf']<45:continue
        q=O.paintrings(c,r['box']) if not r.get('map') else O.rings(c,r['mask'],0,0)
        if q:LST['A' if r['src']==src[0] or r.get('map') else 'B'].append(dict(type='paint',name=r['name'],confidence=r['conf'],group=bool(r.get('group')),rings=q))
    for q in [q for q in R if q.get('area')]:F.append(dict(type=q['type'],name=q['name'],box=q['box'],reason='named only as a wide area: no place to outline',sources=[q['src']],t=dict(line=[[0,0],[1,0]])))      # repair: these rows were left off the flag list. No effect on pixels
    R=[q for q in R if not q.get('area')]
    par=list(range(len(R)))
    def root(i):
        while par[i]!=i:i=par[i]
        return i
    ok=lambda a,b:not (a.get('ground') or b.get('ground')) and (GRP[a['type']]==GRP[b['type']] or a.get('unknown') or b.get('unknown'))
    pr=[];X=np.float32([r['box'] for r in R])
    for i in range(len(R)):
        near=np.nonzero((X[:i,0]<X[i,2])&(X[:i,2]>X[i,0])&(X[:i,1]<X[i,3])&(X[:i,3]>X[i,1]))[0]
        for j in map(int,near):
            if ok(R[i],R[j]):
                a,k=iou(R[i]['box'],R[j]['box'])
                if a>=.25 or (k>=.5 and R[i]['type']==R[j]['type']=='pole'):pr.append((max(a,.25),i,j))
    has=[{(r['src'],r.get('view',''))} for r in R]            # two rows of one source in one view are two things, so they never merge (parallel wires share most of their box)
    for a,i,j in sorted(pr,key=lambda q:(-q[0],q[1],q[2])):
        x,y=root(i),root(j)
        if x!=y and not has[x]&has[y]:par[x]=y;has[y]|=has[x]
    C={}
    for i,r in enumerate(R):C.setdefault(root(i),[]).append(r)
    for q in C.values():
        if any(r.get('ground') for r in q):sure=set('xy')
        else:sure={r['src'] for r in q if r['conf']>=THR[r['type']] and not r.get('unsure')}
        known=[r for r in q if not r.get('unknown')] or q;t=max(set(r['type'] for r in known),key=[r['type'] for r in known].count);name=max((r['name'] for r in known),key=len)
        cand=sorted(q,key=lambda r:-(r['box'][2]-r['box'][0])*(r['box'][3]-r['box'][1]));got=why=None
        for r in cand:
            got,w=O.outline(c,t,r['box']);why=why or w
            if got:used=r;break
        B=cand[0]['box'];e=dict(type=t,name=name,sources=sorted({r['src'] for r in q}),sure=sorted(sure),boxes=[r['box'] for r in q],shape='found' if got else why);log.append(e)
        maponly={r['src'] for r in q}=={'pipeline maps'}
        two=len(sure)>=2
        if not two:F.put(type=t,name=name,box=B,reason='not sure' if not sure else 'only one source named it',sources=e['sources'],t=dict(got) if got else None)
        if not got:F.put(type=t,name=name,box=B,reason='no clear shape: '+why,sources=e['sources'],t=None)
        s,x0,y0=c.cut(B) or (None,0,0)
        if t in('cover','patch','fixture','pole_base') or (t=='pole' and B[3]-B[1]<49):
            if s and not maponly and c.veh[s].mean()>O.COVERED:hidden(F,HB,t,name,B,'hidden by a removed vehicle')
        if got:
            if t=='pole' and got.get('axis'):
                (ax,ay),(bx,by)=got['axis'];wd=got['width'];foot(F,HB,name,bx,by,max(wd,3),body,c.YB)
                bw=B[2]-B[0]
                if bw>3*wd and not maponly:
                    hb=[B[0],B[1],B[2],B[1]+.5*bw];z=c.cut(hb)
                    if z and c.veh[z[0]].mean()>O.COVERED:hidden(F,HB,'pole','head of '+name,hb,'hidden by a removed vehicle')
            for w in ('AB' if two else 'A'):LST[w].append(dict(type=t,name=name,confidence=100,group=False,**{k:v for k,v in got.items() if k in('rings','line')}))
    return LST,F,HB,log
def umask(F,H,W,YB):
    """pixels of flagged things: the photo stays there unless old paint is confirmed"""
    U=np.zeros((H,W),bool)
    for f in F:
        t=f.get('t')
        if t and (t.get('line') or t.get('rings') or t.get('polygon')):s_,k_=fill(t,H,W,YB);U[s_]|=dil(k_,2)
        elif f['type'] not in('wire','crack'):
            x0,y0,x1,y1=[int(v) for v in f['box']];U[max(0,y0-YB):max(0,y1-YB),max(0,x0):x1]=True
    return U
