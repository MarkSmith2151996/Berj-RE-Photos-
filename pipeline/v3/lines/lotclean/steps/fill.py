from full import *
rng=np.random.default_rng(5);yy,xx=np.mgrid[0:H,0:W]
def membrane(v,w):
    """smooth surface that meets the known pixels exactly at every hole edge (Laplace, coarse to fine)"""
    b=(w>.5).astype('float32');v=v.astype('float32')
    if b.sum()<1:return np.zeros_like(v)
    gw=G(b,2.);vb=G(v*b[...,None],2.)/np.maximum(gw,1e-4)[...,None];lv=[(vb*b[...,None],b)]
    while min(lv[-1][1].shape)>6:
        v_,b_=lv[-1];sz=(max(1,b_.shape[1]//2),max(1,b_.shape[0]//2));w2=cv2.resize(b_,sz,interpolation=cv2.INTER_AREA);v2=cv2.resize(v_,sz,interpolation=cv2.INTER_AREA);k=(w2>0.01).astype('float32');lv.append((v2/np.maximum(w2,1e-4)[...,None]*k[...,None],k))
    v_,b_=lv[-1];e=np.where(b_[...,None]>0,v_,v_.sum((0,1))/max(b_.sum(),1))
    for i,(v_,b_) in enumerate(reversed(lv)):
        if i:e=cv2.resize(e,(b_.shape[1],b_.shape[0]),interpolation=cv2.INTER_LINEAR)
        k=b_[...,None]>0
        for _ in range(24 if i>=len(lv)-2 else 60):e=np.where(k,v_,cv2.blur(e,(3,3))).astype('float32')
    return e
def wide(v,w):
    """smooth surface through the known values, carried across every hole"""
    lv=[];v=v*w[...,None]
    while min(v.shape[:2])>4:lv.append((v,w));v=cv2.pyrDown(v);w=cv2.pyrDown(w)
    mean_=v.sum((0,1))/max(w.sum(),1e-9);e=np.where(w[...,None]>1e-5,v/np.maximum(w,1e-9)[...,None],mean_)
    for v_,w_ in reversed(lv):
        e=cv2.pyrUp(e,dstsize=(v_.shape[1],v_.shape[0]));a=np.clip(w_*1.6,0,1)[...,None];e=e*(1-a)+(v_/np.maximum(w_,1e-9)[...,None])*a
    return e
# ---- wires: one smooth line through what both people saw, moved onto the real dark or light ridge, then carried across holes only
def wires():
    A=[t for t in LST['A'] if t['type']=='wire' and t.get('line')];B=[t for t in LST['B'] if t['type']=='wire' and t.get('line')]
    XT=[];TW=[]
    tw=np.zeros((H,W),'uint8')
    for l,_,_ in TW:cv2.polylines(tw,[np.round(np.float32(l)-(0,YB)).astype(int)],False,1,25)
    A=A+XT;near=np.zeros((H,W),'uint8')
    for t in B:cv2.polylines(near,[np.round(np.float32(t['line'])-(0,YB)).astype(int)],False,1,11)
    al=np.zeros((H,W),'float32');col=np.zeros((H,W,3),'float32');g=f32(cv2.cvtColor(D,cv2.COLOR_BGR2GRAY));bad=dil(holes,3)|dil(pole,3)|dil(wall,2)|dil(fix,2);out=[]
    lo=G(g,6)
    nearA=np.zeros((H,W),'uint8')
    for t in A:cv2.polylines(nearA,[np.round(np.float32(t['line'])-(0,YB)).astype(int)],False,1,11)
    for t in A+B:
        one=t not in A
        P=np.float32(t['line'])-(0,YB);seg=np.hypot(*np.diff(P,axis=0).T);L=np.r_[0,np.cumsum(seg)]
        if L[-1]<60:continue
        s_=np.arange(0,L[-1],2.);p=np.stack([np.interp(s_,L,P[:,i]) for i in(0,1)],1);tn=np.gradient(G(p.astype('float32'),6) if len(p)>30 else p,axis=0);tn/=np.maximum(np.hypot(*tn.T),1e-6)[:,None];nm=np.stack([-tn[:,1],tn[:,0]],1)
        ix=np.clip(p[:,0].astype(int),0,W-1);iy=np.clip(p[:,1].astype(int),0,H-1)
        if one and nearA[iy,ix].mean()>=.45:continue          # already done from the other list
        alone=(one or near[iy,ix].mean()<.55) and t not in XT
        of=np.arange(-7,7.1,.5);q=p[:,None]+nm[:,None]*of[None,:,None];S=cv2.remap(g,q[...,0].astype('float32'),q[...,1].astype('float32'),1)-np.median(cv2.remap(g,q[...,0].astype('float32'),q[...,1].astype('float32'),1),1)[:,None]
        bd=bad[iy,ix];ok=~bd
        if ok.sum()<40:continue
        Sm=cv2.blur(np.where(bd[:,None],0,S).astype('float32'),(1,31));sg=-1 if np.abs(Sm.min(1))[ok].mean()>np.abs(Sm.max(1))[ok].mean() else 1
        off=of[np.argmax(sg*Sm-.25*np.abs(of),1)];val=np.max(sg*Sm,1);gd=ok&(val>5)
        if gd.sum()<30:continue
        dg=min(2,1+gd.sum()//150);c_=np.polyfit(s_[gd],off[gd],dg);r=off-np.polyval(c_,s_);gd&=np.abs(r)<2
        if gd.sum()<30 or(alone and (gd.sum()<.6*ok.sum() or L[-1]<150)):continue      # named by one person: only if the photo itself plainly shows it
        trend=np.polyval(np.polyfit(s_[gd],off[gd],dg),s_);res_=np.interp(s_,s_[gd],cv2.blur((off[gd]-trend[gd]).astype('float32')[:,None],(1,21))[:,0]);loc=trend.clip(-7,7)+res_;loc[s_<s_[gd][0]]=loc[gd][0];loc[s_>s_[gd][-1]]=loc[gd][-1];P2=p+nm*loc[:,None]
        win=np.abs(of[None]-loc[:,None])<2.6;S2=cv2.blur(np.where(bd[:,None],0,S).astype('float32'),(1,9));v2=np.where(win,sg*S2,-99);o2=of[v2.argmax(1)];g2=ok&(v2.max(1)>4)
        g2&=cv2.erode(ok.astype('uint8')[:,None],np.ones((9,1)),borderValue=1)[:,0]>0
        if g2.sum()>20:
            cr=np.interp(s_,s_[g2],cv2.blur((o2-loc)[g2].astype('float32')[:,None],(1,9))[:,0]);loc=loc+cr;P2=p+nm*loc[:,None]
        depth0=float(np.median(val[gd]));gg=g2 if g2.sum()>40 else gd
        def curve(i0,i1,dp=0):
            q=np.nonzero(gg[i0:i1])[0]+i0
            if len(q)<25:return
            u=(s_-s_[i0])/max(s_[i1-1]-s_[i0],1);pts=P2[q]
            for d_ in(2,3,4):
                w_1=np.ones(len(q))
                for _ in range(4):
                    cx_,cy_=[np.polyfit(u[q],pts[:,i],d_,w=w_1) for i in(0,1)];er=np.hypot(np.polyval(cx_,u[q])-pts[:,0],np.polyval(cy_,u[q])-pts[:,1]);w_1=1/(1+(er/.7)**2)
                if np.percentile(er,85)<.75:break
            else:
                if np.percentile(er,85)>.75 and dp<3 and i1-i0>120:
                    m_=int(np.clip(q[cv2.blur(er.astype('float32')[:,None],(1,9)).argmax()],i0+50,i1-50));curve(i0,m_,dp+1);curve(m_,i1,dp+1);return
                if np.percentile(er,85)>1.0:return
            P2[i0:i1]=np.stack([np.polyval(cx_,u[i0:i1]),np.polyval(cy_,u[i0:i1])],1)
        P2=P2.astype('float64').copy();P0=P2.copy();
        pp=dil(pole,1)[np.clip(P2[:,1].astype(int),0,H-1),np.clip(P2[:,0].astype(int),0,W-1)];cut=[0]+[int((a_+b_)//2) for a_,b_ in zip(np.nonzero(np.diff(np.r_[0,pp.astype(int)])==1)[0],np.nonzero(np.diff(np.r_[pp.astype(int),0])==-1)[0])]+[len(P2)]
        for c0,c1 in zip(cut[:-1],cut[1:]):
            if c1-c0>12:
                curve(c0,c1);q=np.hypot(*(P2[c0:c1]-P0[c0:c1]).T);tr=gg[c0:c1]&(v2.max(1)[c0:c1]>.5*depth0)
                if tr.sum()<25:P2[c0:c1]=P0[c0:c1];continue
                rs=((P0[c0:c1]-P2[c0:c1])*nm[c0:c1]).sum(1);u_=np.arange(c1-c0);rs=np.interp(u_,u_[tr],cv2.blur(rs[tr].astype('float32')[:,None],(1,7))[:,0]);P2[c0:c1]+=nm[c0:c1]*rs.clip(-8,8)[:,None]
        loc=((P2-p)*nm).sum(1)
        ic=np.clip(np.round((loc+7)*2).astype(int),0,S.shape[1]-1);win=np.abs(of[None]-loc[:,None])<1.6;Sw=np.where(win,S,0);here=Sw[np.arange(len(s_)),np.abs(Sw).argmax(1)];tone=np.interp(s_,s_[ok],cv2.blur(here[ok].astype('float32')[:,None],(1,41))[:,0])
        depth=float(np.median(val[gd]));w_=float(t.get('width') or 2);prof=sg*np.median(S[gd]-0,0);tone=np.where(sg*tone>.2*depth,sg*np.maximum(sg*tone,.75*depth),tone);wd=float(np.clip(np.clip(prof[np.abs(of)<3.5],0,None).sum()*.5/max(depth,1),1.,3.2))
        x_,y_=P2.T;inh=holes[np.clip(y_.astype(int),0,H-1),np.clip(x_.astype(int),0,W-1)]
        # draw only inside holes, and only between places where the wire is really seen
        lay=np.zeros((H,W),'uint8');bx0,by0=np.maximum(P2.min(0).astype(int)-4,0);bx1,by1=np.minimum(P2.max(0).astype(int)+5,(W,H))
        if bx1-bx0<2 or by1-by0<2:continue
        for cx in range(bx0,bx1,600):
            ce=min(cx+600,bx1);sel=(P2[:,0]>cx-12)&(P2[:,0]<ce+12)
            if sel.sum()<2:continue
            b4=np.zeros(((by1-by0)*4,(ce-cx)*4),'uint8');cv2.polylines(b4,[np.round((P2[sel]-(cx,by0)+.5)*4*16).astype(int)],False,255,int(round(4*np.clip(wd*.85,1.4,2.8))),cv2.LINE_AA,4);lay[by0:by1,cx:ce]=np.maximum(lay[by0:by1,cx:ce],cv2.resize(b4,(ce-cx,by1-by0),interpolation=cv2.INTER_AREA))
        lay[tw>0]=0          # behind the garbage truck each wire is drawn once, on its measured path
        tl_=np.zeros((H,W),'float32')
        for q0 in range(0,len(P2)-1,8):cv2.polylines(tl_,[np.round(P2[q0:q0+10]).astype(int)],False,float(np.clip(tone[q0],-80,60)) or .01,7)
        if t in XT:tl_[tl_!=0]=sg*depth*1.15
        a=f32(lay)/255;k_=a>al;al=np.maximum(al,a);col[k_]=tl_[k_][:,None];out.append(('ONE ' if alone else '',t['name'],round(wd,1),round(sg*depth),int(inh.sum()*2)))
    return al,col,out
# ---- real pavement, copied from the same row, for grain, blotches and small cracks
SG=10
USE=np.zeros((H,W),'float32')
PICKS=[];PLAIN=None;STAT={}
def mincut(e):
    c=e.copy()
    for i in range(1,len(c)):
        p=np.pad(c[i-1],1,constant_values=1e9);c[i]+=np.minimum(np.minimum(p[:-2],p[1:-1]),p[2:])
    j=int(c[-1].argmin());o=[j]
    for i in range(len(c)-2,-1,-1):
        a0=max(0,j-1);j=a0+int(c[i,a0:j+2].argmin());o.append(j)
    return np.array(o[::-1])
def donors(mat,okd,holes_,tag,T=48,SG=SG,lim=.12,ref=None):
    """real pavement laid as whole pieces: each piece is one real spot, joined where the two sides already agree, and a spot already used is avoided"""
    global USE
    ov=T//3;st=T-ov;hp=(f32(D)-G(f32(D),SG)).clip(-22,16);g4=f32(cv2.cvtColor(D,cv2.COLOR_BGR2GRAY));hg=np.abs(hp).max(2);okd=okd&~dil(hg>2.7*np.median(hg[okd])*1.48,3)
    ii=cv2.integral((~okd).astype('uint8'));en=cv2.integral((g4-G(g4,4)).clip(-40,40)**2);need=holes_&mat;hp=hp*np.clip(1-G(f32(~okd),1.2)*2.5,0,1)[...,None]*1.0 if tag!='shade' else hp;cv_=np.where((~holes_)[...,None],hp,0).astype('float32');kn=(~holes_&mat).copy();done=np.zeros((H,W),bool)
    good=None
    if SW.get('plain'):
        good,st_=PLAIN.table(tag,T,ref,okd,lim);STAT[f'{tag} {T}']=st_;tiles=found=0
    yx=[a[::max(1,len(a)//400)] for a in np.nonzero(okd[:H-T,:W-T])];bx=lambda I,x,y:I[y+T,x+T]-I[y,x+T]-I[y+T,x]+I[y,x];eu=float(np.median([bx(en,x,y)/T/T for y,x in zip(*yx)]))
    for y in range(0,H-T,st):
        if not need[y:y+T].any():continue
        for x in range(0,W-T,st):
            nd=need[y:y+T,x:x+T]&~done[y:y+T,x:x+T]
            if not nd.any():continue
            best=[]
            if good is not None:tiles+=1
            for dy in(0,-8,9,-18,20,-32,36,-52,56):
                for dx in range(-900,901,30):
                    X,Y=x+dx+int(rng.integers(-12,13)),y+dy+int(rng.integers(-3,4))
                    if X<0 or Y<0 or X+T>W or Y+T>H:continue
                    b=bx(ii,X,Y)/T/T
                    if b<lim and (good is None or good[Y,X]):
                        e_=bx(en,X,Y)/T/T/eu;best.append((b*3+abs(dx)/1500+abs(dy)/60+1.2*max(0,e_-1.15)+.8*max(0,.6-e_)+8*float(USE[Y:Y+T:6,X:X+T:6].mean()),X,Y))
            if not best:continue
            best.sort();k=kn[y:y+T,x:x+T];C_=cv_[y:y+T,x:x+T];rg=k&dil(nd,ov//2);pick=None
            for c,X,Y in best[:28]:
                P=hp[Y:Y+T,X:X+T];P=P-P.mean((0,1))*.9;e=((P-C_)**2).mean(2);sc=c+(float(e[rg].mean())/60 if rg.sum()>30 else 0)
                if pick is None or sc<pick[0]:pick=(sc,X,Y,P,e)
            _,X,Y,P,e=pick;PICKS.append((tag,T,x,y,X,Y,int(nd.sum())))
            if good is not None:found+=1
            USE[Y:Y+T,X:X+T]+=1;m=np.ones((T,T),bool);dn=done[y:y+T,x:x+T]
            if x and dn[:,:ov].any():
                j=mincut(np.where(dn[:,:ov],e[:,:ov],0.));m&=(np.arange(T)[None]>=j[:,None])|~dn
            if y and dn[:ov].any():
                j=mincut(np.where(dn[:ov],e[:ov],0.).T);m&=(np.arange(T)[:,None]>=j[None])|~dn
            m&=need[y:y+T,x:x+T];a=cv2.GaussianBlur(m.astype('float32'),(0,0),.7);a=np.where(dn,a,1.)*need[y:y+T,x:x+T];cv_[y:y+T,x:x+T]=C_*(1-a[...,None])+P*a[...,None];done[y:y+T,x:x+T]|=need[y:y+T,x:x+T];kn[y:y+T,x:x+T]|=need[y:y+T,x:x+T]
    if good is not None:STAT[f'{tag} {T}'].update(tiles=tiles,tiles_with_plain_donor=found)
    return cv_,done
wirez=np.zeros((H,W),'uint8')
for w in'AB':
    for t in LST[w]:
        if t['type']=='wire' and t.get('line'):cv2.polylines(wirez,[np.round(np.float32(t['line'])-(0,YB)).astype(int)],False,1,7)
wirez=wirez>0
allnamed=dil(p1,2)|pole|fix|cov|walk|wet|stain|dil(cz,4)
# ---- dark smudges the daylight step added: dark in the daylight picture, not dark in the original
okb=(lot|dil(p2,30))&~dil(take,2)&~dil(p1,2)&~dil(pole|fix|cov|walk|wet|stain|wall,2)&~wirez&~flat_con;wB=f32(okb)

def dev(L,q):lo=G(L*wB,q)/np.maximum(G(wB,q),1e-2);return lo
sD=dev(Ld[...,0],5)-dev(Ld[...,0],50);sO=dev(Lo[...,0],5)-dev(Lo[...,0],50);r_=sO[okb].std() and np.polyfit(sO[okb][::50],sD[okb][::50],1)[0]
sm=sD-np.clip(r_,.3,1.2)*sO;smz=(sm<-7)&(sO<6)&(sO>-14)&(dil(lot,2)|dil(p2,30))&~walk&~dil((shade&~walk&~wall),20)&~dil(wet,20);smz=cv2.morphologyEx(smz.astype('uint8'),cv2.MORPH_OPEN,K(6))>0;smz=dil(smz,8)&(sm<-3)&~pole&~fix&~walk&~wall
add=np.clip(-sm,0,45)*G(f32(smz),4)*f32(~(pole|fix|walk|wall|flat_con));D=(f32(D)+add[...,None]).round().clip(0,255).astype('uint8');print('smudge px',int(smz.sum()),'ratio',round(float(r_),2))

_v=~dil(take|pt,3)&~pole&~fix&~cov;_n,_l,_s,_=cv2.connectedComponentsWithStats(flat_con.astype('uint8'));_r=[]
for i in range(1,_n):
    zc=_l==i;a_=ero(zc,2)&_v;b_=dil(zc,16)&~dil(flat_con|walk|wall|shade,3)&_v&lot
    if _s[i,4]<400 or a_.sum()<40 or b_.sum()<40:continue
    q=[float(np.median(L_[...,0][a_])-np.median(L_[...,0][b_])) for L_ in(Lo,Ld)];_r.append((i,q[0],q[1]))
_k=float(np.median([b/a for _,a,b in _r if a>15] or [1.]));SLAB=np.zeros((H,W),bool);print('slab contrast kept by daylight, typical',round(_k,2))
for i,a,b in _r:
    if a>15 and b<.4*_k*a and _s[i,4]>2000:
        zc=_l==i;up_=_k*a-b;print('slab flattened by the daylight step, given back',_s[i][:4]+np.array([0,YB,0,0]),'orig',round(a),'daylight',round(b),'add',round(up_,1))
        q=lab(D);q[...,0]+=up_*np.clip(G(f32(zc&~shade&~wall&~walk),.8),0,1);D=np.where(dil(zc,3)[...,None],cv2.cvtColor(q.round().clip(0,255).astype('uint8'),cv2.COLOR_LAB2BGR),D);SLAB|=zc
LF=lab(D)[...,0];okf=okb&~smz
for x0,y0,x1,y1 in():
    zb=np.zeros((H,W),bool);zb[y0-YB:y1-YB,x0:x1]=True;zf=zb&~dil(pole|fix|walk|flat_con|wall,2)&~dil(p1,1)&~wirez
    wz_=G(f32(zf),5);lo5=G(LF*f32(zf),5)/np.maximum(wz_,1e-3);lo5[wz_<.08]=999;ring=okf&~zb;far=G(LF*f32(ring),60)/np.maximum(G(f32(ring),60),1e-4);a_=G(f32(zb&~(pole|fix|walk|flat_con|wall)),6);a_[~zb]=0;a_[(pole|fix|walk|flat_con|wall)]=0
    up=np.clip(far-4-lo5,0,60)*a_;print('lift',x0,'far',round(float(far[zb].mean()),1),'near',round(float(np.median(lo5[zb&(lo5<900)])),1),'up',round(float(up[zb].max()),1));D=(f32(D)+up[...,None]).round().clip(0,255).astype('uint8');smz|=(up>.5)
al,col,wl=wires();print(*wl,sep='\n')
crk=dil(M('A',['crack'])|M('B',['crack']),3)
sdz=shade&~walk&~wall
con_=flat_con.copy()
# the photo decides the slab's last few pixels where both sides are in the open
Lg=lab(G(D,.7))[...,0];v_=~dil(take|pt,2)&~walk
def side(m):w=f32(m&v_);return G(Lg*w,5)/np.maximum(G(w,5),1e-3),G(w,5)
(li,wi),(lo_,wo)=side(ero(con_,3)),side(~dil(con_,3));ed=dil(con_,4)&~ero(con_,4)&v_&(wi>.04)&(wo>.04)&(li-lo_>10);con_=np.where(ed,cv2.medianBlur(np.clip(Lg,0,255).astype('uint8'),3)>(li+lo_)/2,con_)
con_=cv2.morphologyEx(cv2.morphologyEx(con_.astype('uint8'),cv2.MORPH_CLOSE,K(3)),cv2.MORPH_OPEN,K(2))>0;con_=np.where(dil(holes,2),G(f32(con_),2.2)>.5,con_)
h=holes&~post
LcV=lab(V);gL=np.abs(G(LcV[...,0],1)-med(LcV[...,0],lot&~con&~walk&~pole,20));stc=(gL>17)|~lot
n_,cl,cs_,_=cv2.connectedComponentsWithStats((stc&dil(take,8)).astype('uint8'));tch=np.unique(cl[(~lot)&(cl>0)]);bigs=[i for i in tch if cs_[i,4]>60];edge=np.isin(cl,bigs)&take
near_wall=np.zeros((H,W),bool);edge&=~near_wall&~con&~pt;edge=dil(edge,1)&take&~con&~near_wall;h&=~edge
NL=CLR&take                                         # RE-120: ground that is not lot behind a removed thing; it keeps today's cleared picture
if SW.get('behind'):
    _lg=[];NL|=keep.behind(C,lot,walk,body,p1,_lg)&take;json.dump(_lg,open('behind.json','w'))
h&=~NL;edge|=NL
WALLS=[]
wkeep=np.zeros((H,W),bool);wout=np.zeros((H,W),bool)
for iw,(P_,r_w,(x0,y0,x1,y1)) in enumerate(WALLS):
    k_=pm(P_)>0;wkeep|=k_;b_=np.zeros((H,W),bool);b_[y0-YB:y1-YB,x0:x1]=True;wout|=dil(k_,r_w)&~k_&b_&(holes|((db<-7) if iw==2 else False))

pq=cv2.medianBlur((post*255).astype('uint8'),5)>0;n_,cl,cs9,_=cv2.connectedComponentsWithStats(pq.astype('uint8'));post=np.isin(cl,[i for i in range(1,n_) if cs9[i,4]>90])
pbx=np.zeros((H,W),bool);post&=~pbx

wout|=dil(pole,6)&~(dil(post,1)&~pbx)&~(pbx&post)&(dil(take,4)|(dil(p2,3)&(gl>1.4*sdl)))&lot&~fix&~cov&~walk&~cz          # crumbs of a removed car caught between its outline and a pole
wout&=~walk&~wkeep&~NL;post&=~wout;wkeep&=dil(holes,2);h&=~wkeep;edge&=~wout&~wkeep;h|=wout;holes=holes|wout
WA=np.zeros((H,W),'float32')
for P_,_,(x0,y0,x1,y1) in WALLS:
    q4=np.zeros(((y1-y0+40)*8,(x1-x0+40)*8),'uint8');cv2.fillPoly(q4,[np.round((np.float32(P_)-(x0-20,y0-20)+.5)*8*16).astype(int)],255,cv2.LINE_AA,4);q4=cv2.resize(q4,(x1-x0+40,y1-y0+40),interpolation=cv2.INTER_AREA)
    Y0,X0=y0-20-YB,x0-20;h4=q4[max(0,-Y0):H-Y0,max(0,-X0):W-X0];WA[max(0,Y0):max(0,Y0)+h4.shape[0],max(0,X0):max(0,X0)+h4.shape[1]]=np.maximum(WA[max(0,Y0):max(0,Y0)+h4.shape[0],max(0,X0):max(0,X0)+h4.shape[1]],h4/255.)
base=f32(D);out=base.copy();mats=[('asphalt',(~con_&~walk&~wall&~sdz&lot&~wkeep|(wout&~con_)|(~con_&~walk&~wall&~sdz&pt))&~edge),('shade',sdz&~con_),('concrete',con_)]
sdh=np.zeros((H,W),bool);NODON=np.zeros((H,W),bool)
if SW.get('plain'):import plain;PLAIN=plain.Plain(D,f32,G)
filled=np.zeros((H,W),bool)
for nm,mt in mats:
    if not (mt&h).any():print(nm,'nothing to fill');continue
    clean=mt&~dil(holes,4)&~allnamed&~dil(wirez,6)&~crk&ero(lot,9)&~dil(con_|flat_con,14)&~dil(al>0.05,4)
    if nm=='concrete':clean=mt&~dil(holes,3)&~dil(p2,2)&~cov&~wirez&~walk&~crk
    dclean,ref=clean,None                                   # which ground may be copied: today's rule leaves out named things
    if SW.get('plain'):ref=clean;dclean=mt&~dil(holes,4)&ero(lot,9)&~dil(con_|flat_con,14) if nm!='concrete' else mt&~dil(holes,3)      # RE-117 switch D: names don't matter, each piece must measure as plain pavement of this kind
    if nm=='concrete':
        n_,cl=cv2.connectedComponents(mt.astype('uint8'));low=np.zeros((H,W,3),'float32')
        for i in range(1,n_):
            zc=cl==i;ys,xs=np.nonzero(zc)
            if not (zc&h).any():continue
            sl=np.s_[max(0,ys.min()-8):ys.max()+9,max(0,xs.min()-8):xs.max()+9];cc=clean[sl]&zc[sl]
            if cc.sum()<20:cc=(mt[sl]&zc[sl]&~holes[sl])
            m_=membrane(G(base[sl],.8),f32(cc));m_[~np.isfinite(m_).all(2)|(m_.sum(2)<60)]=np.median(base[sl][cc],0) if cc.any() else np.median(base[mt&~holes],0);low[sl][zc[sl]]=m_[zc[sl]]
        det,okk=donors(mt,dclean,holes,nm,30,6,.06,ref)
        d2,o2=donors(mt,dclean,holes&~okk,nm,18,6,.12,ref);use=~okk&o2;det[use]=d2[use];okk|=o2;bigc=np.isin(cl,[i for i in range(1,n_) if (cl==i).sum()>30000]);nz=f32(rng.normal(size=(H,W)));nz=G(nz,.75)-G(nz,2.2);sd=float((base-G(base,2))[clean].std());det[bigc]=det[bigc]*.45+(nz/nz.std()*sd*.42)[bigc][:,None]
    else:
        low=wide(G(base,1.2),f32(clean));near=mt&~dil(holes,1)&~pole&~fix&~cov&~wirez;lp=wide(G(base,.8),f32(near));tp=pt&~dil(take,2);foot=np.zeros((H,W),bool);pnear=ero(lot,10)&~dil(holes,1)&(db>-4.5)&(foot|((dl>-2.2*sdl)&(dl<2.5*sdl)&~dil(take,7)&~dil(stain,3)))&~pole&~fix&~cov&~wirez&~wkeep&~walk&~con_&~dil(wall,1);lq=membrane(base,f32(pnear));qa=cv2.cvtColor((lq/255).clip(0,1).astype('float32'),cv2.COLOR_BGR2LAB);qb=cv2.cvtColor((lp/255).clip(0,1).astype('float32'),cv2.COLOR_BGR2LAB);qa[...,1:]=np.clip(qa[...,1:],-1.2,3.2)*.5+np.clip(qb[...,1:],-1.2,3.2)*.5;ez=np.clip((cv2.distanceTransform((~take).astype('uint8'),cv2.DIST_L2,5)-3)/40,0,1)[...,None];ez=ez*ez*(3-2*ez);low[tp]=((cv2.cvtColor(qa,cv2.COLOR_LAB2BGR)*255)*ez+low*(1-ez))[tp];fk=foot[tp];low[tp]=np.where(fk[:,None],low[tp],np.clip(low[tp],lp[tp]-6,lp[tp]+7));del ez;del qa,qb;dt=cv2.distanceTransform((holes).astype('uint8'),cv2.DIST_L2,5);w9=np.exp(-dt/15.)[...,None]*(take&mt)[...,None];low=low*(1-w9)+lp*w9
        det,okk=donors(mt,dclean,holes,nm,*((24,6,.2) if nm=='shade' else (48,SG,.05)),ref)
        if (mt&h&~okk).any():
            d2,o2=donors(mt,dclean,(holes&~okk),nm,30,8,.12,ref);use=~okk&o2;det[use]=d2[use];okk|=o2
    if nm=='concrete':small=np.zeros((H,W),bool)
    if nm=='concrete':
        n_,cl,cs3,_=cv2.connectedComponentsWithStats(mt.astype('uint8'));small=np.isin(cl,[i for i in range(1,n_) if cs3[i,4]<5000]);okk&=~small
    miss=mt&h&~okk;NODON|=miss;print(nm,'holes',int((mt&h).sum()),'no donor',int(miss.sum()))
    if miss.any():
        nz=f32(rng.normal(size=(H,W)));sd=(base-G(base,2))[clean].std();nz=G(nz,.7);det[miss]=((nz-G(nz,2.5))/(nz-G(nz,2.5)).std()*sd*.55)[...,None][miss]
    z_=mt&h;out[z_]=(low+det)[z_];filled|=z_
    if nm=='concrete':concz=z_
import gc
for _x in('low','det','okk','lp','near','dt','w9','nz','d2','o2','USE','lq','pnear','LcV','gL','LF','sD','sO','sm','add','lo5','far','a_','up','zf','okf','wz_','ring','_l','cl','gc','dl','da','db','gl','gb','Lc','clean','_v'):globals().pop(_x,None)
import gc;gc.collect()
e_=dil(con_,1)&~ero(con_,1)&h;out[e_]=G(out,.9)[e_]
# holes on walks, curbs, walls (a car stood in front): the cleared picture
edge|=h&~wout&dil(~lot,5)&~con_&~near_wall&~pt;rest=(h&~filled)|edge;out[rest]=f32(V)[rest];B1=band['B1'][z:];own=wkeep|(cv2.morphologyEx((rest&~lot&~dil(body|B1,4)).astype('uint8'),cv2.MORPH_OPEN,K(3))>0);out[own]=base[own]
if NL.any():                                        # as it is, not toned to the lot; a soft join only on the pavement side
    _z=(NL|(rest&~lot&~own if SW.get('behind') else NL))&rest;_a=np.where(_z,1,np.clip(G(f32(_z),1.)*1.2,0,1)*(holes&~pole))[...,None];out=out*(1-_a)+f32(C)*_a
# wet ground whose end was under the car: the frozen version's end
wz=h&take&dil(wet&dil(take,6),75);a=G(f32(wz),2)[...,None]*h[...,None];out=out*(1-a)+f32(V)*a
# corrals: the frozen fixture restore
a=np.clip(G(f32(cz),5.)*2-1,0,1)[...,None]
Vl=f32(V)+(wide(G(out,3),f32(~dil(cz,2)&lot&~dil(p1,2)))-wide(G(f32(V),3),f32(~dil(cz,2)&lot&~dil(p1,2))))
out=out*(1-a)+Vl*a
# hidden lamp bases and the pole parts a truck hid: the frozen version's, thing only, without its made-up long shadow
def thing(box,shadow=None):
    x0,y0,x1,y1=box;s=np.s_[y0-YB:y1-YB,x0:x1];v=f32(V[s]);bg=np.median(v.reshape(-1,3),0);q=np.abs(v-bg).max(2)>16;q=cv2.morphologyEx(cv2.morphologyEx(q.astype('uint8'),cv2.MORPH_CLOSE,K(2)),cv2.MORPH_OPEN,K(1))>0
    n,l,st,_=cv2.connectedComponentsWithStats(q.astype('uint8'));q=(l==1+st[1:,4].argmax()).astype('uint8');cs_2,_=cv2.findContours(q,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cv2.drawContours(q,cs_2,-1,1,-1);q=q>0;q&=dil(holes,3)[s];q&=~(NL|(dil(LINE|STR,4)&pt&~take if SW.get('stops') else NL))[s];a=G(f32(q),.7)*np.clip((np.arange(x1-x0)-1)/9.,0,1)[None];a=a[...,None];out[s]=out[s]*(1-a)+v*a
for b in HIDBOX:
    b=(max(0,b[0]),max(YB,b[1]),min(W,b[2]),min(H+YB,b[3]))
    if b[2]-b[0]<4 or b[3]-b[1]<4 or not holes[b[1]-YB:b[3]-YB,b[0]:b[2]].any():continue
    try:thing(b)
    except ValueError:print('hidden thing: cleared picture shows no shape',b)


# lamp heads that stood in front of a car: the photo's own pixels (cut by hand, logged)

# standing things in front of removed cars
pq=cv2.medianBlur((post*255).astype('uint8'),5)>0;n_,cl,cs9,_=cv2.connectedComponentsWithStats(pq.astype('uint8'));post=np.isin(cl,[i for i in range(1,n_) if cs9[i,4]>90]);a=G(f32(post&holes),.7)[...,None];gC=np.abs(G(lab(C)[...,0],.6)-med(lab(C)[...,0],lot&~pole&~con,20))+1.5*np.abs(lab(C)[...,2]-med(lab(C)[...,2],lot&~pole&~con,20));useC=dil(gC>13,2);src=np.where(useC[...,None],f32(C),f32(V));out=out*(1-a)+src*a

# wires back on top
a=np.where(holes&~post&~dil(wz,1)&~NL,al,0)[...,None];g_=(col*a)*np.clip(G(out.mean(2),2)/160,.35,1.1)[...,None];out=out+g_
# joins: only on the hole side
a=np.clip(G(f32(holes),1.1)*2,0,1);a[~dil(holes,1)]=0;res=(base*(1-a[...,None])+out*a[...,None]);res[holes]=out[holes]
czs=dil(cz,8);res[czs]=out[czs];srcW=base.copy();pass
zw_=(dil(WA>0,2)&(wkeep|wout|dil(holes,2)))[...,None];wa_=WA[...,None];res=np.where(zw_&(wa_>0),srcW*wa_+out*(1-wa_)*1.0,res)
res=res.round().clip(0,255).astype('uint8');
for _x in('out','base','srcW','Vl','V','C','src','Vs','q','hs_','HEAD','hd','al','col','g_','gC'):globals().pop(_x,None)
gc.collect();La=lab(res);flat=ero(lot,4)&~dil(NL|SOL,4)&~dil(WA>0,2)&~dil(pole|fix|cov|walk|wet|con_|wall|sdz|sdh|cz|island|dil(post,1),4);w=f32(flat);wt=G(w,2.5)*flat
for i in(1,2):
    big_=G(La[...,i]*w,90)/np.maximum(G(w,90),1e-2);sm_=G(La[...,i]*w,3)/np.maximum(G(w,3),1e-2);La[...,i]-=(sm_-big_).clip(-14,14)*.8*wt
res=np.where(wt[...,None]>.01,cv2.cvtColor(La.round().clip(0,255).astype('uint8'),cv2.COLOR_LAB2BGR),res)
bz=np.zeros((H,W),bool)
full=cv2.imread(I+'01-daylight_daylight.png');full[YB:]=res;cv2.imwrite('n1.png',full)
_n,_l,_s,_=cv2.connectedComponentsWithStats(NODON.astype('uint8'),connectivity=8);_hn,_hl,_hs,_=cv2.connectedComponentsWithStats((holes&filled).astype('uint8'),connectivity=8);_mb=np.bincount(_hl[NODON],minlength=_hn);_pk=np.zeros((H,W),'uint16')
for _t in PICKS:_pk[_t[5]:_t[5]+_t[1],_t[4]:_t[4]+_t[1]]+=1
_big=_hs[1:,4]>=30;json.dump(dict(plain=STAT,holes=int(_big.sum()),holes_all_from_donors=int((_big&(_mb[1:]==0)).sum()),holes_partly_fallback=int((_big&(_mb[1:]>0)&(_mb[1:]<.9*_hs[1:,4])).sum()),holes_mostly_fallback=int((_big&(_mb[1:]>=.9*_hs[1:,4])).sum()),hole_px=int((holes&filled).sum()),fallback_px=int(NODON.sum()),pieces_used=len(PICKS),same_ground_used_px={str(k):int((_pk>=k).sum()) for k in(1,2,3,4,6)},most_times_one_spot=int(_pk.max()),flagged_no_plain_donor=[[int(q[0]),int(q[1]+YB),int(q[0]+q[2]),int(q[1]+YB+q[3]),int(q[4])] for q in _s[1:] if q[4]>=30]),open('donors.json','w'));json.dump(PICKS,open('picks.json','w'),default=int);np.savez_compressed('donor-maps.npz',nodonor=NODON,used=_pk)
touched=dil(SLAB,3)|dil(WA>0,2)|bz|dil(holes,1)|czs|smz|dil(post&holes,3)|flat;np.savez_compressed('touched.npz',t=touched,smz=smz,holes=holes,post=post)
print('real photo kept, whole lot: %.1f%%'%(100*((cv2.absdiff(res,D).max(2)==0)&lot).sum()/lot.sum()),'changed outside allowed',int(((cv2.absdiff(res,D).max(2)>0)&~dil(touched,14)).sum()))
