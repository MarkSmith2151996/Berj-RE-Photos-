"""Name-first edit, whole lot. Two blind name lists vote; code finds exact edges; real photo by default; holes take real nearby pavement."""
import json,cv2,numpy as np,sys
import os;I=os.environ['RE_IN']+'/';YL=int(np.nonzero((cv2.imread(I+'03-masks_lot.png',0)>0).any(1))[0][0])//10*10;YB=YL-20
rd=lambda p:cv2.imread(p)[YB:].copy()
O,D,C,V=rd(I+'00-photo_original.jpg'),rd(I+'01-daylight_daylight.png'),rd(I+'04-clear_cleared.png'),rd('../auto/f6a.png')
H,W=D.shape[:2];f32=lambda a:a.astype('float32');G=lambda a,q:cv2.GaussianBlur(a,(0,0),q)
K=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2);dil=lambda m,r:cv2.dilate(m.astype('uint8'),K(r))>0;ero=lambda m,r:cv2.erode(m.astype('uint8'),K(r))>0
lab=lambda i:cv2.cvtColor(i,cv2.COLOR_BGR2LAB).astype('float32')
gm=lambda n:cv2.imread(I+n,0)[YB:]>0
def pm(P,m=None):
    m=np.zeros((H,W),'uint8') if m is None else m;cv2.fillPoly(m,[np.round((np.float32(P)-(0,YB))*8).astype(int)],1,shift=3);return m
import keep;from version import load;LST,FLAGS,HIDBOX,UMASK=load(YB,H,W,D)
def M(w,types,minc=0,key='polygon',grp=None):
    m=np.zeros((H,W),'uint8')
    for t in LST[w]:
        if t['type'] in types and t['confidence']>=minc and (grp is None or bool(t.get('group'))==grp):
            if t.get('rings') and key=='polygon':q_=np.zeros((H,W),'uint8');cv2.fillPoly(q_,[np.round((np.float32(r)-(0,YB))*8).astype(int) for r in t['rings']],1,shift=3);m|=q_
            elif t.get(key) and len(t[key])>2:pm(t[key],m)
    return m>0
def vote(types,minc=0,tol=2,key='polygon'):
    a,b=M('A',types,minc,key),M('B',types,minc,key);return (dil(a,tol)&b)|(dil(b,tol)&a)
# ---- names
con=vote(['concrete'],45);hid=vote(['concrete'],45,3,'hidden_polygon')

walk=vote(['curb','grass'],50)|vote(['building'],50);cov=vote(['cover','patch'],50);wet=vote(['wet'],55);fix=vote(['fixture','pole_base'],55);pole=vote(['pole'],55);shade=vote(['shade'],70);stain=vote(['stain'],45)
SW=json.load(open('version.json'))
pA,pB=M('A',['paint'],45),M('B',['paint'],45);LPT=np.zeros((H,W),bool);LPKEEP=np.zeros((H,W),bool)
P2N=(dil(pA,2)&pB)|(dil(pB,2)&pA)               # repair 1: the post rule below keeps its own names; a stall line passing behind a grey post must not count as blue paint round it
if SW.get('linepaint'):LPT=(cv2.imread(SW['linemask'],cv2.IMREAD_UNCHANGED)[YB:,:,3]>0);pA|=LPT;pB|=LPT        # RE-117 switch P: the line stage's layer says where to look; it counts as a confirmed place, `mark` still decides pixel by pixel
p2=(dil(pA,2)&pB)|(dil(pB,2)&pA);p1=pA|pB
lot=gm('03-masks_lot.png');band=np.load('../auto/band.npz');m6=np.load('../auto/m6.npz');z=50
body=band['body'][z:];sh=m6['sh'][z:];line=m6['line'][z:]
CLR=np.zeros((H,W),bool);PLOG=[]                                   # RE-120: places that take today's cleared picture as it is
for i in json.load(open(I+'03-masks_items.json')):                 # a "vehicle" whose own ground is a building is not a vehicle
    if SW.get('people') and i['decision']=='remove' and (not i.get('kind') or (i['ground']=='building' and i['kind']!='vehicle')):      # RE-120 switch H: a person (or thing) in front of a building is a real removal; what is behind it comes from today's cleared picture
        a,b,c_,e=i['box'];q=np.zeros((H,W),bool);q[max(0,b-YB-8):max(0,e-YB+9),max(0,a-8):c_+9]=True
        if not i.get('kind'):q|=keep.reach(dil(body,8)|dil(sh,2),i['box'],[k_['box'] for k_ in json.load(open(I+'03-masks_items.json')) if k_['decision']=='remove' and k_['id']!=i['id']],YB);CLR|=q          # all of what is removed for it, wherever it stands
        else:CLR|=q&~lot
        PLOG.append(dict(id=i['id'],kind=i.get('kind'),box=i['box'],flag='' if i.get('kind') else 'kind missing: treated as a removal'))
    if keep.stands(i,SW.get('people')):
        a,b,c_,e=i['box'];q=np.zeros((H,W),bool)
        if SW.get('people'):q[max(0,b-YB-4):max(0,e-YB+4),max(0,a-4):c_+4]=True          # a box at the frame's edge or above the lot
        else:q[max(0,b-YB-4):e-YB+4,a-4:c_+4]=True
        for k_ in json.load(open(I+'03-masks_items.json')):
            if k_['decision']=='remove' and k_ is not i and k_['id']!=i['id']:
                x0,y0,x1,y1=k_['box'];r_=(2 if k_.get('kind')=='vehicle' else 20) if SW.get('people') else 2;q[max(0,y0-YB-r_):max(0,y1-YB+r_),(max(0,x0-r_) if SW.get('people') else x0-2):x1+r_]=False
        body&=~q
czone=m6['czone'][z:]
if SW.get('people'):CLR&=dil(body,8)|dil(sh,2);json.dump(PLOG,open('people.json','w'))
flat_con=(con|hid)&~walk&~fix
# ---- light around each spot, ignoring everything named
Ld,Lo,Lc=lab(D),lab(O),lab(C)
def med(x,ok,r=25,s=.25):
    y=np.where(ok,x,np.nan);sm=cv2.resize(np.where(ok,x,0).astype('float32'),None,fx=s,fy=s,interpolation=cv2.INTER_AREA);w=cv2.resize(ok.astype('float32'),None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    return cv2.resize(G(sm,r*s*2)/np.maximum(G(w,r*s*2),1e-3),(W,H),interpolation=cv2.INTER_LINEAR)
veh=dil(body,7);bare=~dil(veh|sh,3)&~dil(p1,3)&~con&~walk&~pole&~fix&~cov&~wet
dl,da,db=[Ld[...,i]-med(Ld[...,i],bare) for i in range(3)]
# ---- old paint: named by both, or by one and also shaped like a line to the detector.  Pixels: tinted or bright against their own ground
sdl=1.48*np.median(np.abs(dl[bare&lot]));sdb=1.48*np.median(np.abs(db[bare&lot]))
gl,gb=G(dl,.7),G(db,.9)
mark=(gl>1.5*sdl)|(gb>2.2*sdb)|(gb<-2.2*sdb)
wide_ok=p2|(p1&dil(line,2));pt=wide_ok&mark
pt=cv2.morphologyEx(pt.astype('uint8'),cv2.MORPH_CLOSE,K(1))>0
wl_=np.zeros((H,W),'uint8')
for w in'AB':
    for t in LST[w]:
        if t['type']=='wire' and t.get('line'):cv2.polylines(wl_,[np.round(np.float32(t['line'])-(0,YB)).astype(int)],False,1,9)
crv=vote(['crack'],45,3)
n,l,st,_=cv2.connectedComponentsWithStats(pt.astype('uint8'));ok=(st[:,4]>=7)&~((np.bincount(l[wl_>0],minlength=n)>.7*st[:,4])&(st[:,4]<900));ok[0]=False;pt=ok[l]
single=vote(['paint'],45,2)&~(M('A',['paint'],0,grp=True)&M('B',['paint'],0,grp=True))       # a mark outlined on its own goes whole
protect=pole|fix|cov|walk|wet;SOL=np.zeros((H,W),bool)
if SW.get('stops'):                                 # RE-120 switch S: a thin mark that carries on past a fixture is paint, and it is followed as far as the photo shows it; a solid body is the fixture
    _y=LPT if LPT.any() else p1;_w=keep.halfwidth(_y,H);LINE=keep.strokes(gl,gb,sdl,sdb,_y,_w,wide_ok&mark,veh|dil(pole,2)|cov|wet);SOL,STR,_lg=keep.fixture_or_paint((gb>6*sdb)|(gl>6*sdl),LINE,_y,fix&~pole,~lot|walk,_w,cv2.absdiff(D,C).max(2)<=12)
    STR&=~dil(pole|cov|wet,2);SOL&=~veh;protect=(protect&~STR)|SOL;pt|=LINE&~protect;json.dump(dict(solid_px=int((SOL&dil(lot,70)).sum()),line_px=int(LINE.sum()),line_px_not_in_layer=int((LINE&~dil(LPT,2)).sum()),paint_in_fixtures_px=int(STR.sum()),marks=_lg),open('stops.json','w'))
island=np.zeros((H,W),bool)
rim=(pole|fix)&~ero(pole|fix,5)&dil(P2N&~protect,9)&(db<-7)                # blue paint peeking round a post
pt=(pt|(single&mark))&~protect&~island|rim;pt=(dil(pt,2)|(dil(pt,3)&(dl>-1.2*sdl))|(dil(pt,4)&((np.abs(db)>1.6*sdb)|(dl>1.6*sdl))))&~(crv&(dl<-1.2*sdl))&~(protect&~dil(rim,1))&~island;pt&=dil(lot,70)&~dil(M('A',['grass'],50)|M('B',['grass'],50),2)
apron=con&~dil(lot,2);nn,ll,ss,_=cv2.connectedComponentsWithStats(con.astype('uint8'));street=np.zeros((H,W),bool)
for i in range(1,nn):
    if ss[i,4]>60000:street|=ll==i
yy,xx=np.mgrid[0:H,0:W];tl=np.array([np.nonzero(lot[:,x])[0].max() if lot[:,x].any() else -1 for x in range(W)]);pt&=~((yy>tl[None]+25)&True)      # nothing past the property's street edge
if SW.get('linepaint'):                             # a line crossing a wire or crack must not take it: thin dark runs (settings of the crack finder in outline.py) that go on beyond the line stay
    _g=cv2.GaussianBlur(cv2.cvtColor(D,cv2.COLOR_BGR2GRAY),(0,0),.7);_b=(cv2.morphologyEx(_g,cv2.MORPH_BLACKHAT,K(4))>5)&(gl<-1.2*sdl)&~veh;_n,_l,_s,_=cv2.connectedComponentsWithStats(_b.astype('uint8'),connectivity=8);_o=np.bincount(_l[~dil(LPT,4)],minlength=_n);_k=(_s[:,4]>=12)&(_o>.5*_s[:,4]);_k[0]=False;LPKEEP=_k[_l]&pt;pt&=~LPKEEP
pt_on_con=pt&flat_con;pt&=~(flat_con&~p2)
# ---- cars, people, their shadows
sh2=cv2.morphologyEx((sh&~dil(wet,2)).astype('uint8'),cv2.MORPH_OPEN,K(5))>0        # a car's shadow is broad; thin streaks are wires
sh2&=dil(body,60)
if SW.get('tip'):                                   # RE-120 switch T: the end of a removed car's shadow goes with the rest of it
    _hue=G(da,1.);_hue=dil((np.abs(_hue)>6*1.48*np.median(np.abs(da[bare&lot])))&~dil(p1,2)&~veh,3)                      # a shadow keeps the ground's own colour
    _lg=[];TIP=keep.tip(dl,sdl,sh2,body,p1,pole|fix|cov|walk|wet|shade|m6['czone'][z:]|~lot|dil(wl_,2)|_hue,_lg);sh2|=dil(TIP,4)&~(pole|fix|cov|walk|wet);json.dump(_lg,open('tip.json','w'))
chg=cv2.absdiff(D,C).max(2)>0
take=(veh|sh2)&dil(chg|lot,4)
wall=vote(['building'],60)
take&=~(wall&~dil(body,2))
take&=~(walk&~veh)
real=np.zeros((H,W),bool);pass                                     # a white wire over the street, not paint
pt&=~real;take&=~real
if SW.get('linepaint'):
    _v=LPT&lot&~take&~protect;_n,_l,_s,_=cv2.connectedComponentsWithStats(_v.astype('uint8'),connectivity=8);_m=np.bincount(_l[_v&mark],minlength=_n)/np.maximum(_s[:,4],1);_r=float(mark[bare&lot].mean());_e=np.arange(1,_n)[(_s[1:,4]>=30)&(_m[1:]<2*_r)]
    LPSTAT=dict(layer_px=int(LPT.sum()),in_open_px=int(_v.sum()),visible_px=int((_v&mark).sum()),nothing_visible_px=int((_v&~mark).sum()),mark_rate_on_bare_ground=round(_r,3),pieces_in_open=int((_s[1:,4]>=30).sum()),pieces_with_nothing_visible=len(_e),dark_things_kept_px=int(LPKEEP.sum()));json.dump(dict(LPSTAT,empty_pieces=[[int(_s[i,0]),int(_s[i,1]+YB),int(_s[i,2]),int(_s[i,3]),int(_s[i,4]),round(float(_m[i]),2)] for i in _e]),open('linepaint.json','w'));print('line-stage paint:',LPSTAT)
pass      # the shade at the sign's foot is in the original, no car stood there
pt&=~(UMASK&~dil(wide_ok&mark,3))                 # keep and flag: an unsure thing keeps the photo's pixels unless old paint is confirmed there
holes=(take|pt)&~island|(take&island&body)
czone=czone&(cv2.absdiff(V,C).max(2)>0)|False;cz=m6['czone'][z:]
# ---- standing things in front of a removed car: their own pixels, cut out of the cleared picture where the ground behind is plain
LV=lab(V)
gc=np.dstack([LV[...,i]-med(LV[...,i],lot&~pole&~con,20) for i in range(3)])
post=dil(pole,2)&(np.abs(gc[...,0])+1.5*np.abs(gc[...,1])+1.5*np.abs(gc[...,2])>13);post=cv2.morphologyEx(post.astype('uint8'),cv2.MORPH_CLOSE,K(2))>0;post=(post&dil(pole,2))|ero(pole,2)
post&=~dil(rim,2)
np.savez_compressed('names.npz',con=flat_con,hid=hid,walk=walk,cov=cov,wet=wet,fix=fix,pole=pole,shade=shade,pt=pt,take=take,holes=holes,post=post,cz=cz,p2=p2,p1=p1,wall=wall,stain=stain,lot=lot)
if __name__=='__main__':
    v=D.copy()
    for m,co in((take,(0,0,255)),(pt,(0,255,255)),(flat_con,(0,200,0)),(cov,(255,255,0)),(wet,(255,80,0)),(walk,(0,140,255)),(fix,(255,0,255)),(post,(255,0,160)),(cz,(200,200,255))):v[m]=(v[m]*.5+np.float32(co)*.5).astype('uint8')
    cv2.imwrite('names_full.jpg',cv2.resize(v,None,fx=.42,fy=.42,interpolation=cv2.INTER_AREA),[1,90]);cv2.imwrite('names_native.png',v)
    left=p1&mark&~pt&lot&~protect&~take;print('sd',sdl,sdb,'paint px',pt.sum(),'left unsure',left.sum(),'holes/lot %.1f%%'%(100*(holes&lot).sum()/lot.sum()))
