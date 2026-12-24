"""Loads one version's names. VERSION and the only name file it may open come from version.json beside the build."""
import json,cv2,numpy as np,resolve as S,outline as O
def load(YB,H,W,D):
    v=json.load(open('version.json'));z=50;b=np.load('../auto/band.npz');m=np.load('../auto/m6.npz');body=b['body'][z:];lot=b['lot'][z:];line=m['line'][z:]
    sh=cv2.morphologyEx(m['sh'][z:].astype('uint8'),cv2.MORPH_OPEN,O.K(5))>0;veh=O.dil(body,3)|(sh&O.dil(body,60))
    if v['mode']=='B':
        L={w:[] for w in'AB'}
        for w in'AB':
            for p in v['labels'][w]:L[w]+=json.load(open(p))['things']
        F,HB=S.from_labels(L,body,veh,YB)
    else:
        g=lambda p:cv2.imread(p,0)[YB:]>0;pmap=g(v['paint']);maps={k:g(p) for k,p in v['maps'].items()}
        c=O.Ctx(D,veh,lot,pmap|line,maps,YB);R=json.load(open(v['rows']))
        if v['mode']=='C':
            R=[r for r in R if r['type']!='paint' and r['type']!='grass']+[dict(src='pipeline maps',type='paint',name='paint mask',conf=100,group=True,box=[0,YB,W,YB+H],map=True,mask=pmap&~veh)]+[dict(src='pipeline maps',type=t,name=n+' map',conf=100,box=[0,YB,W,YB+H],ground=True) for t,n in(('curb','concrete'),('grass','grass'),('building','building'))]
        L,F,HB,log=S.from_rows(R,c,body)
        if v.get('wires'):                                   # RE-117 switch W: the pipeline's own wire mask, measured on the photo, so one source is enough
            import wirepaths as WP
            wm=cv2.imread(v['wiremask'],0)[YB:];q,n=WP.rows(wm,c.bh,veh,YB);L['A']+=q;L['B']+=[dict(t,name=t['name']+' (same)') for t in q];
            if v.get('gptwires'):
                import gptwires;x,lg=gptwires.extra(v['gptwires'],q,cv2.GaussianBlur(cv2.cvtColor(D,cv2.COLOR_BGR2GRAY),(0,0),.7),c.bh,veh,YB);print('GPT wires:',len(x),'new paths',lg);q=q+x;L['A']+=x;L['B']+=[dict(t,name=t['name']+' (same)') for t in x]
            json.dump(q,open('wire-paths.json','w'),default=float);print('pipeline wire mask:',n,'pieces,',len(q),'paths,',sum(len(t['pieces'])>1 for t in q),'joined')
        json.dump(log,open('things.json','w'),indent=0,default=float)
    U=S.umask(F,H,W,YB);json.dump([{k:x for k,x in f.items() if k!='t'} for f in F],open('flags.json','w'),indent=0,default=float);json.dump(HB,open('hidden.json','w'),default=int);json.dump({w:[{k:(x if k!='rings' or len(str(x))<20000 else 'large') for k,x in t.items()} for t in L[w]] for w in L},open('lists.json','w'),default=float)
    np.savez_compressed('flagmask.npz',U=U);print('version',v['mode'],'names',{w:len(L[w]) for w in L},'flags',len(F),'hidden boxes',len(HB));return L,F,HB,U
