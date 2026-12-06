"""Benchmark changes one at a time and export review geometry."""
from collections import Counter
from copy import deepcopy

import cv2 as cv
import numpy as np

from .fable import statuses
from .improve import ends_test, ladder, overlaps, reanchor

COL = dict(green=(70,230,60),blue=(255,150,30),red=(40,40,255),end=(255,224,165))


def metrics(rs, zs):
    status, groups = statuses(rs,zs)
    e = np.abs([v for rid,r in rs['rows'].items() if status[rid]=='green' for v in r['loo']])
    counts = Counter('own' if h['ok'] else 'blank' if h.get('suppressed_by') or groups[h['pair']]=='red' else 'carried' for h in zs.values())
    return dict(rows=dict(Counter(status.values())),lines={c:sum(r['n'] for k,r in rs['rows'].items() if status[k]==c) for c in ('green','blue','red')},
                zones=dict(counts), own_stripes=sum(h['ok'] and h['stripes_ok'] for h in zs.values()),
                median_ft=float(np.median(e)) if len(e) else None, n=len(e), within_ft=float((e<=1).mean()) if len(e) else None,
                dentist=dict(status=status['end_single'], measured=rs['rows']['end_single']['measured']) if 'end_single' in status else None)


def noninferior(before, after):
    return (all(after['rows'].get(c,0)>=before['rows'].get(c,0) for c in ('green','blue')) and
            (before['median_ft'] is None or (after['median_ft'] is not None and after['median_ft'] <= before['median_ft'] + 1e-8)))


def run(args, model, photo, lot, buildings, maps, x, z, registration):
    from .__main__ import dump
    def fit_pairs(m):
        fits = {}
        for g in model.groups:
            xc=x.copy(); xc[5]-=z[g]
            fits[g]=model.fit_pair(xc,g,m)
        return fits
    def place(fits,m,guard=False,force=()):
        rows = model.run(x,z,m,fits,end_guard=guard,force=force)
        zones = model.run_zones(x,z,m,{g:r['fit'] for g,r in rows['pairs'].items()})
        return rows,zones
    m = maps['base']
    fits = fit_pairs(m)
    state = place(fits,m)
    table = []
    if args.benchmark:
        folder=args.out/'baseline'; folder.mkdir(exist_ok=True)
        save_result(args,folder,model,x,z,*deepcopy(state),photo,lot,None,registration)
    base = metrics(*state)
    print('port baseline',base,flush=True)
    def attempt(name, proposed, detail=None, eligible=True):
        nonlocal state
        a,b = metrics(*state),metrics(*proposed)
        keep = eligible and noninferior(a,b)
        table.append(dict(change=name,before=a,after=b,kept=keep,detail=detail))
        if keep: state=proposed
        print(name, 'kept' if keep else 'declined', b,detail,flush=True)
        return keep
    if 'extra' in maps:
        candidate = fit_pairs(maps['extra'])
        if attempt('extra paint',place(candidate,maps['extra']), 'local fits; locked base initialization'):
            m,fits=maps['extra'],candidate
    else:
        attempt('extra paint',state,'no second exposure supplied',False)
    test = ends_test(state[0]['rows'])
    guarded = attempt('end guard',place(fits,m,True),test)
    attempt('clip buildings and lot',state,clip_counts(state[0],lot,buildings))
    trial = deepcopy(state)
    changes = overlaps(trial[1], statuses(*trial)[1],lot.shape)
    if not attempt('overlapping zones',trial,changes,bool(changes)):
        changes=[]
    force=set()
    trial=deepcopy(state)
    proposals, trials = reanchor(model,x,z,m,trial[0],trial[1],fits,guarded,force)
    if force:
        candidate=place(proposals,m,guarded,force)
        for g in force:
            for zid,h in trial[1].items():
                if h['pair']==g and h.get('anchor_evidence'):
                    candidate[1][zid]=h
        for zid,h in state[1].items():
            if h.get('suppressed_by'): candidate[1][zid]=deepcopy(h)
    else:
        candidate=state
    attempt('zone-to-red-row anchor',candidate,trials,bool(force))
    trial=deepcopy(state)
    traces={zid:ladder(model,x,z,m,h) for zid,h in trial[1].items() if not h.get('suppressed_by')}
    for zid,h in trial[1].items():
        if zid in traces: h['trace']=traces[zid]
    attempt('straight-edge paint trace',trial,traces,any(t['accepted'] for t in traces.values()))
    save_result(args,args.out,model,x,z,*state,photo,lot,buildings,registration)
    dump(args.out/'experiments.json',dict(baseline=base,steps=table,final=metrics(*state)))


def chunks(a,b,lot,buildings):
    """Visible segment fragments and counts of sample positions masked from review."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    n=min(20000,max(2,int(np.linalg.norm(np.clip(b-a,-20000,20000))*2)+1))
    points=a+np.linspace(0,1,n)[:,None]*(b-a)
    px,py=np.rint(np.clip(points,-1e8,1e8)).astype(int).T
    good=(px>=0)&(px<lot.shape[1])&(py>=0)&(py<lot.shape[0]); bld=np.zeros(n,bool); inside=np.zeros(n,bool)
    bld[good]=buildings[py[good],px[good]]; inside[good]=lot[py[good],px[good]]
    visible=inside&~bld
    ix=np.flatnonzero(np.diff(np.r_[False,visible,False]))
    return [points[[i,j-1]].tolist() for i,j in zip(ix[::2],ix[1::2]) if j-i>=2],int(bld.sum()),int((~inside).sum())


def clip_counts(rows,lot,buildings):
    detail=Counter()
    for r in rows['rows'].values():
        for a,b,c,d in r['px']:
            shown,n,m=chunks([a,b],[c,d],lot,buildings)
            detail['building_segments']+=bool(n); detail['outside_segments']+=bool(m)
            detail['entirely_hidden']+=not shown
    return dict(detail)


def write(path,img):
    if not cv.imwrite(str(path),img,[cv.IMWRITE_JPEG_QUALITY,92]):
        raise OSError(f'Cannot write {path}')


def save_result(args,out,model,x,z,rs,zs,photo,lot,buildings,registration):
    from .__main__ import dump,load
    st,ps=statuses(rs,zs)
    spacing=[h['stripes']['spacing'] for h in zs.values() if h['stripes_ok']]
    mask = lot & ~buildings if buildings is not None else None
    canvas=photo.copy(); height,width=photo.shape[:2]; s=width/5280
    def stroke(a,b,state,n):
        a,b=np.asarray(a),np.asarray(b); col=COL[state]
        def line(p,q):
            cv.line(canvas,tuple(np.rint(np.clip(p,-1e8,1e8)).astype(int)),tuple(np.rint(np.clip(q,-1e8,1e8)).astype(int)),col,max(1,round(n*s)),cv.LINE_AA)
        if state=='red':
            size=min(1000,max(1,int(np.linalg.norm(b-a)/max(2,14*s))))
            for k in range(0,size,2): line(a+(b-a)*k/size,a+(b-a)*min(k+1,size)/size)
        else: line(a,b)
    def path(points,state,n):
        for a,b in zip(points[:-1],points[1:]): stroke(a,b,state,n)
    for rid,r in rs['rows'].items():
        r['status']=st[rid]; r['visibility_ledger']=[]
        for p,source in zip(r['px'],r['src']):
            if mask is not None:
                spans,behind,outside=chunks(p[:2],p[2:],lot,buildings)
                r['visibility_ledger'].append(dict(visible_px=spans,behind_building=bool(behind),outside_lot=bool(outside)))
            state='end' if source=='end' and st[rid]=='green' else st[rid]
            stroke(p[:2],p[2:],state,4 if source=='paint' else 2 if state=='red' else 3)
    for e in rs['elements']:
        if e['kind']=='divider':
            path(e['px'],ps[e['pair']],4)
            if mask is not None:
                e['visible_px']=[span for a,b in zip(e['px'][:-1],e['px'][1:]) for span in chunks(a,b,lot,buildings)[0]]
    for zid,h in zs.items():
        h['status']='blank' if h.get('suppressed_by') else 'green' if h['ok'] else 'blue' if ps[h['pair']]!='red' else 'red'
        h['consistent_with_row']=st[h['row']]!='red' and (not h['ok'] or np.linalg.norm(h['move'][:2])<=2 or bool(h.get('anchor_evidence')))
        h['stripe_status']='blank'
        if h['status']=='blank':
            h['stripes_px']=[]
            continue
        if h['status']!='red' and h['stripes_ok'] and h['ok']:
            h['stripe_status']='green'
        elif h['status']!='red' and spacing:
            h['stripes_px']=model.fallback_stripes(x,z,rs,zs,zid,float(np.median(spacing)),90.)
            h['stripe_status']='blue'
        path(h['outline_px'],h['status'],4 if h['status']!='red' else 2)
        for p in h['stripes_px']:
            if h['stripe_status']!='blank': stroke(p[:2],p[2:],h['stripe_status'],2)
        if mask is not None:
            h['outline_visible_px']=[span for a,b in zip(h['outline_px'][:-1],h['outline_px'][1:]) for span in chunks(a,b,lot,buildings)[0]]
            h['stripes_visible_px']=[span for p in h['stripes_px'] for span in chunks(p[:2],p[2:],lot,buildings)[0]]
    if mask is None:
        # Benchmark overlay matches Fable's surrounding tolerance; final is hard-clipped.
        mask=cv.dilate(lot.astype('uint8'),np.ones((9,9),'uint8'))>0
    canvas[~mask]=photo[~mask]
    for name,(l,t,r,b) in (load(args.views).items() if args.views else []):
        if PathName(name)!=name or not (0<=l<r<=width and 0<=t<b<=height):
            raise ValueError(f'Invalid review crop: {name}')
        write(out/f'{name}.jpg',canvas[t:b,l:r])
    boxw=max(1,int(1600*s)); y0=int(height*.84); x0=int(60*s); step=max(8,int(66*s))
    cv.rectangle(canvas,(x0,y0),(x0+boxw,y0+step*5),(20,20,20),-1)
    for i,(c,text) in enumerate((('green','GREEN   measured paint'),('blue','BLUE    carried by row or zone'),('end','END     rigid row position'),('red','RED     unconfirmed; leave blank'))):
        y=y0+step*(i+1)
        cv.line(canvas,(x0+int(30*s),y),(x0+int(145*s),y),COL[c],max(1,int(8*s)))
        cv.putText(canvas,text,(x0+int(180*s),y),cv.FONT_HERSHEY_SIMPLEX,max(.25,1.28*s),(255,255,255),max(1,round(2*s)),cv.LINE_AA)
    write(out/'full.jpg',canvas)
    topdown(out,model,x,z,zs,photo,mask)
    dump(out/'row_ledger.json',rs['rows']); dump(out/'zone_ledger.json',zs)
    dump(out/'placement.json',dict(units=dict(ground='feet',image='pixels'),camera_parameters=x,registration=registration,
                                   relief_ft=z,rows=rs['rows'],pairs=rs['pairs'],zones=zs,dividers=[e for e in rs['elements'] if e['kind']=='divider']))


def PathName(s):
    return ''.join(c for c in s if c.isalnum() or c in '-_')


def topdown(out,model,x,z,zs,photo,mask):
    tiles=[]
    for zid,h in zs.items():
        poly=np.asarray(h['outline_ft']); lo=poly.min(0)-2; hi=poly.max(0)+2
        s=min(340/max(1,hi[0]-lo[0]),155/max(1,hi[1]-lo[1]))
        u,v=np.meshgrid(np.arange(364),np.arange(195)); q=np.c_[lo[0]+(u.ravel()-12)/s,hi[1]-(v.ravel()-25)/s]
        xc=x.copy(); xc[5]-=z[h['pair']]
        xy=model.g2p(xc,q).reshape(195,364,2).astype('float32')
        top=cv.remap(photo,xy,None,cv.INTER_LINEAR); bottom=top.copy()
        if h['status'] in ('green','blue'):
            for p,c in [(h['outline_px'],h['status']),*((l,h['stripe_status']) for l in h['stripes_px'] if h['stripe_status']!='blank')]:
                ft=model.px_to_ground(np.asarray(p).reshape(-1,2),xc[3],xc[4],xc[5]); d=np.c_[12+(ft[:,0]-lo[0])*s,25+(hi[1]-ft[:,1])*s]
                cv.polylines(bottom,[np.rint(d).astype('int32')],False,COL[c],2,cv.LINE_AA)
            show=cv.remap(mask.astype('uint8'),xy,None,cv.INTER_NEAREST)>0; bottom[~show]=top[~show]
        cv.putText(top,f"{zid}: {h['status']}",(10,17),cv.FONT_HERSHEY_SIMPLEX,.49,(255,255,255),1,cv.LINE_AA)
        tiles.append(np.vstack([top,bottom]))
    if not tiles:
        tiles=[np.zeros((390,364,3),'uint8')]
        cv.putText(tiles[0],'No striped zones in pattern',(12,25),cv.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv.LINE_AA)
    tiles += [np.zeros_like(tiles[0])]*((-len(tiles))%4)
    write(out/'striped_zones_topdown.jpg',np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
