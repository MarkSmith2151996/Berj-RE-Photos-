"""Process staged cold traces against a placed inventory; all coordinates in feet."""
from pathlib import Path
from collections import Counter, defaultdict
import sys
import cv2 as cv
import numpy as np
from shapely import Polygon,LineString,Point,box,unary_union
from ..natural.ground import apply
from ..droneagent.compare import marks,metric,lookup,sample,masks,svg,draw
from .jobs import image,load,save,write,Frame,Ground,resolution
from .geometry import clean,merge,parts,neighbors,joinable,parallel,axes,angle,fit
from .settings import MATCH,ALIGN,GAP,STALL_ERROR,SPREAD,AGREE,SHARP
from .evidence import score


def inputs(root,c,plan,g):
    doc=load(c['trace'])
    for key,j in plan['jobs'].items():
        folder=root/f'trace{key}'
        if not (folder/'receipt.json').exists(): continue
        raw=load(folder/'result.json')
        for k in ('lines','zones','grids'):
            for item in raw.setdefault(k,[]): item.setdefault('reason','See investigation')
        add=metric(raw,Frame.from_meta(j['frame']),key)
        for k in add: doc[k].extend(add[k])
    save(root/'trace.json',doc)
    def record(m,pts,kind):
        p=np.array(pts,float)
        return dict(m,kind=kind,pts=p,sources=[m['id']],paint=score(root,p),resolution=float(resolution(g,p.mean(0))[0]))
    drone=[record(m,m['pts'],m['kind']) for m in marks(doc)]
    template=load(c['template'])
    before={m['id']:np.array(m['ground_ft']) for m in load(c['before'])['marks']}
    pairs=[(m['points'],before[m['id']]) for m in template['lines'] if m['id'] in before and len(m['points'])==len(before[m['id']])]
    h,_=cv.findHomography(*[np.vstack(x) for x in zip(*pairs)],cv.RANSAC,ALIGN)
    photo=image(c['aerial'])
    domain=Polygon(apply(h,[[0,0],[photo.shape[1]//c['panels'],0],[photo.shape[1]//c['panels'],photo.shape[0]],[0,photo.shape[0]]]))
    aerial=[record(m,m['ground_ft'],m['type']) for m in load(c['placed'])['marks']]
    lot=image(c['lot'],0)
    coarse=load(c['coarse'])
    for m in coarse['marks']:
        p=g.to_ground(apply(np.array(coarse['ground_to_photo']),m['pts']))
        if domain.intersects(Point(p.mean(0))) or not lookup(lot,g.to_photo(p.mean(0)[None]))[0]: continue
        aerial.append(record(dict(m,id='coarse/'+m['id'],source='coarse'),p,m['type']))
    zones=[]
    for z in template['zones']:
        shifts=[m['pts'].mean(0)-before[m['id']].mean(0) for m in aerial if m.get('zone')==z['id'] and m['id'] in before]
        poly=Polygon(apply(h,z['polygon'])+(np.median(shifts,axis=0) if shifts else 0))
        if poly.is_valid: zones.append(dict(z,poly=poly))
    for z in doc['zones']:
        poly=Polygon(z['polygon'])
        if poly.is_valid and not any(p['poly'].intersection(poly).area>ALIGN*poly.area for p in zones):
            zones.append(dict(z,poly=poly))
    return doc,drone,aerial,zones,h


def collisions(ms):
    dup=[]; scraps=[]
    for a,b in neighbors(ms,GAP):
        if a['kind']!=b['kind']: continue
        p,q=a['pts'],b['pts']
        if not parallel(p,q): continue
        l,r=LineString(p),LineString(q)
        if l.length>r.length: l,r=r,l
        if l.within(r.buffer(ALIGN)): dup.append([a['uid'],b['uid']])
        elif a['kind'] not in ('symbol','arrow','other') and joinable(p,q): scraps.append([a['uid'],b['uid']])
    return dup,scraps


def rates(ms):
    counts=defaultdict(lambda:[0,0])
    for m in ms:
        for key in (m['kind'],'all'):
            counts[key][0]+=int(m['paint']['on_paint']);counts[key][1]+=1
    return dict(counts)


def checks(ms,zones,refs):
    dup,scraps=collisions(ms)
    spacing=[]; open_zones=[]; crossed=[]
    for z in zones:
        if z['polygon'][0]!=z['polygon'][-1]: open_zones.append(z['id'])
        if not z['striped']: continue
        poly=Polygon(z['polygon']).buffer(-STALL_ERROR)
        crossed.extend(m['uid'] for m in ms if m['kind']=='stall_line' and LineString(m['pts']).intersects(poly))
        bars=[m for m in ms if m.get('zone')==z['id'] and m['kind']=='stripe']
        if len(bars)>2:
            n=axes(angle(bars[0]['pts']))[1]
            gaps=np.diff(sorted(m['pts'].mean(0)@n for m in bars))
            gaps=gaps[gaps>ALIGN]
            if len(gaps) and np.ptp(gaps)/np.median(gaps)>=SPREAD: spacing.append(z['id'])
    visible={m['uid']:m['error'] for m in ms if m.get('error') is not None}
    return dict(paint=rates(ms),baseline=[rates(ref) for ref in refs],visible=visible,
                errors=[k for k,v in visible.items() if v>STALL_ERROR],duplicates=dup,pieces=scraps,
                spacing=spacing,open=open_zones,crossed=crossed,obstructions=[m['uid'] for m in ms if m['blocked']])


def refine(root,result,shapes,blocked,g,drops):
    """Review pass: resolve conflicting fragments without sacrificing supported paint."""
    def obstructed(p): return lookup(blocked,g.to_photo(sample(p)))
    def remove(m,reason):
        for k in m['sources']: drops[k]=reason
    striped=unary_union([Polygon(z['polygon']) for z in shapes if z['striped']])
    active={}
    for i,m in enumerate(result):
        p=m['pts'];m['paint']=score(root,p)
        ok=m['paint']['on_paint']
        if m['owner']=='aerial' and not ok and obstructed(p).all():
            remove(m,'outside lot or entirely obscured');continue
        if m['kind']=='stall_line' and LineString(p).intersects(striped):
            candidates=list(parts(LineString(p).difference(striped)))
            if candidates:
                q=max(candidates,key=lambda a:LineString(a).length)
                if not ok or score(root,q)['on_paint']: m['pts']=q
        active[i]=dict(m,index=i)
    while True:
        changed=False
        for a,b in neighbors(list(active.values()),GAP):
            if a['index'] not in active or b['index'] not in active or a['kind']!=b['kind']: continue
            def priority(m): return (m['owner']=='drone',m['paint']['on_paint'],LineString(m['pts']).length)
            if priority(b)>priority(a): a,b=b,a
            p,q=a['pts'],b['pts']
            if not parallel(p,q): continue
            if LineString(q).within(LineString(p).buffer(ALIGN)):
                if b['paint']['on_paint'] and not a['paint']['on_paint']: continue
            elif a['kind'] in ('zone_edge','divider','stripe','stall_line') and joinable(p,q):
                # Extend the stronger axis. Do not average views.
                u,n=axes(angle(p))
                t=np.vstack((p,q))@u
                joint=np.outer([min(t),max(t)],u)+n*(p[0]@n)
                check=score(root,joint)
                if not check['on_paint'] and (a['paint']['on_paint'] or b['paint']['on_paint']): continue
                if obstructed(joint).any() and not (obstructed(p).any() or obstructed(q).any()): continue
                a.update(pts=joint,paint=check)
            else: continue
            a['sources']=list(dict.fromkeys(a['sources']+b['sources']))
            del active[b['index']];changed=True
        if not changed: break
    ms=list(active.values())
    # Restore missing exposed sides only with independent strip support.
    for z in shapes:
        borders=[m for m in ms if m.get('zone')==z['id'] and m['kind']=='zone_edge']
        if not borders: continue
        coords=np.asarray(z['polygon'])
        for a,b in zip(coords,coords[1:]):
            p=np.array([a,b]);l=LineString(p)
            if not score(root,p)['on_paint'] or obstructed(p).any(): continue
            if any(parallel(p,m['pts']) and l.distance(LineString(m['pts']))<MATCH for m in ms): continue
            ms.append(dict(borders[0],pts=p,tag='supported edge',sources=[z['id']]))
    return ms


def run(root,mode):
    cv.setNumThreads(1)
    c=load(root/'cfg.json');plan=load(root/'jobs.json');g=Ground.load(c['camera'])
    f=Frame.from_meta(plan['frame']); ids=image(root/'ids.png',0)
    doc,raw,aerial,zones,h=inputs(root,c,plan,g)
    ds,rejected,flags=clean(doc,[dict(m,sources=m['sources'][:]) for m in raw])
    result,shapes,drops=merge(aerial,ds,zones)
    cls,lot,objects,wires,hard=masks(c)
    blocked=~lot|hard|(objects[:,:,3]>0)
    if mode in ('merged','candidate'): result=refine(root,result,shapes,blocked,g,drops)
    ref={m['id']:m for m in raw}
    def assign(p):
        keys=lookup(ids,f.to_px(sample(p)))
        return str(Counter(keys[keys>0].tolist()).most_common(1)[0][0]) if keys.any() else 'outside'
    previous=[]
    for key,sector in load(c['previous'])['sectors'].items():
        for m in sector['marks']:
            p=np.array(m['ground_ft']);previous.append(dict(m,pts=p,paint=score(root,p)))
    inventory=defaultdict(list)
    for i,m in enumerate(result):
        p=m['pts'];m['uid']=str(i);m['paint']=score(root,p)
        m['blocked']=bool(lookup(blocked,g.to_photo(sample(p))).any())
        if m['kind']=='stall_line' and m['owner']=='drone':
            n=axes(angle(p))[1]
            m['error']=max((float(abs((ref[k]['pts']-p[0])@n).max()) for k in m['sources'] if k in ref),default=None)
        for k in m['sources']: inventory[k].append(m['uid'])
    for m in result+aerial+previous: m['sector']=assign(m['pts'])
    metrics={}
    for key in ['all',*plan['jobs'],'outside']:
        def selected(ms): return [m for m in ms if key=='all' or m['sector']==key]
        metrics[key]=checks(selected(result),shapes,[selected([m for m in aerial if m['source']!='coarse']),selected(previous)])
    print('sources',len(raw),len(ds),len(aerial),len(shapes),'drops',Counter(drops.values()),len(rejected))
    print(metrics['all']['paint'],{k:len(v) for k,v in metrics['all'].items()})
    def export(m):
        r={k:m[k] for k in ('id','uid','kind','zone','row','color','owner','tag','paint','resolution','sector','sources','error','rank','pitch','blocked') if k in m}
        return dict(r,ground_ft=m['pts'].tolist(),photo_px=g.to_photo(m['pts']).tolist())
    ledger={m['id']:dict(outputs=inventory[m['id']],reason=None if inventory[m['id']] else drops.get(m['id']),source=m['source'],kind=m['kind'],row=m.get('row'),zone=m.get('zone')) for m in aerial}
    drops={k:v['reason'] for k,v in ledger.items() if v['reason']}
    assert len(ledger)==len(aerial) and all(v['outputs'] or v['reason'] for v in ledger.values())
    payload=dict(marks=list(map(export,result)),zones=shapes,checks=metrics,inventory=ledger,audit_drops=rejected)
    save(root/f'{mode}.json',payload)
    if mode in ('initial','merged'):
        from .pictures import publish
        publish(root,c,g,f,plan,h,raw,result,aerial,drops,rejected,mode)
    if mode=='merged':
        out=Path(c['out'])
        save(out/'merged.json',payload);save(out/'audit.json',flags);save(out/'trace.json',doc)


if __name__=='__main__': run(Path(sys.argv[1]),sys.argv[2])
