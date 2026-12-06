"""Blind native-frame crop reviewer; findings never directly edit coordinates."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import cv2 as cv
import numpy as np
from shapely.geometry import LineString, Polygon

from ...judge.codex import Codex
from .chat import frame
from .connected import audit, segs, set_row
from .deliver import write

QUESTION = ('Left: fresh proposed striping. Right: the same crop of original photo. '
            'Only judge the named marking aligned with the small cyan arrows/ticks if shown. '
            'Is anything clearly wrong: a missing line, extra line, row shifted by one stall, '
            'line off real paint, stall line through a striped zone, divider crossing/overshooting a '
            'zone, or zone outline in the wrong shape/position? Ignore occlusion and small offsets. '
            'Return JSON {"type":"none|missing|extra|row_shift|off_paint|zone_crossing|divider_overshoot|zone_shift|zone_shape",'
            '"item":"specific visible feature", "direction":"where and how to correct it", '
            '"confidence":"low|medium|high"}. Use none for no clear issue.')


def crop_box(paths, shape):
    q=np.asarray(paths).reshape(-1,2); h,w=shape[:2]
    lo=np.maximum(np.floor(q.min(0)-max(24,w*.007)).astype(int),0)
    hi=np.minimum(np.ceil(q.max(0)+max(24,w*.007)).astype(int),[w,h])
    return [*lo,*hi]


def crop_pair(current, original, box, focus=None):
    l,t,r,b=box; panels=[im[t:b,l:r].copy() for im in (current,original)]
    if focus is not None:
        x,y=np.rint(np.asarray(focus)-[l,t]).astype(int)
        for im in panels:
            cv.line(im,(x-13,y-14),(x-4,y-5),(255,255,0),2,cv.LINE_AA)
            cv.line(im,(x+13,y+14),(x+4,y+5),(255,255,0),2,cv.LINE_AA)
    pair=np.hstack([panels[0],np.zeros((b-t,6,3),'uint8'),panels[1]])
    s=min(2,1560/pair.shape[1],920/pair.shape[0]); return cv.resize(pair,None,fx=s,fy=s,interpolation=cv.INTER_AREA if s<1 else cv.INTER_CUBIC)


def controls(layout, painter, model, x, z):
    usable=[(k,r) for k,r in layout['rows'].items() if r['status']=='green' and len(r['px'])>=5]
    usable.sort(key=lambda q:-q[1]['src'].count('paint'))
    zones=[(k,h) for k,h in layout['zones'].items() if h['status']=='green' and h['stripes_px']]
    zones.sort(key=lambda q:-q[1]['score'])
    for j in range(2):
        for i,kind in enumerate(('row_shift','missing','extra','zone_crossing','zone_shift','divider_overshoot')):
            v=deepcopy(layout)
            if i<3 and usable:
                name,r=usable[(j*3+i)%len(usable)]; w=v['rows'][name]; xf=frame(x,z,r['pair']); ground=np.asarray(r['ground'])
                matches=[k for k,s in enumerate(r['src']) if s=='paint' and 0<k<len(ground)-1]; k=matches[len(matches)//2] if matches else len(ground)//2
                center=np.asarray(r['px'][k]).reshape(2,2).mean(0)
                if kind=='row_shift':
                    delta=np.asarray(r['spine_ft'][1])*r['template']['spacing_ft']*(1 if j else -1)
                    w['px']=[model.g2p(xf,p+delta).flatten() for p in ground]; center=np.asarray(w['px'][-1 if j else 0]).reshape(2,2).mean(0)
                elif kind=='missing':
                    for attr in ('px','ft_per_px'): del w[attr][k]
                else:
                    add=(ground[k]+ground[k-1])/2; p=model.g2p(xf,add); w['px'].append(p.flatten()); w['ft_per_px'].append(w['ft_per_px'][k]); center=p.mean(0)
                paths=[*r['px'],*w['px']]
            elif i>=3 and zones:
                name,h=zones[(j*3+i-3)%len(zones)]; w=v['zones'][name]; xf=frame(x,z,h['pair']); poly=np.asarray(h['outline_ft']); center=poly.mean(0)
                paths=segs(h['outline_px']); row=layout['rows'][h['row']]
                if kind=='zone_shift':
                    delta=np.asarray(row['spine_ft'][1])*3*(1 if j else -1)
                    w['outline_px']=model.g2p(xf,np.vstack([poly,poly[0]])+delta).tolist()
                    w['stripes_px']=[model.g2p(xf,model.px_to_ground(np.asarray(p).reshape(2,2),*xf[3:6])+delta).flatten() for p in h['stripes_px']]
                    paths.extend(segs(w['outline_px']))
                else:
                    axis=np.asarray(row['template']['axis'] if kind=='zone_crossing' else row['spine_ft'][1]); extent=max(6,min(22,np.ptp(poly@axis)/2+4))
                    if kind=='divider_overshoot':
                        o,u=np.asarray(row['spine_ft']); hits=LineString([o-2000*u,o+2000*u]).intersection(Polygon(poly))
                        if hits.length>1: center=np.asarray(hits.centroid.coords[0])
                        else: center=.65*center+.35*(o+((center-o)@u)*u)
                    p=model.g2p(xf,[center-extent*axis,center+extent*axis]).flatten()
                    v['dividers']['plant']=dict(px=[p],ft_per_px=[h['ft_per_px']],pair=h['pair']); paths.append(p)
                center=model.g2p(xf,[center])[0]
            else:
                continue
            yield name,kind,v,paths,center


def run(layout,painter,model,x,z,maps,allowed,out,limit,workers):
    reviewer=Codex(out,vision_limit=limit,generation_limit=0,ephemeral=True)
    ledger=dict(controls=[],calibration={},rounds=[],applied=[])
    def transmit(item):
        path, label, hidden = item
        value,receipt=reviewer.vision(path.parent,[path],QUESTION+' Focus: '+label+'.')
        return dict(key=path.parent.name,target=label,planted=hidden,answer=value,receipt=receipt)
    def execute(items):
        with ThreadPoolExecutor(max_workers=workers) as pool: return list(pool.map(transmit,items))
    items=[]
    for i,(label,kind,altered,paths,center) in enumerate(controls(layout,painter,model,x,z)):
        box=crop_box(paths,painter.slab.shape)
        if box[2]<=box[0] or box[3]<=box[1]: continue
        img,_=painter.make(altered); folder=out/'control'/f'{i:02d}'; folder.mkdir(parents=True,exist_ok=True)
        path=folder/'pair.jpg'; write(path,crop_pair(img,painter.original,box,center))
        items.append((path,'zone and immediately adjacent markings' if label in layout['zones'] else 'stall row',kind))
    ledger['controls']=execute(items)
    for r in ledger['controls']:
        k=r['planted']; c=ledger['calibration'].setdefault(k,dict(caught=0,trials=0)); c['trials']+=1
        r['caught']=r['answer'].get('type')==k
        c['caught']+=int(r['caught'])
    eligible={k for k,c in ledger['calibration'].items() if c['trials']>=2 and c['caught']==c['trials']}
    ledger['eligible']=sorted(eligible)
    for epoch in range(1,4):
        img,_=painter.make(layout); items=[]; ids=[]
        for seq in (layout['rows'],layout['zones']):
            for name,r in seq.items():
                paths=r.get('px') if seq is layout['rows'] else segs(r['outline_px']);
                if not len(paths): continue
                box=crop_box(paths,img.shape)
                if box[2]-box[0]<4 or box[3]-box[1]<4: continue
                folder=out/f'round-{epoch}'/f'{len(items):02d}'; folder.mkdir(parents=True,exist_ok=True)
                path=folder/'pair.jpg'; write(path,crop_pair(img,painter.original,box,np.asarray(paths).reshape(-1,2).mean(0)))
                items.append((path,'stall row' if seq is layout['rows'] else 'striped zone',None)); ids.append(name)
        if epoch>1 and not items: break
        votes=execute(items); applied=0
        for key,vote in zip(ids,votes):
            vote['id']=key; value=vote['answer']; kind=value.get('type')
            if kind not in eligible or value.get('confidence')!='high': continue
            before=audit(layout['rows'],layout['zones'],layout['dividers'],allowed,model,x,z,maps)
            candidate=repair(layout,key,kind,before,model,x,z)
            if candidate is None:
                vote['outcome']='No matching independently verified correction'; continue
            after=audit(candidate['rows'],candidate['zones'],candidate['dividers'],allowed,model,x,z,maps)
            if len(after)>=len(before):
                vote['outcome']='Correction failed deterministic re-check'; continue
            layout=candidate; applied+=1
            ledger['applied'].append(dict(round=epoch,item=key,type=kind,violations_before=len(before),violations_after=len(after)))
        ledger['rounds'].append(votes)
        if not applied: break
    ledger['calls']=Counter('error' if r['receipt'].get('error') else 'answered' for r in ledger['controls']+sum(ledger['rounds'],[]))
    return layout,ledger


def repair(layout, key, kind, checks, model, x, z):
    if kind not in ('extra','zone_crossing') or key not in layout['rows']:
        return None
    bad={v['line'] for v in checks if v['item']==key and v['rule'] in ('stall_inside_zone','stall_outside')}
    if not bad: return None
    c=deepcopy(layout); r=c['rows'][key]; ix=[i for i in range(r['n']) if i not in bad]
    set_row(r,model,frame(x,z,r['pair']),np.asarray(r['ground'])[ix],[r['src'][i] for i in ix],[r['slot_indices'][i] for i in ix]); return c
