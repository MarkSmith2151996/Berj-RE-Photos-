"""Measure overhead row inventories and merge them without moving V1 evidence."""
from collections import Counter
import math

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..lotmodel.camera import project
from .layout import discover, evidence, ridge, row_tracks, pattern as native_fit
from .registration import audit, grid


def _row(key, lines, color, to_feet, quality, count=None):
    q = project(to_feet, lines).reshape(-1,2,2)
    if len(q)<2: raise ValueError(f'Row {key} requires at least two boundaries')
    mids=q.mean(axis=1); delta=np.diff(mids,axis=0); axis=mids[-1]-mids[0]
    axis/=np.linalg.norm(axis)
    spans=q[:,1]-q[:,0]; lengths=np.linalg.norm(spans,axis=1)
    return dict(id=key,color=color,lines_ft=q.tolist(),confidence=quality,
                start_ft=mids[0].tolist(),end_ft=mids[-1].tolist(),direction_en=axis.tolist(),
                stall_count=len(q)-1 if count is None else int(count),boundary_count=len(q),
                spacing_ft=float(np.median(delta@axis)),line_length_ft=float(np.median(lengths)),
                angle_deg=float(np.median(np.degrees(np.arccos(np.clip(np.abs(spans@axis)/lengths,0,1))))))


def analyze(ref, trace=None, roi=None):
    """Return metric paint vectors. Unreviewed streaks are proposals, not a complete survey."""
    trace=trace or {}; tr=ref.to_feet
    has_rows='rows' in trace
    # Scene mask is a per-run input (pixel frame of the captured mosaic).
    mask=np.ones(ref.image.shape[:2],np.uint8)
    if roi is not None:
        mask[:]=0; cv.fillPoly(mask,[np.rint(roi).astype(np.int32)],1)
    marks=[] if has_rows else discover(ref.image,mask.astype(bool))
    candidate=[]
    if has_rows:
        for r in trace['rows']:
            lines=np.array(r['lines_px'],float)
            candidate.append((r['id'],lines,r['color'],r.get('confidence',.8),r.get('stall_count')))
    else:
        for i,(indices,lines,color) in enumerate(row_tracks(marks)):
            q=native_fit(indices,lines,int(max(indices))+1,tr)
            q[indices]=lines
            candidate.append((f'R{i+1:02}',q,color,.45,None))
    peaks=evidence(ref.image); valid=mask*255
    rows=[]
    for key,lines,color,confidence,count in candidate:
        refined=[]; qualities=[]
        for p in lines:
            q,quality,_,_=ridge(p,peaks[color],valid,max(2,min(5,round(.7/ref.ft))),5)
            refined.append(q if quality>=.58 else p); qualities.append(round(quality,3))
        row=_row(key,refined,color,tr,confidence,count)
        row['boundary_support']=qualities
        rows.append(row)
    elements=[]
    for el in trace.get('elements',marks):
        elements.append(dict(type=el['type'],color=el['color'],id=el.get('id',f'E{len(elements)+1:03}'),
                             fill=el.get('fill',False),confidence=el.get('confidence',.35),
                             feet=project(tr,el['photo_px']).tolist()))
    return dict(units='feet',axes=['east','north'],source=ref.info,rows=rows,elements=elements,
                completeness='reviewed trace' if has_rows else 'automatic line proposals; symbol review required')


def registration(camera, ref, md, center, ties=(), seed=None):
    """Fit a full plane on the training groups and score unseen whole-stall ties in feet."""
    lat,lon=center; scale=grid(20,lat,lon)[2]*256*2**20/360
    x=(md['lon']-lon)*scale if md['lon'] is not None else 0.
    y=(md['lat']-lat)*scale/max(.001,math.cos(math.radians(lat))) if md['lat'] is not None else 0.
    shift=np.array([[1,0,x],[0,1,y],[0,0,1.]])
    prior=np.linalg.inv(ref.to_feet)@shift@np.asarray(camera,float)
    groups={}
    for t in ties:
        group=t['stall']
        if group in groups and groups[group]!=bool(t['holdout']):
            raise ValueError(f'Stall {group} appears in both registration folds')
        groups[group]=bool(t['holdout'])
    res=audit(ties,ref.ft)
    res.update(camera_seed_photo_to_reference=prior.tolist(),pixel_ft=ref.ft, gate_median_ft=.5,
               placement='reference' if res['accepted'] else 'V1 indexed spacing only')
    h=res.get('photo_to_satellite')
    # A supplied coarse transform (using stable pavement landmarks) locates row identities only.
    matching=np.asarray(seed if seed is not None else (h if h is not None else prior),float)
    if h is not None: res['photo_to_reference']=res.pop('photo_to_satellite')
    if not res['accepted']: res.setdefault('error','Held-out metric registration gate not met')
    return res, matching


def merge(layout, inventory, reg, matching, ref, allowed, *, row_anchors=None, preserve_fragments=None):
    """Match row boundaries to V1; a failed audit never places a hidden stroke globally."""
    H=np.asarray(layout['photo_to_feet']); dest=np.linalg.inv(H)
    T=ref.to_feet@matching
    metric=ref.to_feet@np.asarray(reg['photo_to_reference']) if reg['accepted'] else None
    visible=[e for e in layout['elements'] if e['source']=='visible']
    tracks=[e for e in visible if e['type']=='stall_line']
    indexed={e['id']:e for e in tracks}; assigned=set(); add=[]; ledger=[]
    frame_h,frame_w=allowed.shape
    def inside(p):
        xy=np.rint(np.linspace(*p,25)).astype(int); x,y=xy.T
        ok=(x>=0)&(x<frame_w)&(y>=0)&(y<frame_h)
        return bool(ok.any() and allowed[y[ok],x[ok]].mean()>=.5)
    for row in inventory['rows']:
        ref_q=np.asarray(row['lines_ft']); key=row['id']; rowslots={}
        if row_anchors is not None and key in row_anchors:
            for i,item in row_anchors[key].items():
                el=indexed[item] if isinstance(item,str) else dict(type='stall_line',color=row['color'],
                     id=f'V-{key}-{i}',source='visible',photo_px=item,fill=False)
                rowslots[int(i)]=el
        elif tracks:
            pool=[e for e in tracks if e['color']==row['color'] and e['id'] not in assigned]
            if pool:
                q=project(T,[e['photo_px'] for e in pool]).reshape(-1,2,2)
                err=np.minimum(np.linalg.norm(q[:,None]-ref_q,axis=-1).mean(axis=-1),
                               np.linalg.norm(q[:,None,::-1]-ref_q,axis=-1).mean(axis=-1))
                ixs,jxs=linear_sum_assignment(err)
                rowslots={int(j):pool[i] for i,j in zip(ixs,jxs) if err[i,j]<=min(3.,row['spacing_ft']*.43)}
        if any(i<0 or i>=len(ref_q) for i in rowslots): raise ValueError(f'Row anchor out of range: {key}')
        slots=sorted(rowslots); oriented=[]
        for i in slots:
            p=np.asarray(rowslots[i]['photo_px']); q=project(T,p)
            if np.linalg.norm(q-ref_q[i][::-1]) < np.linalg.norm(q-ref_q[i]): p=p[::-1]
            oriented.append(p)
            assigned.add(rowslots[i]['id'])
        predict=None
        if metric is not None:
            predict=project(np.linalg.inv(metric),ref_q).reshape(-1,2,2)
        elif len(slots)>=2:
            predict=native_fit(slots,oriented,len(ref_q),H)
        kept=[]; missing=[]; clipped=[]
        for i in range(len(ref_q)):
            if i in rowslots:
                e=rowslots[i]; p=np.asarray(e['photo_px']); source='visible'
            elif predict is not None:
                e={}; p=predict[i]; source='reference' if metric is not None else 'pattern'
            else:
                missing.append(i); continue
            if i not in rowslots and not inside(p):
                clipped.append(i); continue
            add.append(dict(e,id=e.get('id',f'R-{key}-{i}'),type='stall_line',color=row['color'],source=source,
                            row=key,slot=i,photo_px=p.tolist(),feet=project(H,p).tolist(),fill=False,
                            width_ft=e.get('width_ft',1/3)))
            kept.append(i)
        ledger.append(dict(row=key,expected_boundaries=len(ref_q),expected_stalls=row['stall_count'],
                           actual_boundaries=len(kept),anchored=slots,unlocated=missing,clipped=clipped))
    # Typed visible features remain authoritative. Unclassified fragments require explicit corroboration.
    remainder=[e for e in visible if e['id'] not in assigned and e['type']!='divider' and
               (e['type']!='paint_fragment' or preserve_fragments is None or e['id'] in preserve_fragments)]
    confirmed_dividers=[e for e in visible if e['type']=='divider']
    for e in confirmed_dividers:
        supported=[r for r in inventory['elements'] if r['type']=='divider']
        if supported or preserve_fragments is None or e['id'] in preserve_fragments: remainder.append(e)
    new=[*add,*remainder]
    # Non-row elements can only be placed globally after the registration gate; avoid duplicating visible features.
    if metric is not None:
        for ref_el in inventory['elements']:
            if ref_el['type']=='paint_fragment' or ref_el['confidence']<.6: continue
            ref_pts=np.asarray(ref_el['feet']); p=project(np.linalg.inv(metric),ref_pts)
            nearby=[e for e in remainder if e['type']==ref_el['type'] and e['color']==ref_el['color']]
            if any(np.min(np.linalg.norm(project(metric,e['photo_px'])[:,None]-ref_pts[None,:],axis=-1))<2.5 for e in nearby):
                continue
            if not inside([p[0],p[-1]]): continue
            new.append(dict(ref_el,id='R-'+ref_el['id'],source='reference',photo_px=p.tolist(),
                            feet=project(H,p).tolist(),width_ft=1/3))
    return dict(layout,elements=new,rows=ledger,registration=reg,counts=dict(Counter(e['source'] for e in new)))
