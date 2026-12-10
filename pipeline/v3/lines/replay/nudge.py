"""Bounded drone-only checks; retain the original marking on any ambiguity."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .place import exact, load, save
from .render import clip
from ..natural.ground import apply
from ..natural.marks import palette_color


def aabb(points, margin):
    return np.r_[points.min(0)-margin,points.max(0)+margin].tolist()


def angle_diff(a,b):
    return abs((a-b+90)%180-90)


def decide(poly, color, expected, result):
    base = dict(applied=False, shift_ft=0.)
    if result['status'] != 'done':
        return dict(base, reason=result.get('error', result['status']))
    if not expected:
        return dict(base, reason='no unambiguous B periodic grid')
    angle, pitch, phase = expected
    n = np.array([-math.sin(math.radians(angle)), math.cos(math.radians(angle))])
    candidates = []
    for f in result['families']:
        if f['colour'] != color:
            continue
        target = unary_union([Polygon(p) for p in f['parts'] if Polygon(p).is_valid])
        if target.is_empty:
            continue
        iou = target.intersection(poly).area / target.union(poly).area
        candidates.append((iou,f,target))
    if not candidates:
        return dict(base,reason='no same-color autotrace shape')
    iou,f,target = max(candidates,key=lambda q:q[0]); score=f['self']['F']
    marks = [m for m in f['marks'] if m['kind']=='stripe' and m['drawn'] and m['on_paint'] >= .75]
    stats = dict(self_f=score, clear_stripes=len(marks), iou=round(iou,3))
    if score < .83 or len(marks) < 3:
        return dict(base,**stats,reason='self F or three clear stripes gate failed')
    fits = [v for v in f['fits'] if v is not None]
    if not fits or any(angle_diff(v['angle'],angle)>4 or abs(v['spacing']/pitch-1)>.2 for v in fits):
        return dict(base,**stats,reason='stripe angle or spacing disagrees')
    c = np.array([poly.centroid.x,poly.centroid.y]); q = np.array([target.centroid.x,target.centroid.y]); u=q-c
    offsets = [((np.mean(m['pts'],axis=0) @ n-phase + pitch/2)%pitch)-pitch/2 for m in marks]
    perp=float(np.median(offsets)); delta=u+n*(perp-u@n); size=float(np.linalg.norm(delta))
    if np.max(np.abs(np.subtract(offsets,perp))) > .35:
        return dict(base,**stats,reason='clear stripe phases disagree')
    moved=translate(poly,*delta); new_iou=moved.intersection(target).area/moved.union(target).area
    stats.update(proposed_ft=round(size,3), shifted_iou=round(new_iou,3))
    if new_iou < .80 or iou < .65:
        return dict(base,**stats,reason='shape does not match closely enough')
    if size > 1:
        return dict(base,**stats,reason='rigid shift would exceed 1 ft')
    if size < .05 or new_iou < iou+.01:
        return dict(base,**stats,reason='no meaningful outline improvement')
    return dict(stats,applied=True, shift_ft=round(size,3), delta=delta.tolist(),reason='same outline and stripe grid, clear paint')


def run_job(key, points, margin, common, out):
    folder = out / key
    folder.mkdir(exist_ok=True)
    result = None
    for attempt, extra in enumerate((margin, min(margin,1.)),1):
        p, r = folder/f'job-{attempt}.json', folder/f'result-{attempt}.json'
        job = dict(common,box=aabb(points,extra), result=str(r))
        save(p,job)
        try:
            with (folder/f'log-{attempt}.txt').open('w') as log:
                proc = subprocess.run(['run-capped','4G','timeout','-k','3','300',sys.executable,'-m','pipeline.v3.lines.autotrace.lot','--job',str(p)],
                                      timeout=315,stdout=log,stderr=subprocess.STDOUT,check=False,
                                      env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            if proc.returncode in (124,137):
                raise subprocess.TimeoutExpired(proc.args,300)
            result=load(r) if proc.returncode==0 and r.exists() else dict(status='failed', error=f'box worker exit {proc.returncode}')
            break
        except subprocess.TimeoutExpired:
            result=dict(status='timeout',error=f'{attempt} attempt(s) timed out at 300 s')
            save(r,result)
    print(key,result['status'],flush=True)
    return dict(result, attempts=attempt)


def line_end(seg, endpoint, color, result):
    """Trim only an observed, bare extension of an independently traced same edge."""
    if result['status'] != 'done':
        return 0., result.get('error',result['status'])
    a,b = seg if endpoint==0 else seg[::-1]
    u=b-a; length=np.linalg.norm(u); u=u/max(length,1e-10)
    n=np.array([-u[1],u[0]])
    proposals=[]
    for f in result['families']:
        if f['colour']!=color or f['self']['F']<.83:
            continue
        if sum(m['kind']=='stripe' and m['drawn'] for m in f['marks'])<3:
            continue
        for m in f['marks']:
            if m['kind']=='stripe' or not m['drawn'] or m['on_paint']<.8:
                continue
            pts=np.array(m['pts']); q=(pts-a)@u
            if max(abs((pts-a)@n))>.23 or np.ptp(q)<2:
                continue
            for span in m['spans']:
                if span['status']!='bare': continue
                lo,hi=sorted(q[0]+(q[1]-q[0])*np.array(span['t']))
                if lo <= .03 and .2 <= hi <= min(1.,length/4):
                    if any(s['status']=='paint' and min(q[0]+(q[1]-q[0])*np.array(s['t'])) <= hi+.12
                           and max(q[0]+(q[1]-q[0])*np.array(s['t'])) >= hi+1 for s in m['spans']):
                        proposals.append(hi)
    if proposals and max(proposals)-min(proposals)<=.15:
        return min(proposals),'visible same edge with a bare extension'
    return 0.,'no clear same-edge trim; preserve B length'


def main(a):
    g=load(a.geometry); t=np.array(load(a.overhead)['to_feet']); scale=np.linalg.norm(t[:2,0]); a.out.mkdir(exist_ok=True)
    boxes=a.out/'boxes'; boxes.mkdir(exist_ok=True)
    placed=exact(g,t); nudged=copy.deepcopy(placed)
    groups=defaultdict(list)
    for m in placed:
        if m['type']=='stall_line': groups[m['row']].append(m)
    mapping={m['id']:m for m in nudged}
    common=dict(photo=str(a.photo),camera=str(a.camera),map=str(a.map),wires=str(a.wires),objects=str(a.objects),
                fixes=['tips','hidden_ends'],families=2)
    jobs=[]; zones={}; grids=defaultdict(list)
    for grid in g['grids']:
        for z in grid['zones']: grids[z].append(grid)
    for z in g['zones']:
        key=f'zone-{len(jobs):03d}'; poly=clip(z)
        poly=Polygon(apply(t,poly.exterior.coords),[apply(t,h.coords) for h in poly.interiors]); seq=grids[z['id']]
        expected=None
        if len(seq)==1:
            grid=seq[0]; rad=math.radians(grid['angle_deg']); d=np.array([math.cos(rad),math.sin(rad)]); n=np.array([-d[1],d[0]])
            dg=t[:2,:2]@d; ng=np.array([-dg[1],dg[0]])/np.linalg.norm(dg)
            anchor=apply(t,[n*grid['phase_px']])[0]
            expected=(math.degrees(math.atan2(dg[1],dg[0])),grid['pitch_px']*scale,float(anchor@ng))
        zones[key]=(z,poly,expected,seq)
        jobs.append((key,np.array(poly.exterior.coords),1+(expected[1] if expected else 3.)))
    ends={}
    for row,lines in groups.items():
        pts=np.array([[l['pts'][0],l['pts'][-1]] for l in lines]); axis=np.mean(pts[:,1]-pts[:,0],axis=0)
        if np.linalg.norm(axis)<.1: axis=pts[0,1]-pts[0,0]
        flip=(pts[:,1]-pts[:,0])@axis<0
        mid=pts.mean(1); distances=np.linalg.norm(mid[:,None]-mid[None,:],axis=2); distances[distances<1]=np.inf
        finite=distances.min(1); finite=finite[np.isfinite(finite)]; pitch=float(np.median(finite)) if len(finite) else 9.
        for side in (0,1):
            idx=flip.astype(int)^side; tips=pts[np.arange(len(pts)),idx]
            # Keep long banks in manageable chunks, with the prescribed margin on every chunk.
            spin=np.linalg.svd(tips-tips.mean(0))[2][0]; order=np.argsort(tips@spin)
            for chunk in np.array_split(order,max(1,math.ceil(len(order)/6))):
                key=f'end-{len(jobs):03d}'; ends[key]=[(row,lines[i],int(idx[i])) for i in chunk]
                jobs.append((key,tips[chunk],1+pitch))
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results=dict(zip((j[0] for j in jobs),pool.map(lambda j:run_job(*j,common,boxes),jobs)))
    ledger=[]
    for key,(z,poly,expected,seq) in zones.items():
        result=results[key]; rec=decide(poly,z['color'],expected,result)
        if rec['applied'] and len(seq[0]['zones'])>1:
            rec.update(applied=False,shift_ft=0.,reason='shared grid: independent move would break its phase')
        if rec['applied']:
            for m in nudged:
                if m.get('zone')==z['id']: m['pts']=(np.array(m['pts'])+rec['delta']).tolist()
        ledger.append(dict(id=z['id'],kind=z['kind'],box=key,attempts=result['attempts'],**rec))
    for key,items in ends.items():
        result=results[key]
        for row,line,i in items:
            pts=np.array(line['pts']); trim,reason=line_end(pts[[0,-1]],i,line['color'],result) if len(pts)==2 and line['visibility']=='observed' else (0.,'not a two-point observed B stroke')
            if trim:
                j=0 if i==0 else -1; d=pts[-1-j]-pts[j]
                mapping[line['id']]['pts'][j]=(pts[j]+trim*d/np.linalg.norm(d)).tolist()
            ledger.append(dict(id=line['id'],kind='row_end',row=row,endpoint=i,box=key,attempts=result['attempts'],applied=bool(trim),shift_ft=round(trim,3),reason=reason))
    for filename,ms in [('placed.json',placed),('marks.json',nudged)]:
        save(a.out/filename,dict(marks=ms,white=[m['id'] for m in ms if m['color']=='white']))
    save(a.out/'paint_marks.json',dict(marks=[dict(m,color=palette_color(m['color'])) for m in nudged],
                                      ground_to_photo=load(a.camera)['placement']['ground_to_photo']))
    save(a.out/'nudges.json',ledger)
    table=['| Mark | Kind | Applied | Shift / trim (ft) | Why |','|---|---|---|---:|---|']
    table += [f"| {r['id']} | {r['kind']} | {'yes' if r['applied'] else 'no'} | {r['shift_ft']:.3f} | {r['reason'].replace('|','/')} |" for r in ledger]
    (a.out/'nudges.md').write_text('\n'.join(table)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('geometry','overhead','camera','photo','map','wires','objects','out'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--workers',type=int,default=6)
    main(p.parse_args())
