"""Build the private Fraser round-3 review package from frozen V1. No compositing."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json

import cv2 as cv
import numpy as np

from .geometry.rectify import calibrate, estimate_sun, transform
from .skeleton.fit import fit_scene


def load(p):
    return json.loads(p.read_text())


def dump(p, value):
    p.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def image(p, mode=cv.IMREAD_COLOR):
    im = cv.imread(str(p),mode)
    if im is None:
        raise ValueError(f'Missing image: {p}')
    return im


def save(p, im):
    if not cv.imwrite(str(p),im,[cv.IMWRITE_JPEG_QUALITY,94]):
        raise IOError(p)


def line(im, a, b, color, w=3, dash=False):
    a,b = np.asarray(a),np.asarray(b)
    length = np.linalg.norm(b-a)
    if not length:
        return
    intervals = [(0,length)] if not dash else [(x,min(x+8,length)) for x in np.arange(0,length,14)]
    for s,e in intervals:
        p,q = (tuple(np.rint(a+(b-a)*(u/length)).astype(int)) for u in (s,e))
        cv.line(im,p,q,(24,24,24),w+3,cv.LINE_AA)
        cv.line(im,p,q,color,w,cv.LINE_AA)


def text(im, label, xy, color=(255,255,255), scale=1.1):
    xy = tuple(map(int,xy))
    cv.putText(im,label,xy,cv.FONT_HERSHEY_SIMPLEX,scale,(16,16,16),6,cv.LINE_AA)
    cv.putText(im,label,xy,cv.FONT_HERSHEY_SIMPLEX,scale,color,2,cv.LINE_AA)


def legend(im, title, notes):
    cv.rectangle(im,(60,65),(2100,155+65*len(notes)),(32,32,32),-1)
    text(im,title,(100,141),scale=1.65)
    for i,(label,color) in enumerate(notes):
        text(im,label,(105,211+65*i),color,1.22)


def geometry_view(base, H, geom, support, lot):
    im = base.copy()
    inv = np.linalg.inv(H)
    size = geom['size_wh']
    grid = np.zeros(tuple(size[::-1]),np.uint8)
    for x in range(0,size[0],65):
        cv.line(grid,(x,0),(x,size[1]-1),255,1)
    for y in range(0,size[1],65):
        cv.line(grid,(0,y),(size[0]-1,y),255,1)
    grid = cv.warpPerspective(grid,inv,(im.shape[1],im.shape[0]))
    at = (grid>100)&(support>0)
    im[at] = (.47*im[at]+.53*np.array([230,215,82])).astype(np.uint8)
    for ring in [lot['polygon'],*lot['holes']]:
        cv.polylines(im,[np.asarray(ring,np.int32)],True,(230,215,82),3,cv.LINE_AA)
    sun = geom['sun']
    if 'shadow_unit_vector' in sun:
        v = np.asarray(sun['shadow_unit_vector'])
        for xy in [[2350,2650],[2940,2510],[3550,2440],[4600,2450],[580,2510],[3080,3030]]:
            a = transform(xy,H)
            p,q = transform([a,a+60*v],inv).round().astype(int)
            cv.arrowedLine(im,tuple(p),tuple(q),(28,28,28),13,cv.LINE_AA,tipLength=.23)
            cv.arrowedLine(im,tuple(p),tuple(q),(50,215,255),7,cv.LINE_AA,tipLength=.23)
    for s in sun['samples']:
        if s['use']:
            cv.arrowedLine(im,tuple(s['foot']),tuple(s['tip']),(95,255,90),6,cv.LINE_AA,tipLength=.23)
    legend(im,'FRASER / 3A  |  LOT GEOMETRY',[
        ('Cyan: approximate rectified ground grid and lot limits',(230,215,82)),
        ('Gold: fitted cast-shadow direction (sun is opposite)',(50,215,255)),
        ('Green: visible fixed-object shadow samples; no survey scale',(95,255,90))])
    return im


def grade_items(base, items, masks, union, fixed, paint, lot, skeleton, geometry, spec, prior):
    cfg = spec['decisions']
    predictions = np.zeros_like(fixed)
    hatching = np.zeros_like(fixed)
    for part in skeleton['predicted']+skeleton['observed']:
        dest = predictions if part['confidence']!='observed' else hatching if part['kind']=='hatch' else None
        if dest is not None:
            a,b = np.rint(part['image_xy']).astype(int)
            cv.line(dest,tuple(a),tuple(b),255,4)
    gray = cv.cvtColor(base,cv.COLOR_BGR2GRAY)
    H,inv = (np.asarray(geometry[k]) for k in ('image_to_ground','ground_to_image'))
    sun = geometry['sun']
    decisions = []
    for item in items:
        idx = item['id']
        mask = masks[idx]
        x,y,w,h = cv.boundingRect(mask)
        x,y,w,h = (x,y,w,h) if w and h else (*item['box'][:2],item['box'][2]-item['box'][0],item['box'][3]-item['box'][1])
        pad = max(12,round(h*.4))
        l,t,r,b = max(0,x-pad),max(0,y-pad),min(base.shape[1],x+w+pad),min(base.shape[0],y+h+pad)
        roi = np.s_[t:b,l:r]
        body = mask[roi] > 0
        neighborhood = cv.dilate(body.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*pad+1,2*pad+1)))>0
        near = neighborhood & ~body
        overlaps = int(np.count_nonzero(neighborhood & (fixed[roi]>0)))
        cross = int(np.count_nonzero(body & (fixed[roi]>0)))
        line_px = int(np.count_nonzero(neighborhood & ((paint[roi]>0)|(predictions[roi]>0))))
        hatch_px = int(np.count_nonzero(neighborhood & (hatching[roi]>0)))
        curb = int(np.count_nonzero(neighborhood & (lot[roi]==0)))
        neighbors = [j for j,m in masks.items() if j!=idx and np.count_nonzero(neighborhood & (m[roi]>0))>=12]
        asphalt = near & (lot[roi]>0)&(union[roi]==0)&(paint[roi]==0)&(fixed[roi]==0)
        levels = gray[roi][asphalt]
        ref = np.percentile(levels,65) if len(levels) else 140
        # Same-depth candidate rectangles, sampled on both sides; only a donor screen.
        donors = 0
        for shift in (-2,-1,1,2):
            xx = x+shift*(w+pad)
            if xx<0 or xx+w>base.shape[1]:
                continue
            q = np.s_[y:y+h,xx:xx+w]
            clean = (lot[q]>0)&(union[q]==0)&(fixed[q]==0)&(paint[q]==0)
            values = gray[q][clean]
            if (clean.mean()>=.90 and abs(np.median(values)-ref)<19 and np.ptp(np.percentile(values,[10,90]))<30):
                donors += 1
        shadow_trace = None
        if sun.get('shadow_unit_vector'):
            start = np.array([x+w/2,y+h])
            gp = transform(start,H)
            # Screen, not a measured object height: box height includes footprint and pitch.
            local_scale = np.linalg.norm(transform([start,start+[0,-max(1,h/2)]],H)[1]-gp)
            end = gp + np.asarray(sun['shadow_unit_vector'])*local_scale*sun['shadow_length_per_unit_height']
            shadow_trace = np.round(transform([gp,end],inv),1).tolist()
        category = ('service/commercial vehicle' if idx in cfg['commercial'] else 'person' if item['class']=='person' else
                    'other' if idx in (106,107) else 'customer car')
        policy = cfg['policy_move'].get(str(idx))
        required = category in {'service/commercial vehicle','person','cart','litter'} or idx==74
        review = cfg['hard'].get(str(idx))
        shadow_probe_px = float(np.linalg.norm(np.diff(shadow_trace,axis=0))) if shadow_trace else None
        strong_shadow = (item.get('shadow_px',0)>max(100,item['body_px']*.10) or
                         (shadow_probe_px is not None and shadow_probe_px>max(16,w*.23) and donors==0))
        complexity = []
        if cross or overlaps>max(90,np.count_nonzero(body)*.025): complexity.append('fixed features nearby')
        if line_px>30 or hatch_px>25: complexity.append('paint near or below body')
        if curb>max(20,np.count_nonzero(body)*.06): complexity.append('lot or building edge')
        if donors==0: complexity.append('no same-depth asphalt donor passed screen')
        if neighbors: complexity.append('nearby or overlapping detections')
        if strong_shadow: complexity.append('substantial round-2 shadow support')
        grade = 'hard' if review or len(complexity)>=4 else 'medium' if complexity else 'easy'
        if required or (policy and grade=='easy'):
            decision = 'remove'
        elif policy and grade=='medium':
            decision = 'remove_if_passes_check'
        else:
            decision = 'keep'
        action = ('keep despite policy concern: '+policy if policy and decision=='keep' else (policy or f'{category} is must-go')) if required or policy else ('permanent fixture' if idx==106 else
                   'duplicate detection, handle with #51' if idx==107 else 'retain tidy parked customer vehicle')
        difficulty = review or (', '.join(complexity) if complexity else 'open asphalt and local donor')
        decisions.append(dict(id=idx, source_class=item['class'], category=category, grade=grade, decision=decision,
                              must_go=required, flagged=required and grade=='hard', reason=f'{action}; {difficulty}.',
                              input_box_xyxy=item['box'], mask=item['body'], evidence=dict(fixture_near_px=overlaps,
                              fixture_body_px=cross, paint_near_px=line_px, hatch_near_px=hatch_px,
                              out_of_lot_near_px=curb, nearby_ids=neighbors, candidate_donors=donors,
                              round2_shadow_px=item.get('shadow_px'), shadow_probe_image_xy=shadow_trace,
                              shadow_probe_px=shadow_probe_px,
                              run02_issue=prior.get(str(idx),{}).get('reason'))))
    return decisions


def decisions_view(base, decisions, masks):
    im = base.copy()
    colors = {'easy':(79,255,96),'medium':(50,235,255),'hard':(82,86,255)}
    for row in decisions:
        idx = row['id']
        style = row['decision']
        color = colors[row['grade']]
        contours,_ = cv.findContours(masks[idx],cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv.contourArea(c)<12:
                continue
            if style=='remove':
                cv.polylines(im,[c],True,(20,20,20),8,cv.LINE_AA)
                cv.polylines(im,[c],True,color,4,cv.LINE_AA)
            else:
                pts = c[:,0]
                length = np.linalg.norm(np.diff(np.vstack([pts,pts[0]]),axis=0),axis=1)
                ends = np.r_[0,np.cumsum(length)]
                if ends[-1]==0:
                    continue
                closed = np.vstack((pts,pts[0]))
                step,on = (22,13) if style=='keep' else (12,4)
                for a in range(0,int(ends[-1]),step):
                    positions = np.linspace(a,min(a+on,ends[-1]),max(2,on//2))
                    segment = np.column_stack([np.interp(positions,ends,closed[:,i]) for i in (0,1)]).round().astype('int32')
                    cv.polylines(im,[segment],False,(20,20,20),8,cv.LINE_AA)
                    cv.polylines(im,[segment],False,color,4,cv.LINE_AA)
    boxes = []
    for row in decisions:
        idx = row['id']
        label = str(idx)+('!' if row['flagged'] else '?' if row['decision']=='remove_if_passes_check' else '')
        x,y,w,h = cv.boundingRect(masks[idx])
        wtext = cv.getTextSize(label,cv.FONT_HERSHEY_SIMPLEX,.92,2)[0][0]+10
        # Greedy non-colliding label placement with a leader for displaced labels.
        best = None
        for dx,dy in [(0,-9),(25,-9),(-40,-10),(0,-46),(w+4,10),(0,h+31),(-75,-40),(36,-62),(0,-78),(w+65,-32),(-100,8),(0,h+66)]:
            a,b = max(5,min(im.shape[1]-wtext-5,x+dx)),y+dy
            bb = (a-3,b-28,a+wtext,b+5)
            collision = sum(max(0,min(bb[2],q[2])-max(bb[0],q[0]))*max(0,min(bb[3],q[3])-max(bb[1],q[1])) for q in boxes)
            if best is None or collision<best[0]: best = collision,bb,a,b
            if collision==0: break
        _,bb,a,b = best
        boxes.append(bb)
        if abs(a-x)+abs(b-y)>23: line(im,[x+w/2,y+h/2],[a,b],colors[row['grade']],2)
        text(im,label,(a,b),colors[row['grade']],.92)
    legend(im,'FRASER / 3A  |  KEEP / REMOVE REVIEW',[
        ('Green: easy   |   Yellow: medium   |   Red: hard',(255,255,255)),
        ('Solid: remove   |   Dashed: keep   |   Dotted ?: conditional',(255,255,255)),
        ('!  Hard must-go: manual reconstruction review required',(82,86,255))])
    return im


def summary(out, rows, edge):
    def table(key):
        c = Counter((r[key],r['decision']) for r in rows)
        return '| Group | Remove | Conditional | Keep | Total |\n|---|---:|---:|---:|---:|\n'+'\n'.join(
            f"| {k} | {c[k,'remove']} | {c[k,'remove_if_passes_check']} | {c[k,'keep']} | {sum(v for (g,_),v in c.items() if g==k)} |"
            for k in sorted({r[key] for r in rows}))
    pending = ', '.join(f"#{r['id']}" for r in rows if r['decision']=='remove_if_passes_check') or 'None'
    flags = ', '.join(f"#{r['id']} {r['source_class']}" for r in rows if r['flagged']) or 'None'
    (out/'decisions.md').write_text('# Fraser round 3a — Berj review\n\n'
        'Keep orderly customer rows. Must-go targets still require a clean background reconstruction. '
        'Change `decision` on any ID in `decisions.json`; conditional targets need a clean fill before removal.\n\n'
        '## By category\n'+table('category')+'\n\n## By difficulty\n'+table('grade')+
        '\n\n**Conditional:** '+pending+'\n\n**Hard must-go:** '+flags+'\n\n**Edge audit:** '+' '.join(edge)+'\n')


def run(base_path, exchange):
    cv.setNumThreads(4)
    with base_path.open('rb') as f:
        sha = hashlib.file_digest(f,'sha256').hexdigest()
    if sha!='14fce25b15e65571a98cfb8626745eee83a1c5c68a549d8cefab54c318254252':
        raise ValueError('Unexpected frozen V1 hash')
    out,r2,lane1 = exchange/'round3', exchange/'round2', exchange/'round2/lane1'
    spec,lot = load(out/'review_anchors.json'),load(lane1/'lot.json')
    base = image(base_path)
    items = load(lane1/'items.json')
    support = np.zeros(base.shape[:2],np.uint8)
    cv.fillPoly(support,[np.asarray(lot['polygon'],np.int32)],255)
    for hole in lot['holes']:
        cv.fillPoly(support,[np.asarray(hole,np.int32)],0)
    fixed,paint = (image(r2/p,cv.IMREAD_GRAYSCALE) for p in ('keep.png','paint.png'))
    union = np.zeros_like(support)
    masks = {}
    for row in items:
        m = image(lane1/row['body'],cv.IMREAD_GRAYSCALE)
        masks[row['id']] = m
        cv.bitwise_or(union,m,dst=union)
    # Preserve human overrides across replays; source-policy proposal kept separately.
    edited = {}
    if (out/'decisions.json').exists():
        old = load(out/'decisions.json')
        edited = {r['id']:r['decision'] for r in old['items'] if r['decision']!=r.get('proposed_decision',r['decision'])}
    geo,H,K,down = calibrate(spec,lot)
    geo.update(base_sha256=sha,lot=lot,sun=estimate_sun(spec,H,K,down,geo['ground_px_per_camera_height']))
    dump(out/'geometry.json',geo)
    save(out/'overlay_geometry.jpg',geometry_view(base,H,geo,support,lot))
    skel,ground = fit_scene(base,union,fixed,support,paint,load(exchange/'lane2/paint_traces.json'),spec,H,geo['size_wh'])
    visible_lot = cv.warpPerspective(support,H,tuple(geo['size_wh']),flags=cv.INTER_NEAREST)>0
    ground[~visible_lot] = 24
    save(out/'lot_topdown.jpg',ground)
    skel.update(base_sha256=sha, geometry='geometry.json')
    dump(out/'skeleton.json',skel)
    view = base.copy()
    shade = {'white':(255,250,228),'yellow':(73,251,255),'blue':(255,174,58),'strong':(112,255,80),'medium':(255,100,215)}
    for part in skel['observed']+skel['predicted']:
        k = part['confidence']
        line(view,*part['image_xy'],shade[part['paint_color'] if k=='observed' else k],4,k!='observed')
    legend(view,'FRASER / 3A  |  PARKING PAINT',[
        ('Solid: source-supported white / yellow / blue paint',(255,255,255)),
        ('Dashed green: visible tip(s)   |   Dashed magenta: row pattern',(112,255,80)),
        ('No dashed paint = no supported prediction; #65 hatch gap left open',(255,100,215))])
    text(view,'#65: hatch gap unresolved',(2370,3110),(255,100,215),1.2)
    save(out/'overlay_skeleton.jpg',view)
    rows = grade_items(base,items,masks,union,fixed,paint,support,skel,geo,spec,load(exchange/'run-02/review_notes.json'))
    for r in rows:
        r['proposed_decision'] = r['decision']
        if r['id'] in edited:
            r['decision'] = edited[r['id']]
            r['flagged'] = r['grade']=='hard' and r['decision']!='keep'
    dump(out/'decisions.json',dict(base_sha256=sha,items=rows,edge_audit=spec['decisions']['edge_audit'],new_objects=[]))
    summary(out,rows,spec['decisions']['edge_audit'])
    save(out/'overlay_decisions.jpg',decisions_view(base,rows,masks))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',type=Path,required=True)
    ap.add_argument('--exchange',type=Path,required=True)
    args = ap.parse_args()
    run(args.base,args.exchange)
