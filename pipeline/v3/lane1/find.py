"""Fraser object proposals: rebuild from the frozen frame and editable lot outline."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SHARED = Path('/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals')
FRAME = (5280,3956)
FROZEN_HASH = '14fce25b15e65571a98cfb8626745eee83a1c5c68a549d8cefab54c318254252'
COLORS = {'remove':(32,40,255), 'keep':(45,224,70), 'protected':(255,150,20), 'unsure':(0,232,255)}
VEHICLES = {'car','truck','van','bus','motor','bicycle','tricycle','awning-tricycle'}
# Manually bound ADE to this property; the adjacent public road, rear lots and roofs
# are outside scope. Coordinates refer to the exact Fraser frame.
SITE = [[0,2084],[270,2095],[2500,2093],[3930,2122],[4295,2105],[4290,1930],
        [4445,1930],[4650,1950],[4700,2110],[5279,2280],[5279,3565],[5010,3580],
        [4680,3670],[3500,3500],[2250,3200],[1390,3020],[0,2510]]
ROOFS = [[[724,2260],[1050,2147],[1790,2250],[1930,2350],[1930,2650],
          [1455,2690],[725,2520]],
         [[3225,2650],[3480,2496],[3975,2585],[4565,2600],[5060,2775],
          [5230,3110],[4785,3350],[3280,3070]]]


def readj(path: Path):
    return json.loads(path.read_text())


def writej(path: Path, obj) -> None:
    tmp = path.with_name('.'+path.name+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2)+'\n')
    tmp.replace(path)


def image(path: Path, mode: int = cv2.IMREAD_COLOR) -> np.ndarray:
    a = cv2.imread(str(path),mode | cv2.IMREAD_IGNORE_ORIENTATION)
    if a is None:
        raise OSError(f'Could not read {path}')
    return a


def save(path: Path, a: np.ndarray) -> None:
    args = [cv2.IMWRITE_JPEG_QUALITY,96] if path.suffix == '.jpg' else [cv2.IMWRITE_PNG_COMPRESSION,1]
    if not cv2.imwrite(str(path),a,args):
        raise OSError(f'Could not write {path}')


def kernel(r: int):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))


def polygon(points):
    a = np.asarray(points, np.int32)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 3 or np.any(a < 0) or np.any(a >= FRAME):
        raise ValueError('Invalid Fraser lot polygon coordinates')
    return a


def lot_support(out: Path, prior: Path):
    lot_file = out/'lot.json'
    paved = np.zeros(FRAME[::-1],np.uint8)
    tiles = sorted((prior/'masks').glob('ade-*.meta.json'))
    for tile in tiles:
        info = readj(tile)
        x,y,r,b = info['box']
        ids = [int(k) for k,v in info['labels'].items()
               if v.lower() in {'road','sidewalk','parking','parking lot'}]
        labels = image(tile.with_name(tile.name.replace('.meta.json','.png')),0)
        paved[y:b,x:r] |= np.isin(labels,ids).astype(np.uint8)
    if not lot_file.exists():
        site = np.zeros_like(paved)
        cv2.fillPoly(site,[polygon(SITE)],1)
        # Closing on the quarter-scale semantic raster bridges cars and tile seams.
        small = cv2.resize(paved,(1320,989),interpolation=cv2.INTER_AREA)
        closed = cv2.morphologyEx(small,cv2.MORPH_CLOSE,kernel(16))
        closed = cv2.dilate(closed,kernel(15))
        proposal = cv2.resize(closed,FRAME,interpolation=cv2.INTER_NEAREST) & site
        contours,_ = cv2.findContours(proposal,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise ValueError('No ADE pavement support in the Fraser lot bounds')
        poly = max(contours,key=cv2.contourArea)
        writej(lot_file,{'schema_version':1,'frame':list(FRAME),
                         'polygon':cv2.approxPolyDP(poly,12,True).reshape(-1,2).tolist(),
                         'holes':ROOFS,'source':'RE-007 ADE road/sidewalk, morphological close and dilation within Fraser site bounds; explicit roof holes'})
    spec = readj(lot_file)
    if spec['frame'] != list(FRAME):
        raise ValueError('Wrong lot coordinate frame')
    support = np.zeros_like(paved)
    cv2.fillPoly(support,[polygon(spec['polygon'])],1)
    for hole in spec.get('holes',[]):
        cv2.fillPoly(support,[polygon(hole)],0)
    return support,paved,len(tiles)


def worker(stage, base, metadata, output, **overrides):
    threads = os.getenv('RE011_THREADS','12')
    env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
               OPENBLAS_NUM_THREADS=threads, YOLO_CONFIG_DIR=str(output.parent/'yolo'),
               HF_HUB_OFFLINE='1', **overrides)
    subprocess.run([sys.executable,str(HERE/'models.py'),stage,str(base),str(metadata),str(output)],
                   env=env, check=True)
    return readj(output)


def area(box):
    x,y,r,b = box
    return max(0,r-x)*max(0,b-y)


def overlap(a,b):
    return area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])


def iou(a,b):
    ov = overlap(a,b)
    return ov/max(1,area(a)+area(b)-ov)


def family(cls):
    if cls in ('car','van','truck','bus'):
        return 'motor vehicle'
    return cls


def in_lot(box, lot):
    x,y,r,b = box
    return area(box)>0 and lot[y+(b-y)*3//4,(x+r)//2] and lot[y:b,x:r].mean() >= .30


def assemble(raw, legacy, lot, known=None):
    dropped = Counter()
    ranked = sorted(raw,key=lambda r:(r['edge']>=14,r['source']=='visdrone',r['conf']),reverse=True)
    winners = []
    for r in ranked:
        box,cls = r['bbox'],r['class']
        if cls not in VEHICLES|{'person'}:
            dropped['unsupported class']+=1
        elif cls in {'truck','van'} and r['conf'] < .60:
            dropped['truck/van below 0.60']+=1
        elif not in_lot(box,lot):
            dropped['outside lot']+=1
        else:
            match = next((w for w in winners if family(w['class'])==family(cls) and
                          (iou(w['bbox'],box) >= .49 or (min(w['edge'],r['edge']) < 14 and
                           overlap(w['bbox'],box)/max(1,min(area(box),area(w['bbox']))) > .77))),None)
            if match is None:
                winners.append({**r,'detectors':[r['source']]})
            else:
                match['detectors'] = sorted(set(match['detectors'])|{r['source']})
                dropped['tile/source duplicate']+=1
    prior = [r for r in legacy if r['decision'] != 'flag']
    edges = sorted(((iou(w['bbox'],r['box']),i,r['number']) for i,w in enumerate(winners) for r in prior),reverse=True)
    used_old,used_new = set(),set()
    for score,i,n in edges:
        if score < .35:
            break
        if i not in used_new and n not in used_old:
            winners[i]['id'] = n
            used_new.add(i)
            used_old.add(n)
    new = []
    known = known or {}
    next_id = max([100,*known.values()])+1
    for r in sorted((r for r in winners if 'id' not in r),key=lambda r:(r['bbox'][1],r['bbox'][0])):
        identity = (r['class'],*r['bbox'])
        if identity not in known:
            known[identity] = next_id
            next_id += 1
        n = known[identity]
        r['id'] = n
        new.append(n)
    # Preserve prior missed, in-lot candidates for review; never count as detector hits.
    for r in prior:
        n,cls = r['number'],r['class']
        if n not in used_old and in_lot(r['box'],lot):
            winners.append({'id':n,'class':cls,'bbox':r['box'],'conf':None,
                            'source':'legacy review only','detectors':[]})
    cohort = {r['number'] for r in prior if r['decision']=='remove'}
    return sorted(winners,key=lambda r:r['id']), {'found':sorted(cohort&used_old),
            'missed':sorted(cohort-used_old),'new':new,'dropped':dict(dropped), 'match_iou_floor':.35}


def pad(box, fraction=.3, minimum=8):
    x,y,r,b = box
    dx,dy = max(minimum,math.ceil((r-x)*fraction)),max(minimum,math.ceil((b-y)*fraction))
    return [max(0,x-dx),max(0,y-dy),min(FRAME[0],r+dx),min(FRAME[1],b+dy)]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def stage_detection(base, out, scratch, lot, legacy, metrics):
    # Detect across a fixed broad vertical band so editing the lot does not invalidate
    # the detector cache or suppress newly included Fraser tiles within the band.
    detect_scope = np.zeros_like(lot)
    detect_scope[1660:3780] = 255
    support_path = scratch/'detect_scope.png'
    save(support_path,detect_scope)
    raw = []
    for kind in ('visdrone','coco'):
        stamp = out/f'{kind}.json'
        if stamp.exists():
            result = readj(stamp)
        else:
            try:
                result = worker(kind,base,support_path,scratch/f'{kind}.json')
            except subprocess.CalledProcessError as exc:
                metrics['blocked'].append(f'{kind} detector worker exited {exc.returncode}')
                continue
            writej(stamp,result)
        raw.extend(result['rows'])
        metrics['models'][kind] = {k:v for k,v in result.items() if k != 'rows'}
    registry_path = out/'new-ids.json'
    known = {tuple(r['key']):r['id'] for r in readj(registry_path)} if registry_path.exists() else {}
    if not known and (out/'detection-preview.json').exists():
        known = {(r['class'],*r['bbox']):r['id'] for r in readj(out/'detection-preview.json') if r['id']>=101}
    rows,comparison = assemble(raw,legacy,lot,known)
    known.update({(r['class'],*r['bbox']):r['id'] for r in rows if r['id']>=101})
    writej(registry_path,[{'key':k,'id':v} for k,v in sorted(known.items(),key=lambda p:p[1])])
    metrics['comparison'] = comparison
    return rows


def check_lock(out, metrics):
    script = HERE.parent/'checks/verify_lock.py'
    lock_dir = out/'verify_lock'
    if not script.is_file():
        metrics['blocked'].append('Lane 0 verify_lock.py unavailable; no check code used')
        return
    lock = SHARED/'v3/fraser/checks.lock.json'
    if not lock.is_file():
        metrics['blocked'].append('Lane 0 checks.lock.json unavailable; no check code used')
        return
    cmd = [sys.executable,'-B',str(script),str(lock),'--out-dir',str(lock_dir)]
    result = subprocess.run(cmd,capture_output=True,text=True)
    metrics['lock'] = {'exit':result.returncode,'stderr':result.stderr,'stdout':result.stdout}
    if result.returncode:
        metrics['blocked'].append('Lane 0 verify_lock failed; no check outputs used')


def piece(mask, support):
    n,labels = cv2.connectedComponents(mask.astype(np.uint8),connectivity=8)
    votes = np.bincount(labels[support!=0],minlength=n)
    votes[0] = 0
    return (labels==votes.argmax()).astype(np.uint8) if votes.max() else np.zeros_like(mask,dtype=np.uint8)


def body_mask(candidates, scores, box, crop):
    x,y,r,b = crop
    x0,y0,x1,y1 = box
    rect = np.zeros((b-y,r-x),np.uint8)
    rect[y0-y:y1-y,x0-x:x1-x] = 1
    seed = cv2.erode(rect,kernel(max(1,round(min(x1-x0,y1-y0)*.10))))
    options = []
    for mask,score in zip(candidates,scores):
        obj = piece(mask,rect)
        inside = int((obj&rect).sum())
        if inside >= .14*rect.sum():
            options.append((float(score)+.25*inside/max(1,obj.sum()),obj))
    picked = max(options,key=lambda p:p[0])[1] if options else rect
    # Fill internal holes without joining separate foreground components.
    contours,_ = cv2.findContours(picked,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(picked,contours,-1,1,cv2.FILLED)
    radius = int(np.clip(round(min(x1-x0,y1-y0)*.08),3,8))
    return cv2.dilate(picked|seed,kernel(radius)),radius,bool(options)


def shadow_mask(rgb, support, body, pavement):
    """Find the dominant direction of connected, low-chroma dark pixels around the body."""
    y,x = np.nonzero(body)
    if not len(y):
        return np.zeros_like(body),None
    size = max(12, int(np.sqrt(len(y))*.65))
    dist = cv2.distanceTransform(1-body,cv2.DIST_L2,5)
    lab = cv2.cvtColor(rgb,cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = (dist>size*.50)&(dist<=size*1.65)&(pavement!=0)&(support!=0)
    if ring.sum()<50:
        return np.zeros_like(body),None
    anchor = np.median(lab[ring],axis=0)
    deficit = anchor[0]-lab[:,:,0]
    dx,dy = np.meshgrid(np.arange(body.shape[1])-x.mean(),np.arange(body.shape[0])-y.mean())
    dark = (dist>0)&(dist<=size)&(support!=0)&(pavement!=0)&(deficit>=max(9,anchor[0]*.09))
    dark &= np.linalg.norm(lab[:,:,1:]-anchor[1:],axis=2) <= 16
    n,labels = cv2.connectedComponents((body|dark).astype(np.uint8),connectivity=8)
    touching = np.unique(labels[body!=0])
    dark &= np.isin(labels,touching[touching!=0])
    if dark.sum()<12:
        return np.zeros_like(body),None
    theta = np.arctan2(dy,dx)
    sectors = np.floor((theta+np.pi)*12/(2*np.pi)).astype(int)%12
    weight = np.bincount(sectors[dark],weights=deficit[dark],minlength=12)
    dominant = int((weight+np.roll(weight,1)+np.roll(weight,-1)).argmax())
    angle = (dominant+.5)*(2*np.pi/12)-np.pi
    dark &= (abs((theta-angle+np.pi)%(2*np.pi)-np.pi) <= np.pi/2) | (dist<=3)
    # Closest-first area limit maintains connectivity; a second pass drops islands.
    capped = np.zeros_like(body)
    coords = np.flatnonzero(dark)
    chosen = coords[np.argsort(dist.flat[coords],kind='stable')[:int(1.2*len(y))]]
    capped.flat[chosen] = 1
    _,labels = cv2.connectedComponents(body|capped,connectivity=8)
    capped &= np.isin(labels,np.unique(labels[body!=0])).astype(np.uint8)
    return capped,round(math.degrees(angle),1)


def prior_mask(prior, old, crop):
    x,y,r,b = crop
    for stem,special in [('sam','object-{id:02}-sam.png'),('inventory','object-{id:02}.png')]:
        p = prior/stem/special.format(id=old['number'])
        if not p.exists():
            continue
        m = image(p,0)
        if m.shape==FRAME[::-1]:
            return (m[y:b,x:r]>0).astype(np.uint8)
        matches = readj(prior/'sam/snapped-inventory.json')
        found = next((j for j in matches if j['number']==old['number']),None)
        if found is None:
            continue
        ox,oy = found['sam_origin']
        xx,yy,rr,bb = max(ox,x),max(oy,y),min(ox+m.shape[1],r),min(oy+m.shape[0],b)
        local = np.zeros((b-y,r-x),np.uint8)
        if xx<rr and yy<bb:
            local[yy-y:bb-y,xx-x:rr-x] = m[yy-oy:bb-oy,xx-ox:rr-ox]>0
        return local
    return None


def make_masks(frame, base, rows, old, prior, lot, paved, out, scratch, metrics):
    out.joinpath('masks').mkdir(exist_ok=True)
    sam_cache = out/'sam-stage.json'
    key = [[r['id'],r['bbox']] for r in rows]
    cached = readj(sam_cache) if sam_cache.exists() else {}
    if (cached.get('inputs')==key and cached.get('lot_sha256') in (None,metrics['lot_sha256']) and
        all((out/r['mask']).exists() for r in cached['objects'])):
        metrics['models']['sam'] = cached['runs']
        metrics['blocked'].extend(x for x in cached.get('blocked',[]) if x.startswith('SAM '))
        for r,saved in zip(rows,cached['objects']):
            r.update(saved)
        return
    asphalt = cv2.dilate(paved,kernel(18))
    receipts,details = [],[]
    variant = os.getenv('RE011_SAM','large')
    for i in range(0,len(rows),20):
        jobs = [{**r,'crop':pad(r['bbox'])} for r in rows[i:i+20]]
        jobspec = scratch/'jobs.json'
        for attempt in (0,1):
            todo = jobs if not attempt else [j for j in jobs if j['id'] not in scores]
            if not todo:
                break
            if not attempt:
                scores = {}
            writej(jobspec,todo)
            try:
                receipt = worker('sam',base,jobspec,scratch/'sam.json',RE011_SAM=variant)
            except subprocess.CalledProcessError as exc:
                metrics['blocked'].append(f'SAM {variant} worker exited {exc.returncode} at batch {i//20+1}')
                if variant == 'large':
                    variant = 'base-plus'
                    continue
                break
            receipts.append(receipt)
            scores.update({r['id']:r['scores'] for r in receipt['rows']})
            if len(receipt['rows']) < len(todo) or any(m['seconds']>60 for m in receipt['rows']):
                variant = 'base-plus'
        for job in jobs:
            n,box,crop = job['id'],job['bbox'],job['crop']
            x,y,r,b = crop
            sam_scores = scores.get(n,[])
            candidates = [image(scratch/f'sam_{n}_{k}.png',0)//255 for k in range(len(sam_scores))]
            source = next((m['variant'] for m in reversed(receipts) if any(t['id']==n for t in m['rows'])), 'box')
            if not candidates and n in old:
                prior_body = prior_mask(prior,old[n],crop)
                if prior_body is not None:
                    candidates,sam_scores,source = [prior_body],[.5],'RE-007 SAM tiny fallback'
            body,radius,accepted = body_mask(candidates,sam_scores,box,crop)
            if not accepted:
                source = 'box'
            expanded = pad(box,.45,16)
            a,c,d,e = expanded
            body_big = np.zeros((e-c,d-a),np.uint8)
            body_big[y-c:b-c,x-a:r-a] = body
            shadow,angle = shadow_mask(frame[c:e,a:d],lot[c:e,a:d],body_big,asphalt[c:e,a:d])
            legacy_shadow = prior/'shadow-proposals'/f'{n}.png'
            if source.startswith('RE-007') and legacy_shadow.exists():
                proposal = (image(legacy_shadow,0)[c:e,a:d]>0).astype(np.uint8)
                coords = np.flatnonzero((proposal|shadow)&(1-body_big)&lot[c:e,a:d]&asphalt[c:e,a:d])
                dist = cv2.distanceTransform(1-body_big,cv2.DIST_L2,5)
                shadow[:] = 0
                shadow.flat[coords[np.argsort(dist.flat[coords],kind='stable')[:int(1.2*body_big.sum())]]] = 1
                _,labels = cv2.connectedComponents(shadow|body_big,connectivity=8)
                shadow &= np.isin(labels,np.unique(labels[body_big!=0])).astype(np.uint8)
            full = np.zeros(FRAME[::-1],np.uint8)
            full[c:e,a:d] = (body_big|shadow)*255
            loc = cv2.boundingRect(full)
            gx,gy,gw,gh = loc
            rel = f'masks/item_{n}.png'
            save(out/rel,full)
            details.append({'mask':rel,'grown_bbox':[gx,gy,gx+gw,gy+gh],
                            'mask_source':source,'body_grow_px':radius,'body_pixels':int(body_big.sum()),
                            'shadow_pixels':int(shadow.sum()),'shadow_direction_deg_image':angle})
    for row,data in zip(rows,details):
        row.update(data)
    metrics['models']['sam'] = receipts
    writej(sam_cache,{'inputs':key,'lot_sha256':metrics['lot_sha256'],'objects':details,
                      'runs':receipts,'blocked':metrics['blocked']})


def touching_clusters(rows, masks):
    parent = {r['id']:r['id'] for r in rows}
    def find(n):
        while parent[n]!=n:
            n = parent[n]
        return n
    for i,a in enumerate(rows):
        x,y,r,b = a['grown_bbox']
        near = cv2.dilate(np.pad(masks[a['id']],1),np.ones((3,3),np.uint8)) != 0
        for other in rows[i+1:]:
            c,d,e,f = other['grown_bbox']
            xx,yy,rr,bb = max(x-1,c),max(y-1,d),min(r+1,e),min(b+1,f)
            if xx>=rr or yy>=bb:
                continue
            if np.any(near[yy-y+1:bb-y+1,xx-x+1:rr-x+1]&masks[other['id']][yy-d:bb-d,xx-c:rr-c]):
                p,q = sorted((find(a['id']),find(other['id'])))
                parent[q] = p
    return {n:find(n) for n in parent}


def marking_labels(out, metrics):
    lane2 = SHARED/'v3/fraser/lane2'
    meta, raster = lane2/'markings_map.json',lane2/'markings_label.png'
    if not meta.is_file() or not raster.is_file():
        metrics['blocked'].append('Lane 2 markings pair absent; use native-crop conservative review, re-read when published')
        return None,{}
    spec = readj(meta)
    if spec.get('frame') != list(FRAME):
        metrics['blocked'].append('Lane 2 markings map frame missing or incompatible')
        return None,{}
    labels = image(raster,cv2.IMREAD_UNCHANGED)
    if labels.shape != FRAME[::-1] or labels.dtype != np.uint8:
        metrics['blocked'].append('Lane 2 marking label raster violates frame/dtype contract')
        return None,{}
    if spec.get('base_sha256', FROZEN_HASH) != FROZEN_HASH:
        metrics['blocked'].append('Lane 2 markings use a different base')
        return None,{}
    entries = spec.get('elements', spec.get('markings', spec.get('items', [])))
    eligible = {}
    for e in entries:
        kind = e.get('kind',e.get('type',e.get('class','')))
        label = e.get('label',e.get('label_id',e.get('id')))
        if isinstance(label,int) and 0<label<256 and any(word in kind.lower() for word in ('symbol','hatch','arrow','chevron','accessible','handicap')):
            eligible[label] = {'type':kind,'polygon':e.get('polygon',[])}
    metrics['markings'] = {'map_sha256':digest(meta),'raster_sha256':digest(raster),
                           'eligible':{k:v['type'] for k,v in eligible.items()}}
    if not eligible:
        metrics['blocked'].append('Lane 2 markings map has no recognized painted symbols or hatched labels')
    return labels,eligible


def infer_rule(r, legacy, frame):
    n = r['id']
    detector_cls = r['class']
    cls = legacy.get('class',detector_cls)
    if any(word in cls.lower() for word in ('truck','van','pickup','person','bus')):
        return 'remove',f'Berj rule: {cls}.'
    x,y,a,b = r['bbox']
    hsv = cv2.cvtColor(frame[y:b,x:a],cv2.COLOR_BGR2HSV)
    H,S,V = cv2.split(hsv)
    strong = (S>105)&(V>48)
    reds = ((H<10)|(H>170))&strong
    yellows = (H>16)&(H<37)&strong
    if legacy.get('color') in {'red','yellow'} or max(reds.mean(),yellows.mean())>.16:
        return 'remove','Berj rule: red or yellow vehicle.'
    if y>=2560:
        return 'remove','Berj rule: foreground vehicle.'
    reason = legacy.get('reason','').lower()
    if 'drive aisle' in reason or 'angled' in reason:
        return 'remove','Berj rule: drive aisle or crooked placement.'
    if not legacy:
        return 'unsure','New detector proposal needs identity/placement review.'
    return 'neutral','Neutral parked vehicle; choose at parking-group level.'


def decisions(rows, frame, out, old, masks, metrics):
    label_raster,eligible_labels = marking_labels(out,metrics)
    obs_path = out/'review/vision-observations.json'
    obs = readj(obs_path) if obs_path.exists() else {'rows':[],'receipts':[]}
    observations = {r['id']:r for r in obs['rows']}
    # COCO has no shopping-cart class; reuse lane 2 YOLO11m-seg bench/hydrant
    # proposals as evidence only. A bench lead cannot mint a removable cart.
    coco_path = SHARED/'v3/fraser/lane2/evidence/coco_candidates.json'
    coco_fixed = readj(coco_path) if coco_path.exists() else []
    metrics['coco_fixed_second_opinion'] = {'source_sha256':digest(coco_path) if coco_fixed else None,
        'classes':dict(Counter(r['class'] for r in coco_fixed)),'linked':[]}
    clusters = touching_clusters(rows,masks)
    grouped = defaultdict(list)
    for r in rows:
        n = r['id']
        legacy = old.get(n,{})
        r['cluster'] = r['cluster_id'] = clusters[n]
        r['parking_group'] = legacy.get('group',f'new {n}')
        raw,reason = infer_rule(r,legacy,frame)
        r['rule'] = {'decision':raw,'reason':reason}
        grouped[r['parking_group']].append(r)
    # Select whole tidy storefront groups until we approach half the neutral cohort.
    neutral = [r for r in rows if r['rule']['decision']=='neutral']
    choices = sorted(grouped.values(),key=lambda rs:(
        -sum(old.get(r['id'],{}).get('decision')=='keep' for r in rs),
        min(r['bbox'][1] for r in rs),rs[0]['id']))
    target,kept = math.ceil(len(neutral)/2),0
    for group in choices:
        all_neutral = all(r['rule']['decision']=='neutral' for r in group)
        mandatory = any(r['rule']['decision']=='remove' for r in group)
        retain = all_neutral and kept < target
        if retain:
            kept += len(group)
        for r in group:
            disposition = r['rule']['decision']
            reason = r['rule']['reason']
            if disposition == 'neutral':
                disposition = 'keep' if retain else 'remove'
                reason = ('Retain tidy neutral group.' if retain else 'Remove whole lower-priority neutral group.')
            n = r['id']
            v = observations.get(n)
            if v and v['bbox'] == r['bbox']:
                r['vision'] = v
                if v['decision'] in {'protected','unsure'} or disposition not in {'remove','keep'}:
                    disposition,reason = v['decision'],v['reason']
                elif v['decision']=='remove' and r['rule']['decision']=='neutral' and not retain:
                    disposition,reason = 'remove',v['reason']
                elif mandatory and r['rule']['decision']=='neutral':
                    disposition,reason = 'remove','Remove whole group containing a removal-rule vehicle.'
            elif r['source']=='legacy review only' or n>=101:
                disposition,reason = 'unsure','No current vision adjudication for this proposal.'
            if n==74:
                disposition,reason = 'protected','Red SUV is visibly crossed by a utility pole and several wires; hold for exact separation.'
            if n==36:
                disposition,reason = 'protected','Corral posts, signs and diagonal cables visibly cross the mask; hold for exact separation.'
            leads = [c for c in coco_fixed if c['class'] in {'bench','fire hydrant'} and iou(c['box'],r['bbox'])>=.20]
            if leads:
                best = max(leads,key=lambda c:c['confidence'])
                r['coco_fixed_lead'] = best
                metrics['coco_fixed_second_opinion']['linked'].append(n)
                if best['class']=='fire hydrant' and best['confidence']>=.35 and disposition=='remove':
                    disposition,reason = 'unsure','COCO hydrant alternative; retain pending identity confirmation.'
            if v and v['bbox']==r['bbox'] and v['decision']=='remove':
                r['visual_class'] = v['class']
            if r['mask_source']=='box' and disposition=='remove':
                disposition,reason = 'unsure','No valid instance outline; box-only proposal cannot drive removal.'
            x,y,a,b = r['grown_bbox']
            if eligible_labels:
                region = label_raster[y:b,x:a]
                hits = Counter()
                for key,mark in eligible_labels.items():
                    named = (region==key).astype(np.uint8)
                    if mark['polygon']:
                        # A bounded hatched zone still occupies its annotated interior
                        # when the visible paint label stops at an occluding body.
                        points = [np.asarray(poly,np.int32)-[x,y] for poly in mark['polygon'] if len(poly)>=3]
                        if points:
                            cv2.fillPoly(named,[p.astype(np.int32) for p in points],1)
                    hits[mark['type']] += int(np.count_nonzero(masks[n]&named))
                hits = {name:count for name,count in hits.items() if count>=4}
                if hits:
                    r['marking_overlap_pixels'] = hits
                    disposition,reason = 'protected','Grown envelope intersects lane 2 '+', '.join(sorted(hits))+'.'
            r.update(disposition=disposition,reason=reason)
    # Parking groups and contact clusters both forbid mixed removal. Apply to a fixed point
    # so a protection propagated through one group can shield a neighboring cluster.
    by_cluster = defaultdict(list)
    for r in rows:
        by_cluster[r['cluster_id']].append(r)
    neighbors = [('parking group',g) for g in grouped.values()]+[('touching cluster',g) for g in by_cluster.values()]
    change = True
    while change:
        change = False
        for name,rs in neighbors:
            blockers = [r for r in rs if r['disposition']!='remove']
            for r in rs:
                if blockers and r['disposition']=='remove':
                    r['disposition'] = 'unsure' if any(q['disposition'] in {'protected','unsure'} for q in blockers) else 'keep'
                    r['reason'] = f"Preserve whole {name}: linked to #{blockers[0]['id']}."
                    change = True
    for r in rows:
        r['decision'] = r['disposition'] if r['disposition'] in {'remove','keep'} else 'flag'
    metrics['vision'] = {'attempts':len(obs['receipts']),'accepted':sum(x['accepted'] for x in obs['receipts']),
                         'matched_observations':sum('vision' in r for r in rows),
                         'seconds':[x['seconds'] for x in obs['receipts']]}
    metrics['dispositions'] = dict(Counter(r['disposition'] for r in rows))
    metrics['clusters'] = {k:[r['id'] for r in v] for k,v in by_cluster.items()}
    metrics['python_neutral_cohort'] = {'items':len(neutral),'initial_keep':kept,
        'final_keep':sum(r['disposition']=='keep' for r in neutral)}


def draw_overlay(frame, out, rows, masks, metrics):
    annotated = frame.copy()
    for r in rows:
        x,y,a,b = r['grown_bbox']
        mask = masks[r['id']]
        color = COLORS[r['disposition']]
        roi = annotated[y:b,x:a]
        tint = cv2.addWeighted(roi,.65,np.full_like(roi,color),.35,0)
        roi[mask] = tint[mask]
        contour,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(roi,contour,-1,color,2)
    def number(mat, r, x=0, y=0):
        a,b = r['bbox'][:2]
        color = COLORS[r['disposition']]
        xy = (a-x,max(19,b-y-3))
        text = '#'+str(r['id'])
        cv2.putText(mat,text,xy,cv2.FONT_HERSHEY_SIMPLEX,.65,(20,20,20),5,cv2.LINE_AA)
        cv2.putText(mat,text,xy,cv2.FONT_HERSHEY_SIMPLEX,.65,color,2,cv2.LINE_AA)
    wide = annotated.copy()
    for r in rows:
        number(wide,r)
    for i,(name,color) in enumerate(COLORS.items()):
        cv2.putText(wide,name.upper(),(40+320*i,65),cv2.FONT_HERSHEY_SIMPLEX,1.5,color,4,cv2.LINE_AA)
    save(out/'overlay.jpg',wide)
    del wide
    mkdir = out/'review'/'native'
    mkdir.mkdir(parents=True,exist_ok=True)
    by_id = {r['id']:r for r in rows}
    metrics['native_crops'] = []
    for ids in [(21,),(36,),(50,),(27,28),(40,),(53,),(59,),(65,),(74,),(108,)]:
        if not all(i in by_id for i in ids):
            continue
        rs = [by_id[i] for i in ids]
        x,y,a,b = pad([min(r['grown_bbox'][0] for r in rs),min(r['grown_bbox'][1] for r in rs),
                       max(r['grown_bbox'][2] for r in rs),max(r['grown_bbox'][3] for r in rs)],.2,32)
        sub = annotated[y:b,x:a].copy()
        for r in rs:
            number(sub,r,x,y)
        name = 'items_'+'-'.join(map(str,ids))
        save(mkdir/f'{name}.png',sub)
        save(mkdir/f'{name}_source.png',frame[y:b,x:a])
        metrics['native_crops'].append({'ids':list(ids),'bbox':[x,y,a,b],'overlay':f'review/native/{name}.png',
                                       'source':f'review/native/{name}_source.png'})


def run(base_path, out_dir):
    """Return the published inventory object; reuse raw detections, reread lot and review inputs."""
    base, out = Path(base_path).resolve(),Path(out_dir).resolve()
    if digest(base) != FROZEN_HASH:
        raise ValueError('RE-011 needs the exact frozen Fraser V1 PNG')
    out.mkdir(parents=True,exist_ok=True)
    return build(base,out)


def build(base,out,prep_only=False):
    started = time.monotonic()
    metrics = {'schema_version':1,'frame':list(FRAME),'source_sha256':FROZEN_HASH,'models':{},'blocked':[]}
    check_lock(out,metrics)
    prior = SHARED/'RE-007'
    legacy = readj(prior/'gated-inventory.json')
    frame = image(base)
    cv2.setNumThreads(int(os.getenv('RE011_THREADS','12')))
    lot,paved,n = lot_support(out,prior)
    metrics.update(ade_tiles=n,lot_pixels=int(lot.sum()),lot_sha256=digest(out/'lot.json'))
    lot_view = frame.copy()
    cv2.addWeighted(frame,.74,np.full_like(frame,(45,235,180)),.26,0,dst=lot_view)
    lot_view[lot==0] = frame[lot==0]
    save(out/'lot-overlay.png',cv2.resize(lot_view,(2640,1978),interpolation=cv2.INTER_AREA))
    del lot_view
    with tempfile.TemporaryDirectory(prefix='re011-',dir=os.environ.get('RE011_SCRATCH','/tmp/opencode')) as tmp:
        scratch = Path(tmp)
        rows = stage_detection(base,out,scratch,lot,legacy,metrics)
        writej(out/'detection-preview.json',rows)
        writej(out/'metrics.json',metrics)
        old = {r['number']:r for r in legacy}
        make_masks(frame,base,rows,old,prior,lot,paved,out,scratch,metrics)
    if prep_only:
        writej(out/'metrics.json',metrics)
        return rows
    masks = {}
    for row in rows:
        x,y,r,b = row['grown_bbox']
        masks[row['id']] = image(out/row['mask'],0)[y:b,x:r] > 0
    decisions(rows,frame,out,old,masks,metrics)
    draw_overlay(frame,out,rows,masks,metrics)
    metrics['mask_sources'] = dict(Counter(r['mask_source'] for r in rows))
    metrics['item_count'] = len(rows)
    metrics['seconds'] = time.monotonic()-started
    inventory = {'schema_version':1,'frame':list(FRAME),'source_sha256':FROZEN_HASH,
                 'lot_sha256':metrics['lot_sha256'],'items':rows,
                 'review_only':True,'markings':metrics.get('markings')}
    writej(out/'metrics.json',metrics)
    writej(out/'inventory.json',inventory)
    return inventory


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    a = p.parse_args()
    run(a.base,a.out)
