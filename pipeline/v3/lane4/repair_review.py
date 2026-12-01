"""Private marking review and deterministic branch/photometric controls."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from experiment import OLD, OUT, X, dump, load, save
from markings_repair import restore_markings, warp
from score import sheet


def control(kind, mode):
    rng = np.random.default_rng(311)
    shape = (112,155)
    asphalt = np.uint8(np.clip(104+rng.normal(0,2,(*shape,1)),0,255)).repeat(3,axis=2)
    source = asphalt.copy()
    mask = np.zeros(shape,np.uint8)
    stripe = np.zeros_like(mask)
    H = np.eye(3).tolist()
    blue = kind == 'blue_line'
    color = np.array([178,121,56] if blue else [194,198,202])
    def strip(x,u,y):
        stripe[y-2:y+3,x:u+1] = 255
        source[y-2:y+3,x:u+1] = np.uint8(color+rng.integers(-5,6,(5,u-x+1,1)))
        return {'polygon':[[x,y-2],[u,y-2],[u,y+2],[x,y+2]], 'axis':[[x,y],[u,y]]}
    entry = {'id':kind+'-'+mode, 'kind':kind, 'homography':H}
    if mode in ('pattern','unsupported'):
        entry.update(rule='pattern',strips=[strip(12,137,y) for y in (25,40,55,70)],target_axis=[[20,85],[132,85]])
        if mode=='unsupported': entry['strips'].pop()
        mask[80:92,30:126]=255
    else:
        entry['strips'] = [strip(12,52,55),strip(104,146,55)]
        mask[42:69,53:104] = 255
        if kind in ('hatch','crosswalk'):
            # Supply both ends of the stripe but clip a few perpendicular pixels
            # via the observed outline, so no unsupported cross-outline length is inferred.
            entry['outline']=[[12,54],[146,54],[146,65],[12,65]]
    candidate = source.copy()
    candidate[mask!=0]=asphalt[mask!=0]
    restored, changes, flags = restore_markings(candidate,mask,{'source_image':source,'paint_mask':stripe,'segments':[entry]})
    changed = np.any(restored!=candidate,axis=2)
    assert not np.any(changed & (mask==0))
    if mode=='unsupported' or kind=='symbol':
        assert not changed.any() and flags
    else:
        assert changed.any() and changes
    if kind in ('hatch','crosswalk'):
        assert not changed[:54].any()
    if blue:
        assert np.median(restored[changed,0].astype(float)-restored[changed,2])>80
    return entry['id'], candidate, restored, changes, flags


def preview_hough(source, mask, legacy, blue_label=None):
    # Legacy paint is proposal evidence only. A bright car edge can look like
    # paint, and a native-coordinate Hough line does not certify a rectified stall.
    visible = (legacy!=0)&(mask==0)
    sat=(source[...,0].astype(np.int16)-source[...,2] > 15)&(source[...,1].astype(np.int16)-source[...,2] > 4)
    if blue_label is not None:
        sat &= blue_label
    near = cv.dilate(mask,np.ones((65,65),np.uint8))!=0
    gray=cv.cvtColor(source,cv.COLOR_BGR2GRAY)
    local=gray.astype(np.float32)-cv.GaussianBlur(gray.astype(np.float32),(0,0),4)
    proposals={}
    for name, seed in [('legacy_bright',visible&(local>5)),('blue_tone',sat&(mask==0))]:
        raw=cv.HoughLinesP(np.uint8(seed&near)*255,1,np.pi/360,13,minLineLength=13,maxLineGap=4)
        proposals[name]=[] if raw is None else raw.reshape(-1,4).tolist()[:100]
    return proposals


def lane2_segments(data, labels, envelope, box):
    """Adapt lane-2 visible straight stubs; do not infer geometry from a zone bbox."""
    x,y,_,_ = box
    H = np.asarray(data['homography']) @ np.array([[1,0,x],[0,1,y],[0,0,1]])
    near = cv.dilate(envelope,np.ones((15,15),np.uint8)) != 0
    candidates, flags, matched = [], [], []
    for element in data['elements']:
        ident=element['id']
        label = labels==element['label']
        if not np.any(near & label):
            continue
        matched.append(ident)
        kind = element['type']
        if kind in ('hatch_zone','crosswalk') and not element.get('polygon'):
            flags.append({'id':ident,'reason':'lane 2 supplied visible zone strokes but no closed zone outline'})
            continue
        if kind not in ('stall_line','hatch_zone','crosswalk'):
            flags.append({'id':ident,'reason':'lane 2 symbol, text or other marking excluded'})
            continue
        strips = []
        for pair in element.get('visible_segments',[]):
            p = np.asarray(pair, dtype=float)-[x,y]
            if p.shape!=(2,2) or (p<0).any() or (p[:,0]>=labels.shape[1]).any() or (p[:,1]>=labels.shape[0]).any():
                continue
            d = p[1]-p[0]
            if np.linalg.norm(d)<11:
                continue
            n=4*np.array([-d[1],d[0]])/np.linalg.norm(d)
            poly=[p[0]-n,p[1]-n,p[1]+n,p[0]+n]
            strips.append({'axis':warp(p,H).tolist(),'polygon':np.array(poly).tolist()})
        for a, first in enumerate(strips):
            q=np.asarray(first['axis']); d=q[1]-q[0]; d/=np.linalg.norm(d)
            for b, second in enumerate(strips[a+1:],a+1):
                r=np.asarray(second['axis']); axis=r[1]-r[0]; axis/=np.linalg.norm(axis)
                if abs(d@axis)<.999 or abs((r.mean(0)-q.mean(0)) @ [-d[1],d[0]])>2.5:
                    continue
                lengths=sorted([sorted(q@d),sorted(r@d)])
                if lengths[1][0]-lengths[0][1]<1:
                    continue
                e={'id':f'{ident}:{a}-{b}','kind':('blue_line' if element.get('color')=='blue' else 'stall_line')
                   if kind=='stall_line' else ('hatch' if kind=='hatch_zone' else kind),
                   'homography':H.tolist(),'strips':[first,second],'source_label_mask':label}
                if kind != 'stall_line':
                    e['outline']=(np.asarray(element['polygon'])-[x,y]).tolist()
                candidates.append(e)
    return candidates, flags, matched


def review(bench, dest):
    legacy = load(OLD/'protection/visible-parking-markings.png',True)
    mapfile = X/'lane2/markings_map.json'
    label_file = X/'lane2/markings_label.png'
    lane2 = json.loads(mapfile.read_text()) if mapfile.exists() and label_file.exists() else None
    labels = load(label_file) if lane2 else None
    keep = load(X/'lane2/keep_mask.png',True) if lane2 else None
    changes, flags, cases = [], [], []
    for ident in ('21','36','50','52','pair-27-28','row-26-31'):
        folder = bench/ident
        result = json.loads((folder/'result.json').read_text())
        x,y,u,v = result['bbox']
        source = load(folder/'before.png')
        envelope = load(folder/'envelope.png',True)
        mask = load(folder/'edit.png',True)
        viable = next((m for m,d in result['methods'].items() if d['status']=='generated'),None)
        # Known unprotected corral structure makes the #36 stand-in ineligible.
        candidate = load(folder/f'{viable}.png') if viable and ident!='36' else source.copy()
        proposals = preview_hough(source,envelope,legacy[y:v,x:u])
        local_flags=[{'id':ident,'reason':'no paint restoration without two rectified, source-verified anchors or three confirmed intervals'}]
        if ident=='50':
            local_flags.append({'id':ident,'reason':'pickup overlaps the visible west hatch outline; far-side hatch anchors and a complete bounded continuation are unverified'})
        if ident=='36':
            mask[:]=0
            local_flags.append({'id':ident,'reason':'stand-in misses corral sign, posts and cables; use V1 in repair review'})
        approved, matched = [], []
        if lane2:
            approved, f, matched = lane2_segments(lane2,labels[y:v,x:u],envelope,(x,y,u,v))
            local_flags.extend(f)
        visible = (legacy[y:v,x:u] if labels is None else np.uint8(labels[y:v,x:u]>0)*255) & cv.bitwise_not(envelope)
        # Protect visible source paint from any restoration write.
        forbidden = visible if keep is None else visible | keep[y:v,x:u]
        protected = forbidden != 0
        restored_keep = int(np.count_nonzero(protected & np.any(candidate != source,axis=2)))
        candidate[protected] = source[protected]
        out, drawn, f = restore_markings(candidate, mask, {'source_image':source,'paint_mask':visible,
            'segments':approved if ident!='36' else [],
            'flags':local_flags if not approved or ident=='36' else local_flags[1:],'forbidden':forbidden})
        for detail in drawn:
            detail['source_pixels']=(np.asarray(detail['source_pixels'])+[x,y,x,y]).tolist()
        sheet(dest/f'fraser-{ident}.png',['Frozen source',f'Before markings: {viable or "blocked"}',
                  f'After markings: {len(drawn)} draws'],[source,candidate,out])
        save(dest/f'fraser-{ident}-repaired.png',out)
        changes.extend({'case':ident,**d} for d in drawn)
        flags.extend(f)
        cases.append({'case':ident,'bbox':result['bbox'],'method':viable if ident!='36' else None,
                      'lane2_elements':matched,'protected_pixels_reverted':restored_keep,
                      'proposals_crop_xyxy':proposals,'draws':len(drawn),'flags':len(f)})
    inventory = json.loads((bench/'inputs.json').read_text())
    inventory_dir = Path(inventory['inventory']).parent
    zones = {'blue-accessible':[1660,2500,2150,2810], 'west-hatch':[363,2365,745,2475],
             'east-hatch':[4380,2350,4740,2440]}
    zone_overlaps = {name:[] for name in zones}
    for item in inventory['items']:
        mask = load(inventory_dir/item['mask'], True)
        for name,(x,y,u,v) in zones.items():
            overlap = cv.countNonZero(mask[y:v,x:u])
            if overlap:
                zone_overlaps[name].append({'id':item['id'],'roi_overlap_px':overlap})
    dump(dest/'markings_changes.json',{'frame':[5280,3956],'zone_rois':zones,'zone_bbox_overlaps':zone_overlaps,
        'evidence':str(mapfile) if lane2 else 'interim legacy paint + local Hough / blue-tone proposals (unverified)',
        'cases':cases,'changes':changes,'flags':flags})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bench',type=Path,default=OUT/'benchmark')
    p.add_argument('--controls-only',action='store_true')
    args=p.parse_args()
    cv.setNumThreads(2)
    dest=OUT/'markings'
    dest.mkdir(exist_ok=True)
    tests=[]
    for kind, mode in [('stall_line','two_sided'),('blue_line','two_sided'),('hatch','two_sided'),
                       ('crosswalk','two_sided'),('stall_line','pattern'),('stall_line','unsupported'),('symbol','two_sided')]:
        name,before,after,changes,flags=control(kind,mode)
        sheet(dest/f'control-{name}.png',['Control: before repair','Control: after repair'],[before,after])
        tests.append({'case':name,'changes':changes,'flags':flags})
    dump(dest/'controls.json',tests)
    if not args.controls_only:
        review(args.bench,dest)
