"""Capture, read, register, and render whole markings for one supplied photo."""
import os

import cv2 as cv
import numpy as np

from ..lotmodel.camera import project
from . import compare_pattern, landmarks, pattern, reference, templates
from .layout import evidence, ridge
from .photo import decode, dump, save
from .registration import camera_metadata, grid
from .render import raster, render_lines
from .template_fit import fit_instance


def capture(photo, cfg):
    cdp = os.environ.get('LINES_CHROME_CDP')
    center = reference.location(photo.original,cfg.get('center'),cfg.get('address'),cdp)
    size = tuple(map(float,cfg.get('footprint_ft',(300,300))))
    if len(size)!=2 or any(not 0<s<=1800 for s in size):
        raise ValueError('Invalid overhead footprint_ft')
    candidates = []
    if cfg.get('county_directory'):
        candidates.append(('county',lambda:reference.county(cfg['county_directory'],*center,*size),()))
    if cdp:
        from playwright.sync_api import Error
        candidates.append(('google',lambda:reference.google(cdp,*center,*size,cfg.get('zoom',21)),(Error,)))
    attempts = []
    for source,read,errors in candidates:
        try:
            ref = read()
        except (OSError,ValueError,KeyError,*errors) as exc:
            attempts.append(dict(source=source,error=str(exc)))
            continue
        dump(photo.out/'capture.json',dict(center=center,selected=ref.info,failed=attempts,
             frame=dict(origin=ref.origin,size=ref.image.shape[1::-1]),pixel_retention='in memory; temporary ephemeral judge cards'))
        return ref,center
    dump(photo.out/'capture.json',dict(center=center,selected=None,failed=attempts))
    raise RuntimeError(f'No usable overhead source: {attempts}; configure county or managed Chrome')


def box_for(paths, shape, margin):
    q = np.concatenate(list(paths))
    if not np.isfinite(q).all(): return None
    lo = np.maximum(0,np.floor(q.min(axis=0)-margin)).astype(int)
    hi = np.minimum(shape[:2][::-1],np.ceil(q.max(axis=0)+margin)).astype(int)
    return (*lo,*hi) if (hi-lo>=16).all() else None


def run(photo, workers, limit):
    import json
    cfg = json.loads(photo.reference.read_text())
    ref,center = capture(photo,cfg)
    review = cfg.get('template_job',{})
    src,_,lot,keep = photo.load()
    allowed = lot&~keep
    ref_inv = np.linalg.inv(ref.to_feet)
    if 'center' in review and review['center']!=list(center):
        raise ValueError('Metric observations are bound to another property center')
    if 'rows_ft' in review:
        inventory = remeasure_rows(ref,review['rows_ft'])
    else:
        inventory = pattern.analyze(ref)
    items = templates.instantiate(inventory,review.get('extras',[]))
    source = {r['id']:r for r in inventory['rows']}
    aerial_ink = None
    for t in items:
        if t['id'] in source:
            r = source[t['id']]
            t['overhead_boundary_support'] = r['boundary_support']
            if sum(s>=.58 for s in r['boundary_support'])<2:
                t['hold_reason'] = 'fewer than two overhead boundaries re-observed on this capture'
        elif t['type']=='single_line':
            if aerial_ink is None: aerial_ink = evidence(ref.image)
            p = project(ref_inv,t['settings']['endpoints_ft'])
            q,s,_,span = ridge(p,aerial_ink[t['color']],np.full(ref.image.shape[:2],255,np.uint8),
                                min(28,round(5/ref.ft)),5)
            t['overhead_support'] = s
            if s>=.60 and span[1]-span[0]>=.7:
                t['settings']['endpoints_ft'] = project(ref.to_feet,q).tolist()
            else:
                t.setdefault('hold_reason','continuous divider not verified in refreshed capture')
        elif not t.get('observed_overhead'):
            t.setdefault('hold_reason','typed overhead proposal lacks measured settings')
    md = camera_metadata(photo.original)
    if 'camera_ground_to_photo' in review:
        prior = np.array(review['camera_ground_to_photo'])
    else:
        from .layout import photo_registration
        local,_,_,_ = photo_registration(photo,src,allowed,[])
        lat,lon = center
        scale = grid(20,lat,lon)[2]*256*2**20/360
        de = ((md['lon'] if md['lon'] is not None else lon)-lon)*scale
        dn = ((md['lat'] if md['lat'] is not None else lat)-lat)*scale/max(.001,np.cos(np.radians(lat)))
        prior = np.linalg.inv(np.array([[1,0,de],[0,1,dn],[0,0,1]])@local)
    search = np.asarray(review.get('search_ground_to_photo',prior))
    ink = evidence(src)
    valid = (allowed&~photo.get_mask(photo.occlusion,lot.shape)).astype(np.uint8)*255
    observations = review.get('anchors',{})
    cases, proposals, zone_boxes = [], {}, {}
    for t in items:
        key = t['id']; geom = templates.geometry(t)
        over = [project(ref_inv,p['feet']) for p in geom.values()]
        guess = [project(search,p['feet']) for p in geom.values()]
        q = [np.array(a['photo_px']) for a in observations.get(key,[])] or guess
        a = box_for(over,ref.image.shape,round(30/ref.ft)); b = box_for(q,src.shape,120)
        if a is not None and b is not None:
            target_id = 'photo:'+key
            proposals[key] = (b,q)
            zone_boxes[key] = (b,a)
            cases.append(dict(id=key,overhead=(a,over),candidates={target_id:(b,q)}))
    originals = list(cases)
    for case in originals:
        key = case['id']; box,_ = proposals[key]
        mid = (np.asarray(box[:2])+box[2:])/2
        others = sorted((np.linalg.norm(mid-(np.asarray(b[:2])+b[2:])/2),k)
                        for k,(b,_) in proposals.items() if k!=key)
        alternative = next((k for d,k in others if 220<d<1200),None)
        if alternative:
            case['candidates']['photo:'+alternative] = proposals[alternative]
    for i,case in enumerate([c for c in originals if len(c['candidates'])>1][::max(1,len(originals)//8)][:8]):
        wrong = {k:v for k,v in case['candidates'].items() if k!='photo:'+case['id']}
        cases.append(dict(case,id=f'control-{i}',candidates=wrong,control=True))
    match = landmarks.match(ref.image,src,cases,workers=workers,limit=min(limit,80)) if limit and cases else dict(rows=[],calls=0,controls=0,caught=0)
    dump(photo.out/'landmark-matches.json',match)
    votes = {r['id']:r['vote'] for r in match['rows'] if not r['control']}
    ties = [t for t in review.get('landmarks',[]) if not t.get('template_id') or
            votes.get(t['template_id'],'UNCERTAIN') in ('UNCERTAIN','photo:'+t['template_id'])]
    reg = landmarks.register(ties,prior)
    reg.update(camera_metadata=md,source=ref.info)
    dump(photo.out/'registration.json',reg)
    mapping = np.asarray(reg['ground_to_photo'])
    all_elements,records = [],[]
    overlay = src.copy()
    for i,t in enumerate(items):
        key = t['id']; geom = templates.geometry(t)
        coords = np.concatenate([p['feet'] for p in geom.values()])
        local = landmarks.neighborhood(reg,coords.mean(axis=0))
        anchors = list(observations.get(key,[]))
        vote = votes.get(key,'not run')
        approved = vote=='photo:'+key
        if t['type']=='stall_row' and approved:
            # Native ridge audit across other visible slots. Candidate search is bounded;
            # no ridge search is used to assign identity to an alternate photo region.
            known = {a['path'] for a in anchors}
            for name,p in geom.items():
                if name in known or not name.startswith('boundary:'): continue
                q = project(search,p['feet'])
                if box_for([q],src.shape,8) is None: continue
                _,s,samples,ends = ridge(q,ink[p['color']],valid,10,7)
                if s>=.7 and ends[1]-ends[0]>.65:
                    anchors.append(dict(feature='ridge-'+name,path=name,photo_px=samples[::4].tolist(),holdout=True))
        if not t.get('hold_reason') and vote not in ('UNCERTAIN','not run','photo:'+key):
            t['hold_reason'] = 'landmark ballot did not pair to the proposed native region'
        # Preserve explicitly reviewed native identity when vision abstains; it never supplies pixel measurements.
        fit,placed = fit_instance(t,mapping,anchors,local,search_to_photo=search if anchors else None)
        if fit['drawn']:
            out = []
            for name,p in placed.items():
                el = dict(p,id=key+'/'+name,type=t['type'],template_id=key,source='template',
                          ground_to_photo=fit['ground_to_photo'])
                sl,alpha = raster(el,np.asarray(fit['ground_to_photo']),lot.shape)
                if alpha is not None and np.any((alpha>0)&allowed[sl]): out.append(el)
            if not out or (t['type']=='stall_row' and len(out)!=len(placed)):
                fit.update(drawn=False,reason='template has required paths entirely outside allowed pavement')
            else:
                for el in out:
                    all_elements.append(dict(el,feet=el['feet'].tolist(),photo_px=el['photo_px'].tolist()))
        color = (35,35,255) if not fit['drawn'] else tuple(int(v) for v in cv.cvtColor(np.uint8([[[(i*37)%180,224,248]]]),cv.COLOR_HSV2BGR)[0,0])
        rendered_paths = [p['photo_px'] for p in placed.values() if np.max(np.abs(p['photo_px']))<100000]
        for p in rendered_paths:
            cv.polylines(overlay,[p.round().astype(np.int32)],False,color,3,cv.LINE_AA)
        label_box = box_for(rendered_paths,src.shape,0) if rendered_paths else None
        if label_box:
            x,y,*_ = label_box
            cv.putText(overlay,key,(x,max(18,y)),cv.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),3,cv.LINE_AA)
            cv.putText(overlay,key,(x,max(18,y)),cv.FONT_HERSHEY_SIMPLEX,.48,color,1,cv.LINE_AA)
        for obs in anchors:
            for x,y in np.array(obs['photo_px']).round().astype(int):
                cv.circle(overlay,(x,y),3,(255,255,255),1,cv.LINE_AA)
        records.append(dict(t,fit=fit,landmark_vote=vote,
                            rendered_path_count=sum(el['template_id']==key for el in all_elements)))
    save(photo.out/'templates_on_v1.jpg',overlay)
    dump(photo.out/'templates.json',dict(units='feet',axes=['east','north'],source=ref.info,templates=records))
    dump(photo.out/'layout.json',dict(photo_to_feet=np.linalg.inv(mapping).tolist(),elements=all_elements,
        palette_bgr=photo.data().get('palette_bgr',dict(yellow=[51,188,233],white=[220,224,225],blue=[191,126,46]))))
    render_lines(photo)
    if limit:
        alpha = cv.imread(str(photo.out/'fresh-lines.png'),cv.IMREAD_UNCHANGED)[...,3]
        qa = compare_pattern.judge(ref,ref_inv@np.linalg.inv(mapping),decode(photo.out/'fresh.png'),
                  decode(photo.clean or photo.out/'clean.png'),alpha,workers=workers,limit=min(limit,80),zone_boxes=zone_boxes)
        dump(photo.out/'pattern-judge.json',qa)


def remeasure_rows(ref, proposals):
    """Use prior vector neighborhoods only as search seeds; re-observe paint in a fresh capture."""
    inv = np.linalg.inv(ref.to_feet)
    ink = evidence(ref.image)
    valid = np.full(ref.image.shape[:2],255,np.uint8)
    rows = []
    for source in proposals:
        initial = project(inv,source['lines_ft']).reshape(-1,2,2)
        settings = templates.row_settings(source)
        normal = templates.axis(settings['heading_deg']+settings['stall_angle_deg']+90)*[1,-1]
        q, scores = [], []
        for p in initial:
            line,s,_,ends = ridge(p,ink[source['color']],valid,max(2,min(34,round(4.5/ref.ft))),5)
            if ends is not None and ends[1]-ends[0]>=.55 and s>=.58:
                q.append(line); scores.append(s)
            else:
                q.append(p); scores.append(0.)
        q,scores = np.array(q),np.array(scores)
        offsets = ((q-initial)@normal).mean(axis=1)
        # Coherent shift across independently readable boundaries, with a 1.25-ft agreement band.
        votes = (np.abs(offsets[:,None]-offsets)*ref.ft<=1.25)&(scores[None,:]>=.58)
        i = np.argmax(votes.sum(axis=1)+.1*scores)
        support = votes[i]
        if support.any():
            delta = np.median((q-initial)[support],axis=0)
            q[~support] = (initial+delta)[~support]
        scores[~support] = 0.
        r = pattern._row(source['id'],q,source['color'],ref.to_feet,.4+.4*support.mean(),source['stall_count'])
        r['boundary_support'] = scores.tolist()
        rows.append(r)
    return dict(units='feet',rows=rows,source=ref.info)
