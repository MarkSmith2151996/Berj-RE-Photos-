"""Evidence-guided rectified paint tracing, spacing consensus and occlusion hypotheses."""
from itertools import combinations

import cv2 as cv
import numpy as np

from ..geometry.rectify import transform


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1,2)


def sample(image, xy):
    p = np.rint(xy).astype(int)
    x, y = p.T
    return image[y.clip(0,image.shape[0]-1),x.clip(0,image.shape[1]-1)]


def extract(seed, response, allowed, min_run=5):
    a,b = np.asarray(seed)
    length = np.linalg.norm(b-a)
    if length < min_run:
        return None
    d = (b-a) / length
    n = np.array([-d[1],d[0]])
    xy = np.linspace(a,b,int(length)+1)
    best = None
    for lo in range(-5,6):
        for hi in range(max(-5,lo-3),min(5,lo+3)+1):
            p = xy + np.linspace(lo,hi,len(xy))[:,None]*n
            active = sample(allowed,p)
            support = (sample(response,p) | sample(response,p+n) | sample(response,p-n)) & active
            pieces = [p[[l,r-1]] for l,r in runs(support) if r-l >= min_run]
            score = sum(np.linalg.norm(q[1]-q[0]) for q in pieces) - .32*(abs(lo)+abs(hi))
            if pieces and (best is None or score > best[0]):
                best = (score, np.array([p[0],p[-1]]), pieces)
    return best


def consensus(observations, minimum_spacing):
    """Exhaustive small-sample RANSAC; residuals are measured normal to the dividers."""
    if len(observations) < 3:
        return None
    segs = np.asarray([r[-1] for r in observations])
    vectors = segs[:,1]-segs[:,0]
    angles = (np.arctan2(vectors[:,1],vectors[:,0])+np.pi/2)%np.pi-np.pi/2
    angle_error = lambda a,b: np.abs((a-b+np.pi/2)%np.pi-np.pi/2)
    best = None
    for a in angles:
        mask = angle_error(angles,a) < np.deg2rad(7)
        score = np.linalg.norm(vectors[mask],axis=1).sum()
        if best is None or score > best[0]:
            best = score, a, mask
    _, a, mask = best
    if mask.sum() < 3:
        return None
    correction = (angles[mask]-a+np.pi/2)%np.pi-np.pi/2
    angle = a + np.median(correction)
    d = np.array([np.cos(angle),np.sin(angle)])
    n = np.array([-d[1],d[0]])
    ordered = sorted(zip(segs[mask].mean(axis=1) @ n, np.flatnonzero(mask)))
    # Merge repeated guides for the same painted stripe, not close double lines.
    cluster = []
    for q,i in ordered:
        if cluster and q-cluster[-1][-1][0] < 3.25:
            cluster[-1].append((q,i))
        else:
            cluster.append([(q,i)])
    offsets = np.array([np.mean([q for q,_ in c]) for c in cluster])
    if len(offsets) < 3:
        return None
    best = None
    for left,right in combinations(offsets,2):
        for gap in range(1, min(7,int((right-left)/minimum_spacing))+1):
            spacing = (right-left)/gap
            if not minimum_spacing-1e-9 <= spacing <= 130:
                continue
            tol = min(6., spacing*.18)
            idx = np.rint((offsets-left)/spacing).astype(int)
            error = np.abs(offsets-left-idx*spacing)
            good = error <= tol
            unique = len(set(idx[good]))
            # Penalize harmonic submultiples and prefer nearby consecutive confirmations.
            holes = np.ptp(idx[good])+1-unique
            score = unique - .46*holes - np.mean(error[good])/tol*.42
            if unique >= 3 and (best is None or score > best[0]):
                best = score, left, spacing, tol, idx, good
    if best is None:
        return None
    _, start, step, tol, idx, good = best
    center = np.array([np.median(offsets[(idx==k)&good]) for k in sorted(set(idx[good]))])
    keys = sorted(set(map(int,idx[good])))
    step, start = np.polyfit(keys,center,1)
    return dict(direction=d.tolist(), normal=n.tolist(), angle_deg=float(np.degrees(angle)), start=float(start),
                spacing=float(step), confirming_slots=keys, residuals=(center-start-step*np.array(keys)).tolist(),
                observed_offsets=offsets.tolist(), rejected_offsets=offsets[~good].tolist(),
                double_line_offsets={str(k):offsets[(idx==k)&good].tolist() for k in keys if ((idx==k)&good).sum()>1},
                wider_end_intervals=[float(offsets[i+1]-offsets[i]) for i in (0,len(offsets)-2)
                                     if 1.22*step < offsets[i+1]-offsets[i] < 1.8*step],
                clusters=[[(float(q),int(i)) for q,i in c] for c in cluster])


def fit_scene(image, bodies, locked, lot_mask, source_paint, trace, spec, H, size):
    inv = np.linalg.inv(H)
    warp = lambda im: cv.warpPerspective(im,H,tuple(size),flags=cv.INTER_NEAREST)
    ground = cv.warpPerspective(image,H,tuple(size))
    occluded = warp(bodies)>0
    in_lot = warp(lot_mask)>0
    fixed = warp(locked)>0
    allowed = in_lot & ~(occluded|fixed)
    gray = cv.cvtColor(ground,cv.COLOR_BGR2GRAY)
    contrast = cv.morphologyEx(gray,cv.MORPH_TOPHAT,cv.getStructuringElement(cv.MORPH_ELLIPSE,(13,13)))
    b,g,r = (a.astype('int16') for a in cv.split(ground))
    saved = warp(source_paint)>0
    responses = {
        'white': (gray>115)&(np.maximum(b,r)-np.minimum(b,r)<31)&((contrast>=10)|saved),
        'yellow': (gray>106)&(r>b+6)&(g>b+4)&((contrast>=6)|saved),
        'blue': (gray>90)&(b>r+4)&(g>r+1)&((contrast>=4)|saved),
    }
    native = lambda a: np.round(transform(a,inv),2).tolist()
    observed, predicted, models = [], [], {}
    for kind, groups in [('row',spec['rows']),('hatch',spec['hatches'])]:
        for name, cfg in groups.items():
            color = cfg.get('color',trace['elements'][cfg['paint']-1][1] if kind=='hatch' else 'white')
            guides = [(p,'divider' if kind=='row' else 'stripe') for p in cfg['guides']]
            ids = cfg['paint'] if kind=='row' else [cfg['paint']]
            for idx in ids:
                if name=='truck_65':
                    # Round 2 outline was loose; use the native re-inspection only.
                    continue
                for i,(_, *flat) in enumerate(trace['elements'][idx-1][3]):
                    p = np.asarray(flat).reshape(-1,2)
                    for a,b in zip(p,p[1:]):
                        guides.append(([a,b],'outline' if kind=='hatch' and i==0 else ('stripe' if kind=='hatch' else 'divider')))
            found = []
            for j,(seed, role) in enumerate(guides):
                result = extract(transform(seed,H),responses[color],allowed,5 if kind=='hatch' else 7)
                if result is None:
                    continue
                _, line, pieces = result
                longest = max(pieces,key=lambda p:np.linalg.norm(p[1]-p[0]))
                if (np.linalg.norm(longest[1]-longest[0]) >= 9 and role!='outline'
                        and (name!='truck_65' or j in (3,4,5))):
                    found.append((line,pieces,longest))
                for p in pieces:
                    observed.append(dict(group=name, kind=kind, role=role, paint_color=color,
                                         confidence='observed', rectified_xy=np.round(p,2).tolist(), image_xy=native(p)))
            model = None if cfg.get('observation_only') else consensus(found,cfg.get('min_spacing',9 if kind=='hatch' else 15))
            outline = cfg.get('outline')
            region = in_lot.copy() if kind=='row' else np.zeros_like(in_lot)
            if outline:
                poly = np.uint8(region)
                cv.fillPoly(poly,[np.rint(transform(outline,H)).astype('int32')],1)
                region = poly.astype(bool)
            models[name] = dict(kind=kind,paint_color=color,fit=model,outline_image_xy=outline,
                                observed_count=sum(p['group']==name for p in observed),
                                note=cfg.get('note',''), prediction_status='review hypotheses' if model and (outline or cfg.get('span_px')) else 'no supported extent')
            if not model or not (outline or cfg.get('span_px')):
                continue
            d,n = (np.asarray(model[k]) for k in ('direction','normal'))
            step = model['spacing']
            # Along-line extent from source guides, bounded by the supplied image-space span.
            # Pattern-only lines are interpolated, never extrapolated beyond confirming slots.
            along = np.concatenate([r[0] for r in found]) @ d
            low,high = np.percentile(along,[3,97])
            known = model['confirming_slots']
            for k in range(min(known),max(known)+1):
                offset = model['start'] + k*step
                nearest = [(abs(q-offset),q,i) for c in model['clusters'] for q,i in c if abs(q-offset)<step*.22]
                nearest.sort()
                # Keep the measured centre of an anchored stripe rather than forcing the lattice through its tips.
                candidates = [offset] if not nearest else [nearest[0][1]]
                if nearest and str(k) in model['double_line_offsets']:
                    candidates = model['double_line_offsets'][str(k)]
                for q in candidates:
                    support = [p for line,pieces,longest in found
                               if abs(longest.mean(axis=0)@n-q)<3.5 for p in pieces]
                    xy = np.linspace(low,high,max(2,int(high-low)+1))[:,None]*d + q*n
                    eligible = sample(region & occluded & ~fixed,xy)
                    if cfg.get('span_px'):
                        sx = transform(xy,inv)[:,0]
                        eligible &= (sx>=cfg['span_px'][0])&(sx<=cfg['span_px'][1])
                    for a,b in runs(eligible):
                        if b-a<5:
                            continue
                        # A close visible tip or two-sided collinear support licenses strong.
                        p0,p1 = xy[a]@d,xy[b-1]@d
                        bracketing = [np.sort(p@d) for p in support]
                        tip = any(min(abs(x-p0),abs(x-p1))<=max(8.,step*.3) for p in bracketing for x in p)
                        both = (any(0<=p0-p[1]<=step for p in bracketing) and
                                any(0<=p[0]-p1<=step for p in bracketing))
                        if cfg.get('bridge_only') and not both:
                            continue
                        if not (tip or both) and len(known)-int(k in known)<3:
                            continue
                        # Hatch prediction additionally requires an observed stripe; no guessed whole stripe.
                        if kind=='hatch' and not (tip or both):
                            continue
                        p = xy[[a,b-1]]
                        predicted.append(dict(group=name,kind=kind,paint_color=color,
                                              confidence='strong' if tip or both else 'medium', slot=k,
                                              evidence='tips on both sides' if both else ('nearby visible tip' if tip else 'spacing; >=3 other slots'),
                                              rectified_xy=np.round(p,2).tolist(),image_xy=native(p)))
    return dict(status='review_only', units='rectified pixels', models=models, observed=observed,
                predicted=predicted, confidence_none='All unlisted occulted paint is unknown; symbols and text are never reconstructed.'), ground
