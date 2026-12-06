"""Independently measurable refinements of the round-2 hypotheses."""
from copy import deepcopy

import cv2 as cv
import numpy as np

from .fable import RES, raster, statuses, stripe_segments, trend, zone_score


def ends_test(rows):
    rigid, extrap = [], []
    for r in rows.values():
        idx, offsets = r['indices'], r['offsets']
        if not r['own'] or len(idx) < 4:
            continue
        for cut, train in ((0, slice(1,None)), (-1,slice(None,-1))):
            a, b = trend(idx[train], offsets[train])
            extrap.append(abs(offsets[cut]-a-b*idx[cut]))
            rigid.append(abs(offsets[cut]))
    return dict(n=len(rigid), trend_ft=float(np.median(extrap)) if extrap else None,
                rigid_ft=float(np.median(rigid)) if rigid else None)


def overlaps(zones, pairs, shape):
    """Keep the stronger own-paint zone when plausible visible footprints duplicate."""
    order = sorted(zones, key=lambda zid: (zones[zid]['ok'], zones[zid]['score']), reverse=True)
    kept = []
    changes = []
    for zid in order:
        h = zones[zid]
        if not h['ok'] and pairs[h['pair']] == 'red':
            continue
        poly = np.asarray(h['outline_px'])
        for other in kept:
            winner = zones[other]
            if not winner['ok']:
                continue
            q = np.asarray(winner['outline_px'])
            l = np.maximum(np.floor(np.minimum(poly.min(0),q.min(0))),0)
            u = np.minimum(np.ceil(np.maximum(poly.max(0),q.max(0))),shape[::-1])
            w, he = np.maximum(1,np.ceil((u-l)/4).astype(int)+1)
            if max(w,he) > max(shape):
                continue
            m = [cv.fillPoly(np.zeros((he,w),'uint8'), [np.round(np.clip((p-l)/4,-10000,10000)).astype('int32')],1)
                 for p in (q,poly)]
            fraction = int((m[0]&m[1]).sum()) / max(1,min(int(a.sum()) for a in m))
            if fraction >= .05 and (m[0]&m[1]).sum() >= 8:
                h.update(ok=False, suppressed_by=other, stripes_ok=False)
                changes.append(dict(winner=other, loser=zid, overlap_fraction=fraction,
                                    scores=[winner['score'],h['score']]))
                break
        else:
            kept.append(zid)
    return changes


def reanchor(model, x, z, maps, rows, zones, fits, guarded, force):
    trials = []
    proposals = deepcopy(fits)
    states, _ = statuses(rows,zones)
    for zid, h in sorted(zones.items(), key=lambda item:item[1]['score'], reverse=True):
        g = h['pair']
        if not h['ok'] or states[h['row']] != 'red' or g in force:
            continue
        base = rows['pairs'][g]['fit']
        xc = x.copy(); xc[5] -= z[g]
        # Compose the independent zone correction with the actual row pose about its center.
        from .fable import rigid
        source = np.asarray(h['outline_ft'])
        dx,dy,angle = h['move']
        center = source.mean(0)-[dx,dy]
        c = np.asarray(base['center'])
        mat = rigid(angle,0,0)[:2,:2]
        delta = mat@(c+base['da']*np.asarray(base['u'])+base['dl']*np.asarray(base['n'])-center)+center+[dx,dy]-c
        fit = dict(base, da=float(delta@base['u']), dl=float(delta@base['n']), dphi=base['dphi']+angle)
        owner = next(r for r in model.pattern['rows'] if r['id']==h['row'])
        read = model.half_row(xc,fit,owner,maps)
        offsets = read['offsets']
        # Every previously measured line must still be found; no occluded row gets promoted without evidence.
        agrees = bool(offsets and max(map(abs,offsets)) <= 1 and
                      set(rows['rows'][h['row']]['indices']).issubset(read['measured']) and
                      abs(fit['da']) <= 4.5 and abs(fit['dl']) <= 12 and abs(fit['dphi']) <= 10)
        trials.append(dict(zone=zid,row=h['row'],before=rows['rows'][h['row']]['offsets'],after=offsets,
                           measured=read['measured'], agrees=agrees))
        if agrees:
            proposals[g] = fit
            force.add(g)
            h['anchor_evidence'] = True
    return proposals, trials


def ladder(model, x, z, maps, h):
    """Trace local coherent paint; only replace the outline with a stronger 4–6 sided fit."""
    poly = np.asarray(h['outline_ft'])
    xc = x.copy(); xc[5] -= z[h['pair']]
    R,V,D,lo = model.patch(xc,poly,maps,pad=8)
    seed = raster(poly,lo,R.shape)
    region = cv.dilate(seed,cv.getStructuringElement(cv.MORPH_ELLIPSE,(51,51))) > 0
    candidates = []
    ink = np.maximum(D-.09,0)*V*region
    total = float(ink.sum())
    if total <= 1:
        return dict(accepted=False, reason='no coherent visible paint')
    def assess(p):
        mask = raster(p,lo,R.shape)
        capture = float((ink*mask).sum())/total
        score,vis,_,_ = zone_score(p,R,V,D,lo)
        return capture,score,vis,int(mask.sum())
    before = assess(poly)
    for threshold in (.12,.16,.20,.24,.28):
        m = ((D>=threshold)&region&(V>0)).astype('uint8')
        m = cv.morphologyEx(m,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(17,17)))
        contours = cv.findContours(m,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        for contour in contours:
            if cv.contourArea(contour) < .35*before[3]:
                continue
            hull = cv.convexHull(contour)
            for eps in (.28,.4,.55,.75,1.,1.35):
                q = cv.approxPolyDP(hull,eps/RES,True)[:,0]*RES+lo
                if not 4 <= len(q) <= 6 or np.min(np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)) < 1:
                    continue
                capture,score,vis,area = assess(q)
                if capture >= before[0]+.035 and score >= max(.04,before[1]-.025) and vis >= .4 and .65*before[3] <= area <= 1.65*before[3]:
                    candidates.append((capture+score,capture,score,q))
    if not candidates:
        return dict(accepted=False,paint_coverage_before=before[0],score_before=before[1],reason='no 4–6 sided trace passed coverage/contrast/area gates')
    _,coverage,score,q = max(candidates,key=lambda a:a[0])
    h.update(outline_ft=q.tolist(),outline_px=model.g2p(xc,np.vstack([q,q[:1]])).tolist())
    if h['stripes_ok']:
        h['stripes_px'] = [model.g2p(xc,[a,b]).ravel().tolist() for a,b in stripe_segments(q,h['stripes'])]
    return dict(accepted=True,sides=len(q),paint_coverage_before=before[0],paint_coverage_after=coverage,
                score_before=before[1],score_after=score)
