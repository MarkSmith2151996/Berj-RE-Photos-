"""Parent-only geometry comparison and diagnostic overlays; does not modify either trace."""
import argparse
from collections import Counter
from html import escape
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely import LineString, box, points, distance
from shapely.ops import unary_union

from .__main__ import image, load, save, write
from ..autotrace import paint, shape
from ..natural.ground import Frame, Ground
from ..place2.__main__ import masks
from ..place2.merge import lookup, sample
from ..replay.render import clip, stripes

AGENT, AERIAL = '#ff854b', '#58c8ff'


def metric(doc, frame, sector):
    """Transform the replay including grid direction and normal-projection phase."""
    names = {}
    out = {k: [] for k in ('lines','zones','grids')}
    for k in out:
        for item in doc[k]:
            old = item['id']
            if old in names:
                raise ValueError(f'Duplicate replay id: {old}')
            names[old] = f'{sector}/{old}'
    for k in out:
        for item in doc[k]:
            if item.get('visibility') == 'hidden-guess':
                raise ValueError(f'Hidden geometry submitted: {item["id"]}')
            if item.get('visibility') not in {'clear','faint','partial'} or not item.get('color'):
                raise ValueError(f'Missing visibility or color: {item["id"]}')
            if item['visibility'] != 'clear' and not item.get('reason'):
                raise ValueError(f'Missing uncertainty reason: {item["id"]}')
            q = dict(item, id=names[item['id']], sector=sector)
            for key in ('row','group'):
                if item.get(key):
                    q[key] = f'{sector}/{item[key]}'
            if k == 'lines':
                q['points'] = frame.to_ground(item['points']).tolist()
                if not LineString(q['points']).length > 0:
                    raise ValueError(f'Degenerate line: {item["id"]}')
                if item.get('zone'):
                    q['zone'] = names[item['zone']]
            if k == 'zones':
                q['polygon'] = frame.to_ground(item['polygon']).tolist()
                q['holes'] = [frame.to_ground(h).tolist() for h in item.get('holes', [])]
                clip(q)
            if k == 'grids':
                a = np.deg2rad(item['angle_deg'])
                d = np.array([np.cos(a), np.sin(a)]) @ frame.R
                n = np.array([-d[1], d[0]])
                q.update(zones=[names[z] for z in item['zones']], angle_deg=float(np.rad2deg(np.arctan2(d[1],d[0]))),
                         pitch_ft=float(item['pitch_px']*frame.res),
                         phase_ft=float(n @ frame.to_ground([[0,0]])[0] +
                                        np.linalg.det(frame.R)*item['phase_px']*frame.res))
                del q['pitch_px'], q['phase_px']
            out[k].append(q)
    return out


def marks(doc):
    zones = {z['id']: z for z in doc['zones']}
    ms = [dict(m, pts=m['points']) for m in doc['lines']]
    for g in doc['grids']:
        # The existing replay clipper is unit-agnostic; adapt key names at its boundary.
        geom = unary_union([clip(zones[k]) for k in g['zones']])
        for i, pts in enumerate(stripes(geom, dict(g, pitch_px=g['pitch_ft'], phase_px=g['phase_ft']))):
            ms.append(dict(g, id=f'{g["id"]}/stroke-{i}', kind='stripe', pts=pts))
    return ms


def sector_clip(ms, frame):
    bounds = box(0,0,frame.w-1,frame.h-1)
    result = []
    for m in ms:
        xy = frame.to_px(m['pts'])
        path = LineString(xy)
        # Clipping can split an in-bounds, self-touching arrow glyph into branches.
        # Preserve the original identity when no crop clipping is necessary.
        geom = path if np.all(xy >= -1e-8) and np.all(xy <= [frame.w-1+1e-8,frame.h-1+1e-8]) else path.intersection(bounds)
        parts = [p for p in getattr(geom,'geoms',[geom]) if p.geom_type == 'LineString' and p.length*frame.res >= .25]
        for i, part in enumerate(parts):
            result.append(dict(m, id=m['id'] if len(parts)==1 else f'{m["id"]}#clip{i}',
                               pts=frame.to_ground(part.coords).tolist()))
    return result


def compare(drone, aerial):
    """One-to-one matches by mutual near-curve coverage, with a straight-line direction gate."""
    def prepared(ms):
        return [(m, LineString(m['pts']), points(sample(np.array(m['pts'])))) for m in ms]
    pairs = {}
    cost = np.full((len(drone),len(aerial)),1e4)
    reference = prepared(aerial)
    for i,(d,dp,ds) in enumerate(prepared(drone)):
        for j,(a,ap,ss) in enumerate(reference):
            dk, ak = d['kind'], a['kind']
            if ((dk in ('arrow','symbol') or ak in ('arrow','symbol')) and dk != ak) or dp.distance(ap) > 2:
                continue
            if (dk == 'stripe') != (ak == 'stripe') and not (dk == 'other' or ak == 'other'):
                continue
            v, w = (np.diff(np.array(p.coords)[[0,-1]],axis=0)[0] for p in (dp,ap))
            l, m = np.linalg.norm(v), np.linalg.norm(w)
            if l > .95*dp.length and m > .95*ap.length and abs(v@w)/(l*m) < np.cos(np.deg2rad(16)):
                continue
            ds_to_a, as_to_d = distance(ds,ap), distance(ss,dp)
            cov_d, cov_a = (ds_to_a<=2).mean(), (as_to_d<=2).mean()
            short, long = (cov_d,cov_a) if dp.length<=ap.length else (cov_a,cov_d)
            if short < .65 or long < .22:
                continue
            overlap = np.r_[ds_to_a[ds_to_a<=2],as_to_d[as_to_d<=2]]
            off, p90 = np.percentile(overlap,[50,90])
            direct = np.linalg.norm(np.array(dp.coords)[[0,-1]]-np.array(ap.coords)[[0,-1]],axis=1)
            reverse = np.linalg.norm(np.array(dp.coords)[[0,-1]]-np.array(ap.coords)[[-1,0]],axis=1)
            cost[i,j] = off + .9*(1-min(cov_d,cov_a))
            pairs[i,j] = dict(agent=d['id'], aerial=a['id'], offset_ft=float(off), overlap_p90_ft=float(p90),
                              endpoint_gap_ft=(direct if direct.sum()<=reverse.sum() else reverse).tolist(),
                              agent_overlap=float(cov_d), aerial_overlap=float(cov_a))
    matches = [pairs[i,j] for i,j in zip(*linear_sum_assignment(cost)) if (i,j) in pairs]
    d_ids, a_ids = ({m[k] for m in matches} for k in ('agent','aerial'))
    return matches, [m['id'] for m in drone if m['id'] not in d_ids], [m['id'] for m in aerial if m['id'] not in a_ids]


def strip_scores(photo, ground, frame, cfg, ms):
    """Rerun the same RE-068 two-sided strip map on the whole sector, blind to both traces."""
    cls,lot,objects,wires,hard = masks(cfg)
    corners = frame.to_ground([[0,0],[frame.w,0],[0,frame.h],[frame.w,frame.h]])
    bounds = np.r_[corners.min(0),corners.max(0)]
    roi = paint.roi_of_box(ground,bounds,photo.shape)
    x,y,u,v = roi
    blocked = paint.blocked_masks(roi,cls,wires,objects)
    blocked['non_lot'] = ~lot[y:v,x:u] | hard[y:v,x:u]
    det = paint.detect(photo, ground, roi, blocked, soft_wires=False)
    td = shape.TopDown(bounds,.1)
    layers = [shape.ground_layers(det,c,ground,td,photo.shape) for c in ('yellow','blue')]
    detected = np.logical_or(*(shape.paint_px(l,6,c) for l,c in zip(layers,('yellow','blue'))))
    valid = ~(layers[0]['blocked'] | layers[0]['out'])
    dist = cv.distanceTransform((~detected).astype(np.uint8),cv.DIST_L2,cv.DIST_MASK_PRECISE)*td.res
    scores = {}
    for m in ms:
        px = td.to_px(sample(np.asarray(m['pts'])))
        keep = lookup(valid,px)
        hits = lookup(dist,px,1e6)[keep] <= .30
        support = float(hits.mean()) if len(hits) else None
        scores[m['id']] = dict(eligible_samples=int(keep.sum()),visible_fraction=float(keep.mean()),
                               paint_fraction=support,on_paint=len(hits)>=5 and support>=.60)
    return scores


def paths(ms, transform, color):
    return [(m['id'], transform(m['pts']), color) for m in ms]


def draw(photo, vectors, thickness):
    out = photo.copy()
    for _,xy,c in vectors:
        bgr = tuple(bytes.fromhex(c[1:])[::-1])
        xy = np.rint(xy*16).astype(np.int32)
        cv.polylines(out,[xy],False,(25,25,25),thickness+2,cv.LINE_AA,4)
        cv.polylines(out,[xy],False,bgr,thickness,cv.LINE_AA,4)
    return out


def svg(path, hw, vectors):
    h,w = hw[:2]
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">']
    for name, xy, color in vectors:
        s = ' '.join(f'{x:.2f},{y:.2f}' for x,y in xy)
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{s}"><title>{escape(name)}</title></polyline>')
    path.write_text('\n'.join([*lines,'</svg>'])+'\n')


def label(img, text):
    cv.putText(img,text,(12,29),cv.FONT_HERSHEY_SIMPLEX,.65,(245,245,245),1,cv.LINE_AA)


def run(work, cfg, placed, sid, vectors, private):
    folder = work/'blind'/sid
    src = image(folder/'source.png'); frame = Frame.from_meta(load(work/f'{sid}-frame.json'))
    doc = metric(load(folder/'result.json'),frame,sid)
    save(work/f'{sid}-metric.json',doc)
    drone = sector_clip(marks(doc),frame)
    aerial = sector_clip([dict(m, pts=m['ground_ft'], kind='arrow' if m['id'].startswith('arrow-') else m['type'])
                          for m in placed['marks']],frame)
    pairs, agent_only, aerial_only = compare(drone,aerial)
    photo = image(cfg['photo']); ground = Ground.load(cfg['camera'])
    a_scores = strip_scores(photo,ground,frame,cfg,[*drone,*aerial])
    save(work/f'{sid}-compared.json',dict(matches=pairs,agent_only=agent_only,aerial_only=aerial_only,
         agent_counts=Counter(m['kind'] for m in drone),aerial_counts=Counter(m['kind'] for m in aerial),
         paint=a_scores,agent_strokes=drone,aerial_strokes=aerial))
    dv, av = paths(drone,frame.to_px,AGENT), paths(aerial,frame.to_px,AERIAL)
    for tag, vs in [('agent',dv),('aerial',av),('both',av+dv)]:
        svg(vectors/f'{sid}-{tag}.svg',src.shape,vs)
    # Four equally scaled panels; draw after resizing to hold vector weight constant.
    scale = min(1, 1040/src.shape[1]); base = cv.resize(src,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    panels = []
    for title, vs in [('Drone (top down)',[]),('Drone agent (orange)',dv),('Placed aerial (blue)',av),('Both (orange / blue)',av+dv)]:
        panel = draw(base,[(id,xy*scale,c) for id,xy,c in vs],2)
        panel = cv.copyMakeBorder(panel,44,0,0,6,cv.BORDER_CONSTANT,value=(25,25,25))
        label(panel,f'{sid} | {title}')
        panels.append(panel)
    write(private/f'{sid}.jpg',np.hstack(panels))


def finish(work,cfg,sectors,vectors,private,shared,original=None):
    trace = {k: [] for k in ('lines','zones','grids')}
    docs = {s:load(work/f'{s}-metric.json') for s in sectors}
    checks = {s:load(work/f'{s}-compared.json') for s in sectors}
    for d in docs.values():
        for k in trace:
            trace[k].extend(d[k])
    save(shared/'drone-trace.json',dict(units='ground_ft',sectors=sectors,**trace))
    save(shared/'comparison.json',checks)
    ground = Ground.load(cfg['camera']); photo = image(original or cfg['photo'])
    if original and photo.shape != image(cfg['photo']).shape:
        raise ValueError('Original and registered camera image must use the same pixel frame')
    all_vectors = [v for s in sectors for v in paths(checks[s]['agent_strokes'],ground.to_photo,AGENT)]
    svg(vectors/'original-drone-agent.svg',photo.shape,all_vectors)
    title = cv.copyMakeBorder(draw(photo,all_vectors,3),44,0,0,0,cv.BORDER_CONSTANT,value=(25,25,25))
    label(title,'Drone agent | Original perspective | ' + ' / '.join(sectors))
    write(private/'original-drone-agent.jpg',title)


def main():
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('work','config','placed','shared','private'):
        p.add_argument(arg,type=Path)
    p.add_argument('sectors',nargs='+')
    p.add_argument('--finish',action='store_true')
    p.add_argument('--original',type=Path,help='Native original in the same registered camera frame')
    a = p.parse_args()
    cfg = load(a.config); vectors = a.shared/'vectors'
    if a.finish:
        finish(a.work,cfg,a.sectors,vectors,a.private,a.shared,a.original)
    else:
        sid, = a.sectors
        run(a.work,cfg,load(a.placed),sid,vectors,a.private)


if __name__ == '__main__':
    main()
