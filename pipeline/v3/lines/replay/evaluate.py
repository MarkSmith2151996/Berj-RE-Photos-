"""Parent-side conversion, reconstruction and source-only review score."""
from collections import defaultdict
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union

from .render import clip, paint, stripes
from ..v22method.grade import register, score


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=1, default=lambda o: o.tolist() if isinstance(o,np.ndarray) else o.item()))


def load(path):
    return json.loads(Path(path).read_text())


def grouped(g):
    groups = defaultdict(list)
    for z in g['zones']:
        if z['kind'] == 'handicap':
            groups[z.get('group') or z['id']].append(z)
    return groups


def zone_stripes(g, z):
    out = [np.asarray(s['points']) for s in g['lines'] if s.get('zone') == z['id'] and s['kind'] == 'stripe']
    for grid in g['grids']:
        if z['id'] in grid['zones']:
            out.extend(stripes(clip(z), grid))
    return out


def native_scale(H, meta):
    p = register.apply_h(np.asarray(H),np.array([[0.,0.],[1.,0.],[0.,1.]]))
    return float(meta['pixel_ft'] * np.mean(np.linalg.norm(p[1:] - p[0],axis=1)))


def source_scores(image, geometry, pixel_ft, baseline=None):
    """Fixed source-only denominator; masks are noisy proxies, not annotated truth."""
    h,w=image.shape[:2]
    f=score.PaintField(image,np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]),pixel_ft)
    occ=f.masks['occluded']
    # Freeze each category's ROI from the initial candidate, not the revised polygon.
    def bins(g):
        zones={z['id']:z['kind'] for z in g['zones']}
        out=defaultdict(list)
        for s in g['lines']:
            cat = 'stall' if s['kind'] in ('divider','stall_line') else zones.get(s.get('zone'),'other')
            out[cat].append(s['points'])
        for gr in g['grids']:
            zs=[z for z in g['zones'] if z['id'] in gr['zones']]
            if zs:
                out[zs[0]['kind']].extend(stripes(unary_union([clip(z) for z in zs]),gr))
        out['all']=[p for _,_,p,_ in paint(g)]
        return out
    b,t=bins(baseline or geometry),bins(geometry)
    out={}
    for cat in sorted(set(b)|set(t)):
        mask='hc' if cat=='handicap' else 'any_faint'
        region=np.ones((h,w),bool) if cat=='all' else cv.dilate(score._raster(f,b[cat]).astype(np.uint8),np.ones((13,13),np.uint8)).astype(bool)
        on,n=f.on_counts(t[cat],mask,~occ)
        explained=score._explained(f,t[cat],region & f.masks[mask] & ~occ)
        p=on/n if n else None
        out[cat]=dict(on_paint=p, explained=explained, samples=n, F=2*p*explained/(p+explained) if p and explained else 0.)
    return out


def direct(g, H, meta, size):
    """Explicit projected centres, so the grader never invents the replay grid's phase."""
    m=lambda x: register.apply_h(np.asarray(H),np.asarray(x,dtype=float)).tolist()
    rows=defaultdict(list)
    row_frame=defaultdict(list)
    strokes=defaultdict(list)
    for s in g['lines']:
        pts=m(s['points'])
        if s['kind'] in ('stall_line','divider'):
            rid=s.get('row') or 'unassigned'
            rows[rid].append([pts[0],pts[-1]])
            if s['kind']=='stall_line':
                row_frame[rid].append([pts[0],pts[-1]])
        elif s.get('zone') and s['kind']=='zone_edge':
            strokes[s['zone']].append(LineString(s['points']))
    zz=[]
    for z in g['zones']:
        if z['kind'] not in ('wedge','curved','handicap','sign'):
            continue
        ring=z['polygon']; edges=[]
        evidence=unary_union(strokes[z['id']]).buffer(1.0)
        for a,b in zip(ring,ring[1:]+ring[:1]):
            edge=LineString([a,b])
            edges.append(dict(painted=bool(edge.length and evidence.intersection(edge).length >= .60*edge.length)))
        zz.append(dict(id=z['id'],type={'handicap':'access_aisle','wedge':'end_triangle','curved':'curb_zone','sign':'curb_zone'}[z['kind']],
                       row=z.get('row'),group=z.get('group') or (z['id'] if z['kind']=='handicap' else None),
                       color=z['color'],outline=m(ring),edges=edges,stripes=[m(s) for s in zone_stripes(g,z)]))
    groups=[]
    for gid,zs in grouped(g).items():
        ids={z['id'] for z in zs}
        parts=[dict(kind='aisle' if 'aisle' in z.get('part','aisle') else 'triangle',polygon=m(z['polygon']),zone_id=z['id']) for z in zs]
        segs=[]
        for grid in g['grids']:
            selected=[clip(z) for z in zs if z['id'] in grid['zones']]
            if selected:
                segs.extend(m(s) for s in stripes(unary_union(selected),grid))
        segs.extend(m(s['points']) for s in g['lines'] if s['kind']=='stripe' and s.get('zone') in ids)
        groups.append(dict(id=gid,row=zs[0].get('row'),parts=parts,stripes=segs))
    w,h=size
    coords=np.asarray(m([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]))
    x,y=coords.min(0); X,Y=coords.max(0)
    return dict(lot_box=[x,y,X,Y],overhead=meta,rows=[dict(id=r,stall_lines=s) for r,s in rows.items()],zones=zz,groups=groups),row_frame


def grid_read(gr, H, at):
    angle=np.radians(gr['angle_deg']); d=np.array([np.cos(angle),np.sin(angle)]); n=np.array([-d[1],d[0]])
    pitch=gr['pitch_px']; phase=gr['phase_px']; at=np.array(at)
    q=at+n*((phase-at@n+pitch/2)%pitch-pitch/2)
    p,r,s=register.apply_h(np.asarray(H),np.array([q,q+d*10,q+n*pitch]))
    a=np.arctan2(*(r-p)[::-1])%np.pi
    N=np.array([-np.sin(a),np.cos(a)])
    return dict(angle_deg=float(np.degrees(a)), pitch_px=float(abs((s-p)@N)), line=float(p@N))


def reconstruct(g, base, frame, image, meta, H, group_runner=None):
    """Same read; only the handicap path is substituted. Refused groups are not restored."""
    from ..v22method import export, handicap
    runner=group_runner or handicap.run_group
    by_id={q['id']:q for q in base['groups']}
    read=[]; rebuilt=[]
    pf=meta['pixel_ft']
    for gid,zs in grouped(g).items():
        q=by_id[gid]; ids={z['id'] for z in zs}
        igr=[gr for gr in g['grids'] if ids.intersection(gr['zones'])]
        native=unary_union([clip(z) for z in zs]); c=native.centroid.coords[0]
        all_points=np.concatenate([p['polygon'] for p in q['parts']]); l=all_points.min(0)-12/pf; u=all_points.max(0)+12/pf
        spec=dict(row=q['row'],box=[*np.floor(l).astype(int),*np.ceil(u).astype(int)],
                  read=[dict(kind=p['kind'],polygon=p['polygon']) for p in q['parts']],
                  stripe=grid_read(igr[0],H,c) if igr else None)
        result=runner(image,pf,dict(rows=[dict(id=r,stall_lines=v) for r,v in frame.items()]),spec,gid)
        read.append(dict(id=gid,spec=spec,grids_available=len(igr),result=result))
        if result['ok']:
            rebuilt.append(result)
    layout=dict(base,zones=[z for z in base['zones'] if z['id'] not in {p['zone_id'] for q in base['groups'] for p in q['parts']}])
    _,dest=export.build(layout,rebuilt,meta)
    return dest,read
