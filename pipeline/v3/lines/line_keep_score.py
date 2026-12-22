"""Length-weighted audit against independent native-photo visible strokes and a final paint layer.

Input strokes: {id, photo_px, color, unsure?, region?}. Scored output retains per-line totals
and miss geometry. Readability must be supplied explicitly; unknown paint is not scored as bare.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from .line_keep import paths_for_painter, piece, pixels, runs
from .natural.ground import Ground
from .onetoone.paint import length, walk


def samples(p, camera):
    _, q, v, step, _ = walk(p, 0.)
    xy = camera.to_photo(q)
    # Local pixel size normal to the stroke, not an isotropic scale estimate.
    dx = (camera.to_photo(q+.05*v)-xy)/.05
    t = v[:, ::-1]*[1,-1]
    dt = (camera.to_photo(q+.05*t)-xy)/.05
    perp = np.abs(dx[:, 0]*dt[:, 1]-dx[:, 1]*dt[:, 0])/np.maximum(np.linalg.norm(dt, axis=1), 1e-9)
    return q, v, xy, step, perp


class Cloud:
    def __init__(self, qs, vs):
        self.vs = np.vstack(vs) if vs else np.empty((0,2))
        self.qs = np.vstack(qs) if qs else np.empty((0,2))
        self.tree = cKDTree(self.qs)

    def match(self, q, v, radius, angle):
        limit = np.cos(np.radians(angle))
        # Allow half the sampling interval longitudinally without relaxing the cross-stroke tolerance.
        radius = np.broadcast_to(radius, len(q))
        hit = []
        for i, js in enumerate(self.tree.query_ball_point(q, np.hypot(radius, .10))):
            delta = self.qs[js]-q[i]
            n = self.vs[js]
            hit.append(np.any((np.abs(n @ v[i]) >= limit) & (np.abs(delta @ v[i]) <= radius[i]+1e-8)
                              & (np.abs(delta @ (v[i, ::-1]*[1,-1])) <= .10+1e-8)))
        return np.asarray(hit, bool)


def audit(visible, marks, camera, alpha, readable, definitions, regions=None, boundary_cuts=()):
    """Filter sampled render strokes on the *composited* alpha. Score in ground feet, not screen area."""
    regions = regions or {}
    angles = definitions['direction_deg']
    limit, native = definitions['distance_ft'], definitions['distance_px']
    minimum = definitions['pass_minimum']
    refs, drawn, overlay, ref_q, ref_v, rend_q, rend_v, all_q, all_v, ok_rows, uncertain = ([] for _ in range(11))
    for row in visible:
        p = camera.to_ground(row['photo_px'])
        if length(p) <= 0:
            continue
        if row.get('unsure'):
            uncertain.append(p)
            continue
        q,v,xy,step,perp = samples(p,camera)
        refs.append((row,p,q,v,xy,step,perp)); ref_q.append(q); ref_v.append(v)
    for row, pts in paths_for_painter(marks):
        p = np.asarray(pts,float)
        if length(p) <= 0:
            continue
        q,v,xy,step,perp = samples(p,camera)
        ink = pixels(alpha, xy)[0] > 0
        # Per-mark center plus direction prevents credit from a merely nearby crossing.
        drawn.append((row,q,v,xy,step,perp,ink)); rend_q.append(q[ink]); rend_v.append(v[ink]); all_q.append(q); all_v.append(v)
    expected, painted, vector = Cloud(ref_q,ref_v), Cloud(rend_q,rend_v), Cloud(all_q,all_v)
    cut_q, cut_v = [], []
    for c in boundary_cuts:
        if c.get('reason') == 'boundary' and c['length_ft'] > 0:
            _,q,v,_,_ = walk(c['ground_ft'],0)
            cut_q.append(q); cut_v.append(v)
    boundary = Cloud(cut_q, cut_v)
    totals = {k:Counter() for k in ['whole lot',*regions]}
    def zone_mask(name, xy):
        if name == 'whole lot':
            return np.ones(len(xy),bool)
        x,y,x1,y1 = regions[name]
        return ((xy >= [x,y]) & (xy < [x1,y1])).all(1)

    map_paths = []
    for row,p,q,v,xy,step,perp in refs:
        tol = np.maximum(limit, native / np.maximum(perp, .001))
        hit = painted.match(q,v,tol,angles)
        off = painted.match(q,v,np.maximum(tol,.5),angles) & ~hit
        unpainted = vector.match(q,v,tol,angles) & ~(hit | off)
        edge = boundary.match(q,v,tol,angles) & ~hit
        why = np.select([hit,edge,off,unpainted], ['covered','hidden by boundary','slightly off','overlay but no paint'], default='no line')
        ok_rows.append(dict(id=row['id'], color=row.get('color'), length_ft=len(q)*step,
                            coverage=float(hit.mean()), visible_boundary_error_ft=float(edge.sum()*step)))
        for a,b,label in runs(why):
            part = piece(p, a*step, min(b*step,length(p)))
            map_paths.append(dict(id=row['id'], status=str(label), length_ft=float((b-a)*step), photo_px=camera.to_photo(part).tolist()))
        for name,C in totals.items():
            k = zone_mask(name,xy)
            for name_, i in [('visible',k), ('covered', k&hit), ('boundary_error', k&edge)]:
                C[name_] += i.sum()*step
            for a in ('hidden by boundary','slightly off','overlay but no paint','no line'):
                C[a] += (k & (why == a)).sum()*step
    if readable is not None:
        for _,q,v,xy,step,perp,ink in drawn:
            read = pixels(readable,xy)[0] > 0
            hit = expected.match(q,v,np.maximum(limit,native / np.maximum(perp,.001)),angles)
            for name,C in totals.items():
                k = zone_mask(name,xy)&read&ink
                C['painted_readable'] += k.sum()*step
                C['on_paint'] += (k&hit).sum()*step
    for name,C in totals.items():
        C['coverage_share'] = C['covered']/C['visible'] if C['visible'] else None
        C['on_paint_share'] = C['on_paint']/C['painted_readable'] if C['painted_readable'] else None
    return dict(regions=totals, at_target=sum(r['coverage']>=minimum for r in ok_rows), measurable=len(ok_rows),
                under_target=[r['id'] for r in ok_rows if r['coverage']<minimum], lines=ok_rows, paths=map_paths,
                uncertain_ft=sum(map(length,uncertain)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('visible','marks','camera','layer','definitions','out'):
        p.add_argument('--'+k, type=Path, required=True)
    for k in ('readable','regions','cuts'):
        p.add_argument('--'+k, type=Path)
    a = p.parse_args()
    read = lambda f: json.loads(f.read_text())
    alpha = cv.imread(str(a.layer),cv.IMREAD_UNCHANGED)
    if alpha is None or alpha.ndim != 3 or alpha.shape[-1] != 4:
        p.error('--layer must be the post-composite BGRA paint layer')
    doc = read(a.visible)
    cuts = read(a.cuts) if a.cuts else {}
    audit_ = audit(doc['strokes'], read(a.marks)['marks'], Ground.load(a.camera), alpha[...,3],
                   cv.imread(str(a.readable),0) if a.readable else None, read(a.definitions),
                   read(a.regions) if a.regions else None, [c for stage in cuts.values() for c in stage['cuts']])
    audit_['inventory'] = doc.get('inventory', 'unlabelled')
    audit_['verdict'] = ('PASS' if all(s['coverage_share'] is not None and s['on_paint_share'] is not None
                                     and min(s['coverage_share'],s['on_paint_share']) >= read(a.definitions)['pass_minimum']
                                     and not s['boundary_error'] for s in audit_['regions'].values()) else 'FAIL') if doc.get('adjudicated_complete') else 'UNVERIFIED'
    a.out.write_text(json.dumps(audit_,indent=1,default=lambda x:x.item()))


if __name__ == '__main__':
    main()
