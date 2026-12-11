"""Overlay-only two-view experiment. Run with a site inputs JSON and a scratch directory."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2 as cv
import numpy as np

from ..autotrace import grade, paint, shape, trace
from ..autotrace.__main__ import mark_json
from ..natural.ground import Ground, apply
from ..replay.place import exact, load, save
from ...slab.common import CLASSES

MODULE = 'pipeline.v3.lines.place2'
COLORS = {'aerial': '#58bcff', 'both': '#55ff88', 'drone': '#ff9c49', 'inferred': '#e6a6ff'}


def im(path, mode=cv.IMREAD_COLOR):
    a = cv.imread(str(path), mode)
    if a is None:
        raise FileNotFoundError(path)
    return a


def masks(c):
    raw = im(c['map'], -1)
    cls = raw if raw.ndim == 2 else np.zeros(raw.shape[:2], np.uint8)
    if raw.ndim == 3:
        for code, _, _, rgb in CLASSES:
            cls[np.all(raw[:, :, :3] == rgb[::-1], axis=-1)] = code
    lot = im(c['lot'], 0) > 0
    standing = im(c['objects'], -1)
    wires = im(c['wires'], -1)
    # Hard exclusion is separate from temporary or thin occlusion. The lot outline may also exclude valid pavement.
    hard = im(c['hard'], 0) > 0 if c.get('hard') else np.zeros_like(lot)
    return cls, lot, standing, wires, hard


def plan(c, work):
    doc = load(c['trace']); reg = load(c['registration']); camera = Ground.load(c['camera'])
    h = np.array(reg['overhead']['to_feet']) @ reg['H_v22_to_aerial']
    if c.get('anchor_trace') and not np.allclose(load(c['anchor_trace'])['overhead']['to_feet'], reg['overhead']['to_feet']):
        raise ValueError('aerial and camera frames differ')
    marks = exact(doc, h)
    groups = defaultdict(list)
    for m in marks:
        z = m.get('zone'); key = z or m.get('row') or m['id']
        m['group'] = c.get('groups', {}).get(key, key)
        m['aerial_visibility'] = m.pop('visibility', None) or 'grid'
        m['source'] = 'inferred' if m['aerial_visibility'] == 'inferred' else 'aerial'
        groups[m['group']].append(m)
    extents = defaultdict(list)
    for z in doc['zones']:
        extents[c.get('groups', {}).get(z['id'], z['id'])].extend(apply(h, z['polygon']))
    jobs = []
    for i, (key, mm) in enumerate(groups.items()):
        p = np.vstack([m['pts'] for m in mm] + ([extents[key]] if extents[key] else []))
        margin = c.get('margin_ft', 4.)
        jobs.append(dict(key=key, id=f'{i:03d}', box=np.r_[p.min(0)-margin,p.max(0)+margin].tolist(),
                         zone=bool(extents[key]), marks=mm))
    save(work/'plan.json', dict(jobs=jobs, screenshot_to_ground=h.tolist()))
    save(work/'before.json', {'marks': [dict(m, ground_ft=m['pts'], pts=camera.to_photo(m['pts']).tolist()) for m in marks]})
    return jobs


def worker(c, job, out):
    cv.setNumThreads(1)
    photo = im(c['photo']); g = Ground.load(c['camera'])
    cls, lot, objects, wires, hard = masks(c)
    roi = paint.roi_of_box(g, job['box'], photo.shape)
    x,y,u,v = roi
    if u <= x or v <= y:
        save(out/'trace.json', dict(status='outside_photo', lines=[], families=[])); return
    blocked = paint.blocked_masks(roi, cls, wires, objects)
    blocked['non_lot'] = ~lot[y:v,x:u] | hard[y:v,x:u]
    det = paint.detect(photo, g, roi, blocked, soft_wires=False)
    # Bound top-down grid extent for long rows and keep finer geometry in small zones.
    box = np.array(job['box']); td = shape.TopDown(box, max(.075, max(box[2:]-box[:2])/1800))
    lines, families, pp = [], [], []
    for color in ('yellow', 'blue'):
        layer = shape.ground_layers(det, color, g, td, None)
        p = shape.paint_px(layer, 6., color)
        pp.append(p)
        runner = shape.PhotoRefiner(det, color, g, z_min=6.)
        for ln in shape.merge_segments(shape.hough_lines(p, td)):
            runner.refine(ln, gate=True)
            a,b = ln.ends()
            pts, st = shape.sample_status(layer, td, a, b, 6., 3.5, color, band=.22)
            for lo,hi in shape.runs(st == 2):
                if np.linalg.norm(pts[hi]-pts[lo]) >= 1.25:
                    lines.append(dict(color=color, pts=pts[[lo,hi]].tolist(),
                                      ends=[bool(lo>2 and np.all(st[max(0,lo-5):lo]==0)),
                                            bool(hi<len(st)-3 and np.all(st[hi+1:hi+6]==0))]))
        if job['zone'] and p.sum()*td.res**2 >= 1.:
            known = [m['pts'] for m in job['marks'] if m['type'] in ('stall_line','divider') and len(m['pts'])==2]
            extra = dict(snap_only=True, known=dict(segs=known, tol_ft=1., ang_deg=6.)) if known else dict(snap_only=True)
            best, rnd, hist = grade.loop(layer, td, color, [], c.get('rounds', 4), 6., 3.5, lambda *x: None, runner, extra)
            if best.get('parts'):
                row = next(r for r in hist if r['round']==rnd)
                families.append(dict(color=color, F=row['self_F'], parts=[list(p.exterior.coords) for p in best['parts']],
                                     marks=[dict(mark_json(m,g), drawn=grade.drawn(m)) for m in best['marks'] if m['kind'] in grade.ZONE]))
    cv.imwrite(str(out/'paint.png'), (np.logical_or(*pp)*255).astype(np.uint8))
    save(out/'trace.json', dict(status='done', lines=lines, families=families, res=td.res, seconds=time.time()-job['started']))


def scan(cfg, work, workers, resume=False):
    c = load(cfg); jobs = plan(c, work)
    def run(job):
        out = work/'boxes'/job['id']; out.mkdir(parents=True, exist_ok=True)
        prior=out/'trace.json'
        if resume and prior.is_file() and load(prior)['status'] in ('done','outside_photo'):
            return
        job['started'] = time.time()
        save(out/'job.json', job)
        with (out/'log.txt').open('w') as log:
            p = subprocess.run(['run-capped','4G','timeout','-k','3','210',sys.executable,'-m',MODULE,
                                'worker',str(cfg),str(out)], stdout=log, stderr=subprocess.STDOUT,
                               env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'))
        if p.returncode:
            save(out/'trace.json', dict(status='failed', error=f'worker exit {p.returncode}', lines=[], families=[]))
        print(job['id'], job['key'], load(out/'trace.json')['status'], flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(run, jobs))


def main():
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['scan','worker','merge','pictures','review'])
    p.add_argument('config',type=Path); p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--resume',action='store_true',help='skip successful boxes in the same scratch/config')
    a = p.parse_args()
    if a.stage == 'worker': worker(load(a.config),load(a.work/'job.json'),a.work)
    elif a.stage == 'scan': scan(a.config.resolve(),a.work.resolve(),a.workers,a.resume)
    elif a.stage == 'merge':
        from .merge import merge
        merge(load(a.config),a.work)
    else:
        from .pictures import pictures, review
        (pictures if a.stage=='pictures' else review)(load(a.config),a.work)


if __name__ == '__main__':
    main()
