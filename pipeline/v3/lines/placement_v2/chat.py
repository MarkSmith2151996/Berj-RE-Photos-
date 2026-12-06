"""Dec 6 own-paint camera selection and straight zone-edge placement."""
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import multiprocessing as mp
import cv2 as cv

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely import union_all

from .fable import bil, statuses, stripe_segments
from .deliver import metrics


def frame(x, z, group):
    q = x.copy()
    q[5] -= z[group]
    return q


_WORKER = None


def _worker_init(model, paths):
    global _WORKER
    cv.setNumThreads(1)
    _WORKER = model, {k:{n:np.load(p,mmap_mode='r') for n,p in layer.items()} for k,layer in paths.items()}


def _pair_job(payload):
    x,z,g,layer = payload
    model,maps = _WORKER
    return model.fit_pair(frame(x,z,g),g,maps[layer])


def select(model, starts, maps, workers=1):
    if workers<=1:
        return _select(model,starts,maps,None)
    with TemporaryDirectory(prefix='placement-maps-') as directory:
        paths={}
        for key,layer in maps.items():
            paths[key]={}
            for field,im in layer.items():
                p=Path(directory)/f'{key}-{field}.npy'; np.save(p,im); paths[key][field]=p
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=_worker_init,initargs=(model,paths)) as executor:
            return _select(model,starts,maps,executor)


def _select(model, starts, maps, executor):
    data = model.data()
    table, best, key = [], None, (-1,)
    pending=[]
    for label, start in starts.items():
        for epoch, (x, z, known) in enumerate(model.relief_rounds(start, data, maps['base']), 1):
            for layer, m in maps.items():
                future = {g:executor.submit(_pair_job,(x,z,g,layer)) for g in model.groups} if executor else None
                pending.append((label,epoch,x,z,known,layer,m,future))
    for label,epoch,x,z,known,layer,m,future in pending:
        fits = {g:f.result() for g,f in future.items()} if future else {g:model.fit_pair(frame(x,z,g),g,m) for g in model.groups}
        rows = model.run(x, z, m, fits)
        own = sum(r['src'].count('paint') for r in rows['rows'].values() if r['own'])
        entry = dict(start=label, round=epoch, exposure=layer, own_lines=own,
                     own_rows=sum(r['own'] for r in rows['rows'].values()),
                     whole_score=model.total(x, z, data, maps['base']), camera=x, relief=z)
        table.append(entry)
        print(label, epoch, layer, own, flush=True)
        rank = (own, layer == 'base', label == 'general', -epoch)
        if rank > key:
            best, key = (entry, x, z, known, rows, m), rank
    entry, x, z, known, rows, m = best
    zones = model.run_zones(x, z, m, {g: p['fit'] for g, p in rows['pairs'].items()})
    entry.update(selected=True, heights_measured=known, **metrics(rows, zones),
                 center_s=statuses(rows, zones)[0].get('center_s'))
    return x, z, rows, zones, m, table


def edge_score(model, xg, a, b, maps):
    d = b - a
    length = np.linalg.norm(d)
    u = d / length
    n = np.array([-u[1], u[0]])
    t = np.arange(.15 * length, .85 * length + 1e-6, .3)
    offsets = np.arange(-2.5, 2.5 + 1e-6, .1)
    q = model.g2p(xg, (a + t[None, :, None] * u + offsets[:, None, None] * n).reshape(-1, 2))
    r = bil(maps['ridge'], q).reshape(len(offsets), -1)
    v = bil(maps['vis'], q).reshape(r.shape) > .5
    profile = np.convolve((r*v).sum(1) / np.maximum(v.sum(1), 1), np.ones(3)/3, 'same')
    k = profile.argmax()
    return offsets[k], profile[k]-np.median(profile), v[len(v)//2].mean(), n


def intersect(a, d, b, e):
    m = np.column_stack([d, -e])
    return None if abs(np.linalg.det(m)) < 1e-6 else a + np.linalg.solve(m, b-a)[0]*d


def replace_edges(poly, lines, ratio):
    q = []
    for i, (a, d) in enumerate(lines):
        p = intersect(*lines[i-1], a, d)
        q.append(a if p is None else p)
    q = np.array(q)
    new, old = Polygon(q), Polygon(poly)
    if new.is_valid and ratio[0] < new.area / max(old.area, 1e-6) < ratio[1] and np.linalg.norm(q-poly, axis=1).max() < 4:
        return q
    return poly


def edges(poly):
    return [(a, b-a) for a, b in zip(poly, np.roll(poly, -1, axis=0))]


def update_zone(zone, model, xf, poly):
    zone['outline_ft'] = poly.tolist()
    zone['outline_px'] = model.g2p(xf, np.vstack([poly, poly[0]])).tolist()
    if zone['stripes_ok']:
        zone['stripes_px'] = [model.g2p(xf, [a, b]).flatten().tolist()
                              for a, b in stripe_segments(poly, zone['stripes'])]


def improve(model, x, z, rows, zones, maps):
    rows, zones = deepcopy((rows, zones))
    peaks, refs = {}, {}
    for name, r in rows['rows'].items():
        xf = frame(x, z, r['pair'])
        peaks[name] = {i:model.paint_offset(xf, a, b, maps, reach=1)[1]
                       for i, ((a,b), s) in enumerate(zip(r['ground'],r['src'])) if s == 'paint'}
        refs.setdefault(r['pair'], []).extend(peaks[name].values())
    p = [v for rr in peaks.values() for v in rr.values()]
    threshold = .45 * np.percentile(p, 75) if p else .10
    for name, r in rows['rows'].items():
        rr = sorted(refs[r['pair']])[-3:]
        r['faint_on_pattern'] = [i for i, v in peaks[name].items() if rr and v < .45*np.mean(rr)]
        r['off_pattern_candidates'] = [i for i in r['indices'] if r['own'] and r['src'][i] != 'paint']
    for h in zones.values():
        xf = frame(x, z, h['pair'])
        poly = np.asarray(h['outline_ft'])
        lines = edges(poly)
        moves = []
        for i, (a, d) in enumerate(lines):
            if np.linalg.norm(d) < 3:
                continue
            o, s, v, n = edge_score(model, xf, a, a+d, maps)
            if v >= .5 and s >= threshold and abs(o) <= 2.4:
                lines[i] = a+o*n, d
                moves.append((i, o, s))
        q = replace_edges(poly, lines, (.65, 1.5))
        h['edge_snap'] = dict(moves=moves, accepted=q is not poly)
        update_zone(h, model, xf, q)
        candidates = []
        lines = edges(q)
        for i, (a, d) in enumerate(lines):
            if np.linalg.norm(d) < 3:
                continue
            for rid, r in rows['rows'].items():
                if r['pair'] != h['pair']:
                    continue
                for j, (A, B) in enumerate(np.asarray(r['ground'])):
                    v = (B-A)/np.linalg.norm(B-A)
                    angle = np.degrees(np.arccos(np.clip(abs(d@v)/np.linalg.norm(d),0,1)))
                    gap = abs((a+d/2-A) @ [-v[1],v[0]])
                    if angle < 10 and gap < 3:
                        candidates.append((gap, i, rid, j, A, v))
        if candidates:
            gap, i, rid, j, A, v = min(candidates, key=lambda c:c[0])
            lines[i] = A,v
            attached = replace_edges(q, lines, (.7, 1.4))
            h['chat_attach'] = dict(gap_ft=gap, edge=i, row=rid, line=j, accepted=attached is not q)
            update_zone(h, model, xf, attached)
    return rows, zones


def trim_for_replay(rows, zones):
    """Chat-test in-zone trim, separate from the full lines the template fits to."""
    display = deepcopy(rows)
    obstacles = union_all([Polygon(h['outline_px']).buffer(-3) for h in zones.values()])
    for r in display['rows'].values():
        strokes, sources, scales, edits = [], [], [], []
        for i, (p, s, f) in enumerate(zip(r['px'], r['src'], r['ft_per_px'])):
            line = LineString(np.asarray(p).reshape(2,2))
            if line.intersection(obstacles).length > .6*line.length:
                edits.append((i,'drop')); continue
            rest = line.difference(obstacles)
            if rest.length < line.length - 1e-5:
                edits.append((i,'trim'))
                rest = max((g for g in getattr(rest,'geoms',[rest]) if g.geom_type=='LineString'),key=lambda g:g.length,default=LineString())
            if rest.is_empty: continue
            strokes.append(np.array(rest.coords)[[0,-1]].flatten().tolist()); sources.append(s); scales.append(f)
        r.update(px=strokes,src=sources,ft_per_px=scales,n=len(strokes),chat_zone_trim=edits)
    return display
