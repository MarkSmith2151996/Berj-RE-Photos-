"""Whole-lot autotrace (RE-061): overlapping sectors over the lot, RE-059's self-grading tracer in each, pieces
joined across sector edges, cross-checked against an aerial trace, every joined zone refit in its own box and kept or
flagged by its self-grade, then painted with RE-058's renderer.

  python -m pipeline.v3.lines.autotrace.lot --photo original.jpg --camera loop.json --map map.png \\
      --wires wires_layer.png --objects standing_objects_layer.png --lot lot.png --trace trace.json \\
      --marks RE-058/marks.json --slab slab_v2.png --objects-alpha objects_alpha_v2.png \\
      [--paint-pavement det_photo.png] [--spots "Z2;Z19;Z22,Z23"] --out OUT [--workers 12]

The aerial trace is only an input: rerunning with another trace.json in the same schema (RE-054's, RE-060's) is the
same command with a different --trace and --out. Stages (each resumable from OUT/progress.json; --stages to pick):

plan      known lines (row dividers and stall lines of the trace, placed with the camera map) and the sector layout.
          Measured from the trace's own rows: stall pitch, double-row depth (the furthest stall-line ends on both
          sides of a divider), largest striped-zone length. Sectors are squares in ground feet laid on the lot mask,
          stepping one double row; each side is the step plus the largest zone length, so neighbours overlap by at
          least that length and every zone fits whole inside some sector. Far rows get fewer photo pixels per sector
          on their own, because the squares are in feet.
scan      the tracer in every sector as a child process (one sector per process; --workers at a time; capped from
          outside with run-capped and a CPU range). Known lines may be outline sides but never stripes. Several
          stripe families per colour: after a zone is traced its stripe paint is set aside and the next is looked for.
join      zone pieces from all sectors merged into one shape when they overlap or touch and share the stripe grid
          (angle, spacing) within a small tolerance; then compared with the aerial zone list: found by both, scan
          only, aerial only with the reason (out of frame, hidden under a vehicle, or not detected in clear view).
refit     the tracer again on a tight box around each joined shape; the family that covers the shape is graded:
          kept when its self F >= --keep-f (0.83 by default, RE-059's measured line between broken and good traces),
          flagged otherwise. Hidden spans stay flagged and are never filled.
paint     RE-058-format marks: RE-058's stall lines, dividers and arrows unchanged; every zone, wedge and handicap mark
          replaced by the kept autotrace marks (flagged zones and hidden spans left out); rendered with
          `python -m pipeline.v3.lines.natural render` onto the slab.
pictures  whole-lot trace over the original (kept / flagged / hidden, sector lines faint), painted result, and
          original | trace | painted at 4x for each --spots entry (aerial zone ids, ';' between spots).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

STRIPED = ('end_triangle', 'small_v', 'access_aisle', 'curb_zone', 'unrecognised')   # aerial zone types with lines
STAGES = ('plan', 'scan', 'join', 'refit', 'paint', 'pictures')
ZONE_TYPES_REPLACED = ('stripe', 'zone_edge', 'small_v', 'stub', 'ada_symbol')        # RE-058 types autotrace replaces


# ------------------------------------------------------------------ small helpers

def jload(p): return json.loads(Path(p).read_text())


def jsave(p, d):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(d, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    os.replace(tmp, p)


class Progress:
    """OUT/progress.json: stage states and per-job states; every update is written at once (restartable)."""

    def __init__(self, out):
        self.path = Path(out) / 'progress.json'
        self.d = jload(self.path) if self.path.exists() else dict(stages={}, jobs={}, started=time.time())

    def save(self): jsave(self.path, self.d)

    def stage(self, name, **kw):
        self.d['stages'].setdefault(name, {}).update(kw); self.save()

    def done(self, name): return self.d['stages'].get(name, {}).get('status') == 'done'

    def job(self, key, **kw):
        self.d['jobs'].setdefault(key, {}).update(kw); self.save()


def aerial_to_ft(trace):
    H = np.asarray(trace['overhead']['to_feet'], float)

    def f(p):
        p = np.asarray(p, float).reshape(-1, 2); q = np.c_[p, np.ones(len(p))] @ H.T; return q[:, :2] / q[:, 2:3]
    return f


# ------------------------------------------------------------------ plan

def measure_rows(trace):
    """Known lines (ground ft) and the row measurements: stall pitch, double-row depth, largest striped zone."""
    f = aerial_to_ft(trace)
    segs, pitches, depths, divs = [], [], [], []
    for r in trace.get('rows', []):
        d = f(r['divider']) if r.get('divider') else None
        if d is not None and np.linalg.norm(d[1] - d[0]) > 1e-6:
            segs.append(d.tolist()); divs.append(d.tolist())
        sl = [f(s) for s in r.get('stall_lines', []) if len(s) >= 2]
        for s in sl: segs.append(s[[0, -1]].tolist())
        if d is None or len(sl) < 2: continue
        u = (d[1] - d[0]) / np.linalg.norm(d[1] - d[0]); n = np.array([-u[1], u[0]])
        mids = np.sort([(s.mean(axis=0) - d[0]) @ u for s in sl])
        gaps = np.diff(mids); gaps = gaps[gaps > 1e-3]
        if len(gaps): pitches.append(float(np.median(gaps)))
        offs = np.concatenate([(s - d[0]) @ n for s in sl])
        if r.get('kind') == 'double' and offs.min() < 0 < offs.max(): depths.append(float(offs.max() - offs.min()))
    zones = []
    for z in trace.get('zones', []):
        if z.get('type') not in STRIPED or len(z.get('outline', [])) < 3: continue
        p = f(z['outline'])
        zones.append(dict(id=z['id'], type=z['type'], color=z.get('color'), row=z.get('row'), poly=p.round(3).tolist(),
                          length_ft=round(float(max(np.linalg.norm(a - b) for a, b in combinations(p, 2))), 2),
                          stripe_angle_deg=z.get('stripe_angle_deg'), note=z.get('note', '')))
    return dict(known_segs=segs, dividers=divs, stall_pitch_ft=float(np.median(pitches)) if pitches else None,
                double_row_ft=float(np.median(depths)) if depths else None,
                zone_max_ft=max([z['length_ft'] for z in zones] or [0.]), zones=zones)


def plan(a, prog, log=print):
    import cv2 as cv
    from ..natural.ground import Ground
    from . import paint
    trace = jload(a.trace); ground = Ground.load(a.camera)
    H, W = cv.imread(str(a.photo), cv.IMREAD_UNCHANGED).shape[:2]
    lot = cv.imread(str(a.lot), cv.IMREAD_UNCHANGED); lot = lot[..., -1] if lot.ndim == 3 else lot
    if lot.shape != (H, W): lot = cv.resize(lot, (W, H), interpolation=cv.INTER_NEAREST)
    M = measure_rows(trace)
    step = a.sector_step or M['double_row_ft']
    overlap = a.sector_overlap or M['zone_max_ft']
    if not step: raise SystemExit('no double row in the trace to size sectors: pass --sector-step')
    side = step + overlap
    # lot extent on the ground
    ys, xs = np.nonzero(lot[::8, ::8] > 0); g = ground.to_ground(np.c_[xs * 8, ys * 8])
    lo, hi = g.min(axis=0), g.max(axis=0)
    nx = int(np.ceil(max(hi[0] - lo[0] - side, 0) / step)) + 1; ny = int(np.ceil(max(hi[1] - lo[1] - side, 0) / step)) + 1
    ox = lo[0] - (nx * step + overlap - (hi[0] - lo[0])) / 2; oy = lo[1] - (ny * step + overlap - (hi[1] - lo[1])) / 2
    sectors = []
    for j in range(ny):
        for i in range(nx):
            box = [ox + i * step, oy + j * step, ox + i * step + side, oy + j * step + side]
            q = ground.to_photo([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]])
            m = np.zeros((H // 8 + 1, W // 8 + 1), np.uint8)
            cv.fillPoly(m, [np.rint(q / 8).astype(np.int32)], 1)
            inside = m[:H // 8, :W // 8] > 0
            n_in = int(inside.sum())
            if not n_in: continue
            lot_share = float((lot[::8, ::8][:inside.shape[0], :inside.shape[1]][inside] > 0).mean())
            if lot_share < a.min_lot_share: continue
            roi = paint.roi_of_box(ground, box, (H, W))
            sectors.append(dict(id=f'S{j:02d}{i:02d}', box=[round(v, 3) for v in box], roi=[int(v) for v in roi],
                                photo_quad=q.round(1).tolist(), lot_share=round(lot_share, 3)))
    known_tol = M['stall_pitch_ft'] / 4 if M['stall_pitch_ft'] else 2.0
    doc = dict(measured=dict(stall_pitch_ft=M['stall_pitch_ft'], double_row_ft=M['double_row_ft'], zone_max_ft=M['zone_max_ft']),
               sector=dict(step_ft=step, overlap_ft=overlap, side_ft=side, rule='step = one double row; side = step + largest '
                           'traced zone length (overlap >= largest zone)', min_lot_share=a.min_lot_share),
               known=dict(segs=M['known_segs'], tol_ft=round(known_tol, 3), ang_deg=a.known_ang,
                          rule='tol = a quarter of the measured stall pitch'),
               dividers=M['dividers'], zones=M['zones'], sectors=sectors, photo_size=[W, H], trace=str(a.trace))
    jsave(Path(a.out) / 'plan.json', doc)
    log(f"plan: pitch {M['stall_pitch_ft']:.2f} ft, double row {M['double_row_ft']:.1f} ft, largest zone {M['zone_max_ft']:.1f} ft"
        f" -> {len(sectors)} sectors of {side:.1f} ft stepping {step:.1f} ft; {len(M['known_segs'])} known lines, "
        f"{len(M['zones'])} aerial striped zones")
    prog.stage('plan', status='done', sectors=len(sectors))
    return doc


# ------------------------------------------------------------------ one box (child process)

def _crosses(seg, box, margin=0.):
    from shapely.geometry import LineString, box as sbox
    return LineString(seg).intersects(sbox(box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin))


def trace_box(job, log=print):
    """Trace one ground box with several stripe families per colour; returns a JSON-able result."""
    import cv2 as cv
    cv.setNumThreads(1)
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from ..natural.ground import Ground
    from ..natural.render import read_map
    from . import grade as gr, paint, shape as sh, trace as tr
    from .__main__ import mark_json
    t0 = time.time()
    if job.get('fixes') is not None: tr.FIXES.clear(); tr.FIXES.update(job['fixes'])
    photo = cv.imread(job['photo']); ground = Ground.load(job['camera'])
    cls_map = read_map(job['map']) if job.get('map') else None
    rd = lambda p: cv.imread(p, cv.IMREAD_UNCHANGED) if p else None
    wires, objects = rd(job.get('wires')), rd(job.get('objects'))
    box = tuple(job['box']); res = job.get('res', .05); bar, low = job.get('bar', 6.), job.get('low', 3.5)
    roi = paint.roi_of_box(ground, box, photo.shape)
    blocked = paint.blocked_masks(roi, cls_map, wires, objects)
    det = paint.detect(photo, ground, roi, blocked, soft_wires='soft_wires' in tr.FIXES)
    del photo
    td = sh.TopDown(box, res)
    priors = [np.asarray(s, float) for s in job.get('priors', []) if _crosses(s, box, 2.)]
    kn = job.get('known')
    extra = dict(snap_only=True)
    if kn:
        extra['known'] = dict(segs=[s for s in kn['segs'] if _crosses(s, box, kn['tol_ft'])], tol_ft=kn['tol_ft'], ang_deg=kn['ang_deg'])
    fams = []
    for colour in ('yellow', 'blue'):
        L = sh.ground_layers(det, colour, ground, td, None)
        for k in range(job.get('families', 3)):
            n_paint = float(sh.paint_px(L, bar, colour).sum() * res ** 2)
            if n_paint < 1.0: break
            ref = sh.PhotoRefiner(det, colour, ground, z_min=low)
            best, r_best, hist = gr.loop(L, td, colour, priors, job.get('rounds', 8), bar, low, lambda *x: None, ref, extra)
            if best.get('family_angle') is None or not best['parts']: break
            row = next(h for h in hist if h['round'] == r_best)
            marks = [dict(mark_json(m, ground), drawn=gr.drawn(m)) for m in best['marks'] if m['kind'] in gr.ZONE]
            fits = [None if f is None else dict(angle=f[0], spacing=f[1], phase=f[2], offsets=[float(o) for o in f[3]])
                    for f in best.get('fits', [])]
            fams.append(dict(colour=colour, family=k, best_round=r_best, family_angle=best['family_angle'],
                             self=dict(P=row['self_precision'], R=row['self_recall'], F=row['self_F']),
                             box_zone_recall=row.get('zone_recall'), rounds=len(hist), paint_ft2=round(n_paint, 1),
                             parts=[np.asarray(p.exterior.coords).round(3).tolist() for p in best['parts']],
                             fits=fits, marks=marks, junctions=best.get('junctions', [])))
            # set this zone's stripe paint aside (its interior and its stripe-family paint) and look for the next zone
            Z = np.zeros((td.h, td.w), np.uint8)
            inner = unary_union(best['parts']).buffer(-sh.BAND_FT)
            for g in getattr(inner, 'geoms', [inner]):
                if g.is_empty or g.geom_type != 'Polygon': continue
                cv.fillPoly(Z, [np.rint(td.to_px(np.asarray(g.exterior.coords))).astype(np.int32)], 1)
            Z = (Z > 0) | (cv.dilate(best['FP'].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            L = dict(L, z=np.where(Z, 0, L['z']).astype(np.float32), z_soft=np.where(Z, 0, L['z_soft']).astype(np.float32))
    return dict(box=list(box), roi=[int(v) for v in roi], seconds=round(time.time() - t0, 1), families=fams,
                fixes=sorted(tr.FIXES), known_in_box=len(extra.get('known', {}).get('segs', [])), priors_in_box=len(priors))


def child_main(job_path):
    job = jload(job_path)
    try:
        res = trace_box(job)
        res['status'] = 'done'
    except Exception as e:      # recorded, the parent carries on with the other boxes
        import traceback
        res = dict(status='failed', error=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-2000:])
    jsave(job['result'], res)


def run_jobs(jobs, prog, workers, log=print, tag='scan', timeout=None, retry_timeouts=False):
    """Run box jobs as child processes, `workers` at a time; skip jobs whose result for the same box is already done
    (or timed out, unless `retry_timeouts`). A job running longer than `timeout` seconds is stopped and recorded as
    timed out (run it again with --retry-timeouts and a longer --job-timeout)."""
    todo = []
    for j in jobs:
        r = Path(j['result'])
        d = jload(r) if r.exists() else {}
        ok = {'done'} | ({'timeout'} if not retry_timeouts else set())
        if d.get('status') in ok and np.allclose(d.get('box', [0] * 4), j['box'], atol=1e-3):
            prog.job(j['key'], status=d['status']); continue
        todo.append(j)
    log(f'{tag}: {len(jobs) - len(todo)} done before, {len(todo)} to run with {workers} workers')
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    running = {}; t0 = time.time(); n_done = 0
    while todo or running:
        while todo and len(running) < workers:
            j = todo.pop(0); Path(j['job']).parent.mkdir(parents=True, exist_ok=True); jsave(j['job'], j)
            lf = open(Path(j['job']).with_suffix('.log'), 'w')
            p = subprocess.Popen([sys.executable, '-m', 'pipeline.v3.lines.autotrace.lot', '--job', j['job']],
                                 stdout=lf, stderr=subprocess.STDOUT, env=env)
            running[j['key']] = (p, j, time.time(), lf); prog.job(j['key'], status='running', started=time.time())
        time.sleep(1.0)
        for key, (p, j, ts, lf) in list(running.items()):
            if p.poll() is None:
                if not timeout or time.time() - ts < timeout: continue
                p.kill(); p.wait(); jsave(j['result'], dict(status='timeout', error=f'stopped after {timeout:.0f}s', box=j['box']))
            lf.close(); del running[key]; n_done += 1
            r = jload(j['result']) if Path(j['result']).exists() else dict(status='failed', error=f'exit {p.returncode}')
            prog.job(key, status=r.get('status', 'failed'), seconds=round(time.time() - ts, 1),
                     families=len(r.get('families', [])), error=r.get('error'))
            log(f"{tag}: {key} {r.get('status')} in {time.time() - ts:.0f}s, {len(r.get('families', []))} zone(s) "
                f"[{n_done}/{n_done + len(todo) + len(running)}; {time.time() - t0:.0f}s]")


def base_job(a, plan_doc):
    return dict(photo=str(a.photo), camera=str(a.camera), map=str(a.map) if a.map else None,
                wires=str(a.wires) if a.wires else None, objects=str(a.objects) if a.objects else None,
                known=plan_doc['known'], priors=plan_doc['dividers'], bar=a.bar, low=a.low,
                fixes=sorted(a.fixes_set))


def scan(a, prog, plan_doc, log=print):
    out = Path(a.out); jobs = []
    for s in plan_doc['sectors']:
        jobs.append(dict(base_job(a, plan_doc), key=f"scan/{s['id']}", box=s['box'], res=a.scan_res, rounds=a.scan_rounds,
                         families=a.families, job=str(out / 'sectors' / f"{s['id']}.job.json"),
                         result=str(out / 'sectors' / f"{s['id']}.json")))
    prog.stage('scan', status='running', jobs=len(jobs)); t0 = time.time()
    run_jobs(jobs, prog, a.workers, log, 'scan', a.job_timeout, a.retry_timeouts)
    failed = [j['key'] for j in jobs if jload(j['result']).get('status') != 'done']
    prog.stage('scan', status='done' if not failed else 'partial', failed=failed, seconds=round(time.time() - t0, 1))


# ------------------------------------------------------------------ join and cross-check

def _poly(parts):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    ps = [Polygon(p).buffer(0) for p in parts if len(p) >= 4]
    return unary_union([p for p in ps if not p.is_empty]) if ps else Polygon()


def _grid(fam):
    """(stripe angle deg, spacing ft) of a family: area-weighted over its parts' fits."""
    fits = [f for f in fam.get('fits', []) if f]
    if not fits: return fam.get('family_angle'), None
    return float(np.median([f['angle'] for f in fits])), float(np.median([f['spacing'] for f in fits]))


def _adiff(a, b):
    x = abs(a - b) % 180; return min(x, 180 - x)


def join(a, prog, plan_doc, log=print):
    """Merge sector pieces into joined shapes and compare them with the aerial zone list."""
    import cv2 as cv
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from ..natural.ground import Ground
    from ..natural.render import read_map
    out = Path(a.out); ground = Ground.load(a.camera)
    lot_share = LotShare(a, plan_doc, ground); frame = Frame(a, plan_doc, ground)
    pieces = []
    for s in plan_doc['sectors']:
        r = out / 'sectors' / f"{s['id']}.json"
        if not r.exists(): continue
        d = jload(r)
        for f in d.get('families', []):
            poly = frame(_poly(f['parts']))
            if poly.is_empty or poly.area < 1.: continue
            ang, sp = _grid(f)
            pieces.append(dict(sector=s['id'], colour=f['colour'], family=f['family'], self=f['self'], angle=ang, spacing=sp,
                               poly=poly, area=poly.area, lot=lot_share(poly)))
    cand = [p for p in pieces if p['self']['F'] >= a.candidate_f and p['lot'] >= a.min_lot]
    log(f'join: {len(pieces)} zone pieces from the sectors, {len(cand)} with self F >= {a.candidate_f} and at least '
        f'{a.min_lot:.0%} on the lot')
    # union-find over pieces: same colour, overlapping or touching, same stripe grid within tolerance
    par = list(range(len(cand)))
    find = lambda i: i if par[i] == i else find(par[i])
    for i, j in combinations(range(len(cand)), 2):
        p, q = cand[i], cand[j]
        if p['colour'] != q['colour']: continue
        if p['poly'].distance(q['poly']) > a.join_tol: continue
        inter = p['poly'].intersection(q['poly']).area; small = min(p['area'], q['area'])
        same_grid = (p['angle'] is not None and q['angle'] is not None and _adiff(p['angle'], q['angle']) <= a.join_ang
                     and p['spacing'] and q['spacing'] and abs(p['spacing'] - q['spacing']) <= a.join_sp * max(p['spacing'], q['spacing']))
        if same_grid or inter >= .5 * small: par[find(i)] = find(j)
    groups = {}
    for i in range(len(cand)): groups.setdefault(find(i), []).append(i)
    shapes = []
    for k, idx in enumerate(sorted(groups.values(), key=lambda g: -max(cand[i]['area'] for i in g))):
        u = unary_union([cand[i]['poly'] for i in idx]).buffer(0)
        best = max(idx, key=lambda i: cand[i]['self']['F'])
        shapes.append(dict(id=f'J{k:03d}', colour=cand[best]['colour'], poly=u, area=round(u.area, 1), lot=round(lot_share(u), 3),
                           angle=cand[best]['angle'], spacing=cand[best]['spacing'],
                           pieces=[dict(sector=cand[i]['sector'], family=cand[i]['family'], F=cand[i]['self']['F'],
                                        area=round(cand[i]['area'], 1)) for i in idx]))
    # cross-check with the aerial zones
    photo_hw = plan_doc['photo_size'][::-1]
    cls_map = read_map(a.map) if a.map else None
    rows = []
    for z in plan_doc['zones']:
        zp = Polygon(z['poly']).buffer(0)
        hits = []
        for s in shapes:
            if s['poly'].distance(zp) > a.match_buf: continue
            inter = s['poly'].intersection(zp.buffer(a.match_buf)).area
            share = inter / max(min(s['area'], zp.area), 1e-6)
            if share >= a.match_share: hits.append((share, s['id']))
        hits.sort(reverse=True)
        why = None
        if not hits: why = aerial_only_reason(zp, ground, photo_hw, cls_map, a.reason_share)
        rows.append(dict(id=z['id'], type=z['type'], color=z['color'], found_by='both' if hits else 'aerial_only',
                         shapes=[h[1] for h in hits], reason=why))
    for s in shapes:
        s['aerial'] = [r['id'] for r in rows if s['id'] in r['shapes']]
        s['found_by'] = 'both' if s['aerial'] else 'scan_only'
    doc = dict(params=dict(candidate_f=a.candidate_f, min_lot=a.min_lot, join_tol_ft=a.join_tol, join_ang_deg=a.join_ang, join_sp=a.join_sp,
                           match_buf_ft=a.match_buf, match_share=a.match_share),
               pieces=len(pieces), candidates=len(cand),
               shapes=[dict({k: v for k, v in s.items() if k != 'poly'}, poly=_coords(s['poly'])) for s in shapes],
               aerial=rows)
    jsave(out / 'join.json', doc)
    log(f"join: {len(shapes)} joined shapes; aerial zones found by both {sum(r['found_by'] == 'both' for r in rows)}, "
        f"aerial only {sum(r['found_by'] == 'aerial_only' for r in rows)}; scan only {sum(s['found_by'] == 'scan_only' for s in shapes)}")
    prog.stage('join', status='done', shapes=len(shapes))
    return doc


class Frame:
    """Ground footprint of the photo frame below the lot's top row (above it the ground can run to the horizon).
    Zone parts are clipped to it: a face that runs out of the picture has no paint to check there."""

    def __init__(self, a, plan_doc, ground):
        import cv2 as cv
        from shapely.geometry import Polygon
        lot = cv.imread(str(a.lot), cv.IMREAD_UNCHANGED); lot = lot[..., -1] if lot.ndim == 3 else lot
        W, H = plan_doc['photo_size']
        ys = np.nonzero((lot > 0).any(axis=1))[0]
        top = max(0., ys.min() * H / lot.shape[0] - .02 * H) if len(ys) else 0.
        n = 64; xs = np.linspace(0, W, n); yv = np.linspace(top, H, n)
        ring = np.vstack([np.c_[xs, np.full(n, top)], np.c_[np.full(n, W), yv], np.c_[xs[::-1], np.full(n, H)],
                          np.c_[np.zeros(n), yv[::-1]]])
        self.poly = Polygon(ground.to_ground(ring)).buffer(0)

    def __call__(self, g):
        return g.intersection(self.poly).buffer(0)


class LotShare:
    """Share of a ground polygon's photo area that lies on the lot mask (paint on roofs, kerbs, windows and the street
    outside the lot is not a lot zone)."""

    def __init__(self, a, plan_doc, ground):
        import cv2 as cv
        lot = cv.imread(str(a.lot), cv.IMREAD_UNCHANGED); lot = lot[..., -1] if lot.ndim == 3 else lot
        W, H = plan_doc['photo_size']
        if lot.shape != (H, W): lot = cv.resize(lot, (W, H), interpolation=cv.INTER_NEAREST)
        self.lot4 = lot[::4, ::4] > 0; self.g = ground

    def __call__(self, poly):
        import cv2 as cv
        m = np.zeros(self.lot4.shape, np.uint8)
        for c in _coords(poly):
            cv.fillPoly(m, [np.rint(self.g.to_photo(c) / 4).astype(np.int32)], 1)
        n = int(m.sum())
        return float((self.lot4 & (m > 0)).sum()) / n if n else 0.


def _coords(g):
    if g.is_empty: return []
    if g.geom_type == 'Polygon': return [np.asarray(g.exterior.coords).round(3).tolist()]
    return [np.asarray(p.exterior.coords).round(3).tolist() for p in g.geoms if p.geom_type == 'Polygon']


def aerial_only_reason(zp, ground, photo_hw, cls_map, share=.5):
    """Why a zone of the aerial trace was not found: out of frame, hidden under a vehicle, or not detected in clear view.
    Shares are of the zone's area in the photo."""
    import cv2 as cv
    H, W = photo_hw
    q = ground.to_photo(np.asarray(zp.exterior.coords))
    x0, y0 = np.floor(q.min(axis=0)).astype(int) - 2; x1, y1 = np.ceil(q.max(axis=0)).astype(int) + 2
    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh <= 0: return dict(reason='out of frame', in_frame=0.)
    m = np.zeros((bh, bw), np.uint8); cv.fillPoly(m, [np.rint(q - [x0, y0]).astype(np.int32)], 1)
    tot = max(int(m.sum()), 1)
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    inframe = m[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] if cx1 > cx0 and cy1 > cy0 else np.zeros((0, 0), np.uint8)
    in_share = float(inframe.sum()) / tot
    if in_share < share: return dict(reason='out of frame', in_frame=round(in_share, 2))
    veh = 0.
    if cls_map is not None and inframe.size:
        c = cls_map[cy0:cy1, cx0:cx1]
        vm = (c == 2) if c.ndim == 2 else np.all(c[..., :3] == (255, 0, 255), axis=-1)
        veh = float((vm & (inframe > 0)).sum()) / max(float(inframe.sum()), 1)
    if veh >= share: return dict(reason='hidden under a vehicle', in_frame=round(in_share, 2), vehicle=round(veh, 2))
    return dict(reason='not detected in clear view', in_frame=round(in_share, 2), vehicle=round(veh, 2))


# ------------------------------------------------------------------ refit and grade

def pick_zones(cands, candidate_f, min_stripes, overlap=.3):
    """Zones of one joined shape from its candidate traces (dicts with 'f' = traced family, 'fp' = its ground polygon).
    One shape can hold several zones, because neighbours in a row share a stripe grid. Candidates that are still a
    stripe family (at least `min_stripes` stripes drawn) come first, best self F first; every such candidate at or
    above `candidate_f` that does not overlap one already taken is added. Without any, the single best is returned
    (to be flagged). Adds 'stripes' and 'full' to each candidate."""
    for c in cands:
        c['stripes'] = sum(1 for m in c['f']['marks'] if m['drawn'] and m['kind'] == 'stripe')
        c['full'] = c['stripes'] >= min_stripes
    order = sorted(cands, key=lambda c: (not c['full'], -c['f']['self']['F']))
    taken = []
    for c in order:
        if taken and (c['f']['self']['F'] < candidate_f or not c['full']): break
        if any(c['fp'].intersection(t['fp']).area >= overlap * min(c['fp'].area, t['fp'].area) for t in taken): continue
        taken.append(c)
    return taken


def refit(a, prog, plan_doc, join_doc, log=print):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    out = Path(a.out); jobs = []; by_shape = {}
    aerial = {z['id']: Polygon(z['poly']).buffer(0) for z in plan_doc['zones']}
    for s in join_doc['shapes']:
        poly = unary_union([Polygon(p).buffer(0) for p in s['poly']])
        m0 = max(s.get('spacing') or 0., 1.0) + 1.0         # one stripe spacing plus a foot around the shape
        # the scan pieces may hold only part of a zone: the box also takes in the aerial zones the shape matched, so
        # the zone's whole outline lies inside it (the aerial outline only sizes the box, it is never traced). A shape
        # over two or more aerial zones (neighbours in a row joined through a shared grid) is traced in one box per
        # zone: one box over all of them is too large for the tracer.
        zs = [z for z in s['aerial'] if z in aerial]
        regions = ([(z, unary_union([aerial[z], poly.intersection(aerial[z].buffer(m0))]).buffer(0)) for z in zs]
                   if len(zs) >= 2 else [(None, unary_union([poly] + [aerial[z] for z in zs]).buffer(0))])
        for zid, reg in regions:
            x0, y0, x1, y1 = reg.bounds
            # the tracer's result moves with the amount of paint around the shape, so the shape is traced in boxes
            # of 1, 2 and 3 margins and the tracer's own grade picks among them (never a key)
            for k in a.refit_margins:
                m = m0 * k; key = f"{s['id']}_m{k}" if zid is None else f"{s['id']}_{zid}_m{k}"
                j = dict(base_job(a, plan_doc), key=f"refit/{key}", box=[x0 - m, y0 - m, x1 + m, y1 + m], res=a.res,
                         rounds=a.rounds, families=2, margin_ft=round(m, 2), zone_box=zid,
                         job=str(out / 'refit' / f"{key}.job.json"), result=str(out / 'refit' / f"{key}.json"))
                jobs.append(j); by_shape.setdefault(s['id'], []).append(j)
    prog.stage('refit', status='running', jobs=len(jobs)); t0 = time.time()
    run_jobs(jobs, prog, a.workers, log, 'refit', a.job_timeout, a.retry_timeouts)
    from ..natural.ground import Ground
    lot_share = LotShare(a, plan_doc, Ground.load(a.camera)); frame = Frame(a, plan_doc, Ground.load(a.camera))
    aer = [(z['id'], aerial[z['id']]) for z in plan_doc['zones']]

    def aerial_of(fp):           # the join's matching rule, per traced zone
        hits = []
        for zid, zp in aer:
            if fp.distance(zp) > a.match_buf: continue
            if fp.intersection(zp.buffer(a.match_buf)).area / max(min(fp.area, zp.area), 1e-6) >= a.match_share: hits.append(zid)
        return hits
    rows = []
    for s in join_doc['shapes']:
        shape = unary_union([Polygon(p).buffer(0) for p in s['poly']])
        near = unary_union([shape] + [aerial[z] for z in s['aerial'] if z in aerial]).buffer(a.match_buf)
        cands, statuses = [], []
        for j in by_shape[s['id']]:
            r = jload(j['result']) if Path(j['result']).exists() else dict(status='failed')
            statuses.append(r.get('status'))
            for f in r.get('families', []):
                if f['colour'] != s['colour']: continue
                fp = frame(_poly(f['parts']))
                if fp.is_empty or lot_share(fp) < a.min_lot: continue
                if fp.intersection(near).area < .5 * fp.area: continue      # a zone outside this shape
                cands.append(dict(f=f, fp=fp, margin=j['margin_ft'], source='refit'))
        # the scan's own traces of this shape stay candidates: a refit never makes a zone worse than its scan
        for pc in s['pieces']:
            r = jload(out / 'sectors' / f"{pc['sector']}.json")
            f = next((f for f in r.get('families', []) if f['colour'] == s['colour'] and f['family'] == pc['family']), None)
            if f is None: continue
            fp = frame(_poly(f['parts']))
            if not fp.is_empty: cands.append(dict(f=f, fp=fp, margin=None, source=f"scan {pc['sector']}"))
        taken = pick_zones(cands, a.candidate_f, a.min_stripes)
        tries = [(c['source'], c['margin'], round(c['f']['self']['F'], 3)) for c in cands]
        if not taken:
            rows.append(dict(id=s['id'], colour=s['colour'], aerial=s['aerial'], shape=s['id'], scan_area=s['area'],
                             refit_status=statuses, tries=tries, decision='flagged', F=None,
                             why='refit found no stripe family of this colour on the lot covering the shape'))
            continue
        for k, c in enumerate(taken):
            f, fp = c['f'], c['fp']
            hidden = sum(1 for m in f['marks'] if any(sp['status'] in ('hidden', 'out') for sp in m['spans']) and m['drawn'])
            row = dict(id=s['id'] + ('' if len(taken) == 1 else 'abcdefghijklmnopqrstuvwxyz'[k]), colour=s['colour'],
                       aerial=aerial_of(fp), shape=s['id'], scan_area=s['area'], refit_status=statuses, tries=tries,
                       source=c['source'], margin_ft=c['margin'], F=f['self']['F'], P=f['self']['P'], R=f['self']['R'],
                       family=f['family'], area=round(fp.area, 1), parts=f['parts'], marks=f['marks'],
                       drawn=sum(1 for m in f['marks'] if m['drawn']), marks_with_hidden_spans=hidden,
                       grid=_grid(f), best_round=f['best_round'])
            row['stripes'] = c['stripes']
            # kept: graded at or above the keep line and still a stripe family (at least --min-stripes stripes drawn)
            row['decision'] = 'kept' if f['self']['F'] >= a.keep_f and c['full'] else 'flagged'
            row['why'] = (f"self F {f['self']['F']:.3f} >= {a.keep_f}, {c['stripes']} stripes" if row['decision'] == 'kept'
                          else f"self F {f['self']['F']:.3f} < {a.keep_f}" if f['self']['F'] < a.keep_f
                          else f"only {c['stripes']} stripe(s) drawn (a striped zone has at least {a.min_stripes})")
            rows.append(row)
    # the same zone traced from two joined shapes: keep the better graded copy
    order = sorted(range(len(rows)), key=lambda i: -(rows[i].get('F') or -1))
    taken = []
    for i in order:
        r = rows[i]
        if not r.get('parts'): continue
        p = _poly(r['parts'])
        dup = next((t for t in taken if rows[t]['colour'] == r['colour'] and
                    p.intersection(_poly(rows[t]['parts'])).area >= .5 * min(p.area, _poly(rows[t]['parts']).area)), None)
        if dup is not None:
            r['decision'] = 'duplicate'; r['why'] = f"same zone as {rows[dup]['id']}"
            rows[dup]['aerial'] = sorted(set(rows[dup]['aerial']) | set(r['aerial']))
        else:
            taken.append(i)
    for r in rows: r['found_by'] = 'both' if r['aerial'] else 'scan_only'
    # the aerial cross-check again, against the final traces
    from ..natural.render import read_map
    cls_map = read_map(a.map) if a.map else None; ground = Ground.load(a.camera)
    check = []
    for zid, zp in aer:
        hits = [r['id'] for r in rows if r['decision'] in ('kept', 'flagged') and zid in r['aerial']]
        jz = next((x for x in join_doc['aerial'] if x['id'] == zid), {})
        why = None if hits else aerial_only_reason(zp, ground, plan_doc['photo_size'][::-1], cls_map, a.reason_share)
        if why is not None and jz.get('found_by') == 'both':
            why = dict(why, note='the scan found paint here, but no refit or scan trace of it passed the candidate line')
        check.append(dict(id=zid, found_by='both' if hits else 'aerial_only', zones=hits, reason=why))
    jsave(out / 'zones.json', dict(keep_f=a.keep_f, candidate_f=a.candidate_f, min_stripes=a.min_stripes, zones=rows,
                                   aerial=check))
    n = {k: sum(r['decision'] == k for r in rows) for k in ('kept', 'flagged', 'duplicate')}
    log(f"refit: {n['kept']} kept, {n['flagged']} flagged, {n['duplicate']} duplicates (keep line self F >= {a.keep_f})")
    prog.stage('refit', status='done', seconds=round(time.time() - t0, 1), **n)
    return rows


# ------------------------------------------------------------------ paint

def build_marks(a, zones, log=print):
    """RE-058-format marks: RE-058's lines and arrows unchanged, zones replaced by kept autotrace marks."""
    src = jload(a.marks)
    keep = [m for m in src['marks'] if m.get('type') not in ZONE_TYPES_REPLACED]
    dropped = [m['id'] for m in src['marks'] if m.get('type') in ZONE_TYPES_REPLACED]
    added = 0
    for z in zones:
        if z.get('decision') != 'kept': continue
        name = '+'.join(z['aerial']) if z['aerial'] else z['id']
        colour = 'blue' if z['colour'] == 'blue' else 'yellow'
        for k, m in enumerate(z['marks']):
            if not m['drawn']: continue
            a_, b_ = np.asarray(m['pts'][0], float), np.asarray(m['pts'][1], float)
            # hidden and out-of-frame spans are left out (flagged, never filled); paint, weak and bare spans are drawn
            runs, cur = [], None
            for sp in sorted(m['spans'], key=lambda s: s['t'][0]):
                vis = sp['status'] not in ('hidden', 'out')
                if vis and cur is not None and sp['t'][0] - cur[1] < .02: cur[1] = sp['t'][1]
                elif vis: cur = [sp['t'][0], sp['t'][1]]; runs.append(cur)
                else: cur = None
            for q, (t0, t1) in enumerate(runs):
                p0 = a_ + (b_ - a_) * t0; p1 = a_ + (b_ - a_) * t1
                if np.linalg.norm(p1 - p0) < .3: continue
                kind = 'stripe' if m['kind'] == 'stripe' else 'line'
                keep.append(dict(id=f"{z['id']}/{m['kind'][0]}{k}.{q}", kind=kind, pts=[p0.round(3).tolist(), p1.round(3).tolist()],
                                 color=colour, group=name, zone=name, type='stripe' if kind == 'stripe' else 'zone_edge',
                                 source='autotrace'))
                added += 1
    doc = dict(frame=src.get('frame'), ground_to_photo=src.get('ground_to_photo'),
               note=f'RE-061 autotrace: RE-058 stall lines, dividers and arrows unchanged; zone marks replaced by kept '
                    f'autotrace marks ({added} pieces); flagged zones and hidden spans left out',
               marks=keep, dropped_from_re058=dropped)
    jsave(Path(a.out) / 'marks.json', doc)
    log(f'paint: {len(keep) - added} RE-058 marks kept, {len(dropped)} RE-058 zone marks replaced, {added} autotrace pieces added')
    return doc


def paint_stage(a, prog, zones, log=print):
    build_marks(a, zones, log)
    out = Path(a.out) / 'render'; out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-m', 'pipeline.v3.lines.natural', 'render', '--marks', str(Path(a.out) / 'marks.json'),
           '--slab', str(a.slab), '--camera', str(a.camera), '--lot', str(a.lot), '--out', str(out), '--name', 'autotrace']
    if a.objects_alpha: cmd += ['--objects', str(a.objects_alpha)]
    if a.map: cmd += ['--wires', str(a.map), '--map', str(a.map)]
    if a.paint_pavement: cmd += ['--paint-pavement', str(a.paint_pavement)]
    t0 = time.time(); log('paint: ' + ' '.join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    (out / 'render.log').write_text(r.stdout + r.stderr)
    if r.returncode: raise SystemExit(f'render failed (exit {r.returncode}); see {out / "render.log"}')
    prog.stage('paint', status='done', seconds=round(time.time() - t0, 1))


# ------------------------------------------------------------------ summary

def summarize(a, plan_doc, join_doc, zones, prog, log=print):
    """OUT/summary.json and summary.md: the whole-lot table and one row per aerial zone and per scan-only zone."""
    live = [z for z in zones if z['decision'] in ('kept', 'flagged')]
    by_aerial = {}
    for z in live:
        for zid in z['aerial']: by_aerial.setdefault(zid, []).append(z)
    zf = Path(a.out) / 'zones.json'
    check = {c['id']: c for c in (jload(zf).get('aerial') or [])} if zf.exists() else {}
    rows = []
    for r in join_doc['aerial']:
        zs = by_aerial.get(r['id'], [])
        if zs:
            best = max(zs, key=lambda z: (z['decision'] == 'kept', z.get('F') or -1))
            rows.append(dict(id=r['id'], type=r['type'], color=r['color'], found_by='both', decision=best['decision'],
                             F=best.get('F'), shape=best['id'], why=best.get('why'), source=best.get('source')))
        else:
            why = (check.get(r['id']) or {}).get('reason') or r.get('reason') or {}
            rows.append(dict(id=r['id'], type=r['type'], color=r['color'], found_by='aerial_only', decision='-',
                             F=None, shape=None, why=why.get('reason'), numbers={k: v for k, v in why.items() if k != 'reason'}))
    scan_only = [z for z in live if not z['aerial']]
    n = dict(aerial_zones=len(rows), found_by_both=sum(r['found_by'] == 'both' for r in rows),
             aerial_only=sum(r['found_by'] == 'aerial_only' for r in rows), scan_only=len(scan_only),
             zones_found=len(live), kept=sum(z['decision'] == 'kept' for z in live),
             flagged=sum(z['decision'] == 'flagged' for z in live),
             kept_from_refit=sum(z['decision'] == 'kept' and z.get('source') == 'refit' for z in live),
             kept_from_scan=sum(z['decision'] == 'kept' and str(z.get('source', '')).startswith('scan') for z in live))
    reasons = {}
    for r in rows:
        if r['found_by'] == 'aerial_only': reasons[r['why']] = reasons.get(r['why'], 0) + 1
    st = prog.d.get('stages', {})
    secs = {k: v.get('seconds') for k, v in st.items() if isinstance(v, dict) and v.get('seconds') is not None}
    doc = dict(counts=n, aerial_only_reasons=reasons, keep_f=a.keep_f, aerial=rows,
               scan_only=[dict(id=z['id'], decision=z['decision'], F=z.get('F'), area=z.get('area'), colour=z['colour'],
                               source=z.get('source'))
                          for z in scan_only], stage_seconds=secs, trace=str(a.trace))
    jsave(Path(a.out) / 'summary.json', doc)
    L = [f"# Whole-lot autotrace summary", '', f"Trace: `{a.trace}`. Keep line: self F >= {a.keep_f} and at least {a.min_stripes} stripes drawn.", '',
         '| zones found | kept | flagged | aerial zones | found by both | aerial only | scan only |', '|---|---|---|---|---|---|---|',
         f"| {n['zones_found']} | {n['kept']} | {n['flagged']} | {n['aerial_zones']} | {n['found_by_both']} | {n['aerial_only']} | {n['scan_only']} |",
         '', 'Aerial-only reasons: ' + (', '.join(f'{k}: {v}' for k, v in reasons.items()) or 'none'), '',
         f"Kept traces from the refit: {n['kept_from_refit']}; from a scan piece (graded higher than every refit try): "
         f"{n['kept_from_scan']}.", '',
         '| aerial zone | type | colour | found by | decision | self F | trace | why |', '|---|---|---|---|---|---|---|---|']
    for r in rows:
        f = f"{r['F']:.3f}" if r['F'] is not None else '-'
        L.append(f"| {r['id']} | {r['type']} | {r['color']} | {r['found_by']} | {r['decision']} | {f} | {r.get('source') or ''} | "
                 f"{r['why'] or ''} |")
    L += ['', '| scan-only zone | colour | decision | self F | trace | area ft2 |', '|---|---|---|---|---|---|']
    for z in scan_only:
        f = f"{z['F']:.3f}" if z.get('F') is not None else '-'
        L.append(f"| {z['id']} | {z['colour']} | {z['decision']} | {f} | {z.get('source') or ''} | {z.get('area')} |")
    (Path(a.out) / 'summary.md').write_text('\n'.join(L) + '\n')
    log(f"summary: {n}")
    return doc


# ------------------------------------------------------------------ main

def parse(argv=None):
    p = argparse.ArgumentParser(prog='autotrace.lot', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--job', type=Path, help=argparse.SUPPRESS)
    p.add_argument('--photo', type=Path); p.add_argument('--camera', type=Path); p.add_argument('--map', type=Path)
    p.add_argument('--wires', type=Path); p.add_argument('--objects', type=Path); p.add_argument('--lot', type=Path)
    p.add_argument('--trace', type=Path, help='aerial trace.json (RE-054 schema): rows, zones, overhead.to_feet')
    p.add_argument('--marks', type=Path, help='RE-058 marks.json (stall lines, dividers, arrows kept for the render)')
    p.add_argument('--slab', type=Path); p.add_argument('--objects-alpha', type=Path)
    p.add_argument('--paint-pavement', type=Path, help='photo paint detection for the renderer (natural topdown det_photo.png)')
    p.add_argument('--spots', default='', help="problem spots for close-up pictures: aerial zone ids, ',' within a spot, ';' between")
    p.add_argument('--out', type=Path)
    p.add_argument('--stages', default=','.join(STAGES)); p.add_argument('--redo', default='', help='stages to run again')
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--job-timeout', type=float, default=1800., help='seconds before one box job is stopped as timed out')
    p.add_argument('--retry-timeouts', action='store_true', help='run box jobs that timed out before again')
    p.add_argument('--refit-margins', type=lambda v: [int(x) for x in v.split(',')], default=[1, 2, 3],
                   help='refit box margins, in multiples of (stripe spacing + 1 ft); the best self-graded try is used')
    p.add_argument('--min-stripes', type=int, default=3,
                   help='a kept zone still has at least this many stripes drawn (the tracer\'s stripe family rule)')
    p.add_argument('--keep-f', type=float, default=.83, help='keep a zone when its refit self F is at least this (RE-059 line)')
    p.add_argument('--candidate-f', type=float, default=.6, help='sector pieces below this self F are not joined (noise)')
    p.add_argument('--min-lot', type=float, default=.5, help='sector pieces with less of their photo area on the lot mask are not joined')
    p.add_argument('--families', type=int, default=3, help='stripe families looked for per colour in one sector')
    p.add_argument('--rounds', type=int, default=8); p.add_argument('--scan-rounds', type=int, default=4)
    p.add_argument('--res', type=float, default=.05); p.add_argument('--scan-res', type=float, default=.05)
    p.add_argument('--bar', type=float, default=6.); p.add_argument('--low', type=float, default=3.5)
    p.add_argument('--sector-step', type=float, help='override the measured double-row step (ft)')
    p.add_argument('--sector-overlap', type=float, help='override the measured largest-zone overlap (ft)')
    p.add_argument('--min-lot-share', type=float, default=.05, help='skip sectors with less of their photo area on the lot')
    p.add_argument('--known-ang', type=float, default=5.)
    p.add_argument('--join-tol', type=float, default=.5); p.add_argument('--join-ang', type=float, default=4.)
    p.add_argument('--join-sp', type=float, default=.2); p.add_argument('--match-buf', type=float, default=2.)
    p.add_argument('--match-share', type=float, default=.2); p.add_argument('--reason-share', type=float, default=.5)
    p.add_argument('--fixes', default=None, help='tracer fixes (see autotrace --fixes); default: the tracer default')
    a = p.parse_args(argv)
    from . import trace as tr
    a.fixes_set = set(tr.DEFAULT_FIXES) if a.fixes is None else {f for f in a.fixes.split(',') if f in tr.ALL_FIXES}
    return a


def main(argv=None):
    a = parse(argv)
    if a.job: return child_main(a.job)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / 'lot.log', 'a')

    def log(msg):
        line = f'[{time.strftime("%H:%M:%S")}] {msg}'; print(line, flush=True); logf.write(line + '\n'); logf.flush()
    prog = Progress(out); stages = [s for s in a.stages.split(',') if s]; redo = set(a.redo.split(',')) - {''}
    order = ['plan', 'scan', 'join', 'refit', 'paint', 'pictures']
    for s in redo:                      # a stage done again makes every later stage stale (box results are kept)
        for t in order[order.index(s):] if s in order else [s]: prog.d['stages'].pop(t, None)
    prog.save(); t0 = time.time()
    log(f'autotrace.lot: stages {stages}; trace {a.trace}')
    plan_doc = jload(out / 'plan.json') if prog.done('plan') and (out / 'plan.json').exists() else None
    if 'plan' in stages and plan_doc is None: plan_doc = plan(a, prog, log)
    if 'scan' in stages and not prog.done('scan'): scan(a, prog, plan_doc, log)
    join_doc = jload(out / 'join.json') if prog.done('join') and (out / 'join.json').exists() else None
    if 'join' in stages and join_doc is None: join_doc = join(a, prog, plan_doc, log)
    zones = jload(out / 'zones.json')['zones'] if prog.done('refit') and (out / 'zones.json').exists() else None
    if 'refit' in stages and zones is None: zones = refit(a, prog, plan_doc, join_doc, log)
    if zones is not None and join_doc is not None: summarize(a, plan_doc, join_doc, zones, prog, log)
    if 'paint' in stages and not prog.done('paint'): paint_stage(a, prog, zones, log)
    if 'pictures' in stages:
        from . import lot_pictures
        lot_pictures.write_all(a, plan_doc, join_doc, zones, log)
        prog.stage('pictures', status='done')
    prog.stage('total', seconds_this_call=round(time.time() - t0, 1))
    log(f'done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
