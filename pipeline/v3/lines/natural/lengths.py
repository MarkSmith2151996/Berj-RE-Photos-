"""Stall-line lengths walked out on the top-down drone view.

Command: python -m pipeline.v3.lines.natural lengths --td TD_DIR --marks marks.json --out marks_out.json
         [--report lengths.json]
Each stall line is walked from its divider (closed) end outward along its own direction. Along the walk the
paint signal is the line centre's brightness/yellowness/blueness above the pavement on both flanks. The visible
paint end sets the length (short or faded lines included). Where the walk runs into a car, shadow or fixture
(blocked in the drone photo) the line takes its neighbours' length; a line with no paint and no blocker is a
faded line in a faded row and also takes its neighbours' length. A line whose paint runs past the overlay end is
extended. Positions and directions never change: only the open end moves along the line.
"""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from . import marks as mk
from .ground import Ground
from .topdown import load as load_td

STEP_FT = .1
GAP_FT = 2.5          # this much open pavement with no paint ends the line (faded paint has gaps)
BLOCK_FT = 1.5        # a blocked stretch longer than this (a car, not a wire) ends the walk
PAST_FT = 4.          # how far past the overlay end the walk looks for paint running on
REST_PHOTO_PAINT = .15  # share of the cut-off rest where the photo detector still sees paint that keeps the line whole
STALL_TYPES = ('stall', 'angled_stall')


def signal(td, frame, a, d, n, half_w=.18, flank=(.45, .9), lateral=(-.25, 0., .25)):
    """Paint signal along a walk: (contrast per step, noise level). The contrast is the best over small sideways
    offsets of the line, so a layout line a few degrees off its paint still reads the paint along its whole run."""
    t = np.arange(n) * STEP_FT; nrm = np.array([-d[1], d[0]])
    g = a + np.outer(t, d)
    def samp(off):
        px = frame.to_px(g + off * nrm).astype(np.float32)
        return cv.remap(td, px[:, 0].reshape(1, -1), px[:, 1].reshape(1, -1), cv.INTER_LINEAR, borderValue=(0, 0, 0))[0].astype(np.float32)
    def feat(v):
        B, G, R = v[:, 0], v[:, 1], v[:, 2]
        return .299 * R + .587 * G + .114 * B + .8 * np.maximum((R + G) / 2 - B, 0) + .8 * np.maximum(B - (R + G) / 2, 0)
    cache = {}
    def F(off):
        k = round(off, 3)
        if k not in cache: cache[k] = feat(samp(off))
        return cache[k]
    cons, fl0 = [], None
    for lo in lateral:
        c = np.mean([F(lo + o) for o in np.linspace(-half_w, half_w, 3)], axis=0)
        f = np.mean([F(lo + s * o) for o in flank for s in (-1, 1)], axis=0)
        if lo == 0.: fl0 = f
        cons.append(c - f)
    con = cv.GaussianBlur(np.max(cons, axis=0).reshape(1, -1).astype(np.float32), (0, 0), 2.)[0]
    noise = float(np.median(np.abs(np.diff(fl0)))) * 1.5 + 1.
    return con, noise


def walk(td, blocked, inside, frame, a, b):
    """(status, visible length ft, overlay length ft)."""
    a, b = np.asarray(a, float), np.asarray(b, float); L = float(np.linalg.norm(b - a))
    if L < 2: return 'short', L, L, dict(seen=0.)
    d = (b - a) / L; n = int((L + PAST_FT) / STEP_FT)
    con, noise = signal(td, frame, a, d, n)
    px = np.round(frame.to_px(a + np.outer(np.arange(n) * STEP_FT, d))).astype(int)
    ok = (px[:, 0] >= 0) & (px[:, 1] >= 0) & (px[:, 0] < blocked.shape[1]) & (px[:, 1] < blocked.shape[0])
    blk = np.ones(n, bool); vis = np.zeros(n, bool)
    blk[ok] = blocked[px[ok, 1], px[ok, 0]]; vis[ok] = inside[px[ok, 1], px[ok, 0]]
    thr = max(6., 3. * noise); paint = (con > thr) & vis & ~blk
    if not vis[:int(L / STEP_FT)].any(): return 'off', L, L, dict(seen=0.)
    gap = int(GAP_FT / STEP_FT); long_blk = int(BLOCK_FT / STEP_FT)
    last, open_run, blk_run, ended_by = None, 0, 0, None
    for i in range(n):
        if paint[i]: last, open_run, blk_run = i, 0, 0; continue
        if blk[i] or not vis[i]:          # wires and thin shadows are walked through; a car-long blocker ends the walk
            blk_run += 1
            if blk_run > long_blk: ended_by = 'blocked'; break
            continue
        blk_run = 0; open_run += 1
        if open_run > gap: ended_by = 'paint' if last is not None else 'none'; break
    nL = int(L / STEP_FT); seen = float((vis[:nL] & ~blk[:nL]).mean()) if nL else 0.
    if last is None: return (ended_by or 'none'), 0., L, dict(seen=round(seen, 2))
    if ended_by is None: ended_by = 'paint'
    # is the stretch between the found end and the overlay end really bare? (faint paint has gaps)
    ev = dict(seen=round(seen, 2))
    if last + 1 < nL:
        rest = slice(last + 1, nL); open_ = vis[rest] & ~blk[rest]
        painted_mean = float(con[:last + 1][paint[:last + 1]].mean()) if paint[:last + 1].any() else thr
        rest_mean = float(con[rest][open_].mean()) if open_.any() else None
        ev.update(rest_open=round(float(open_.mean()), 2), rest_contrast=None if rest_mean is None else round(rest_mean, 1),
                  painted_contrast=round(painted_mean, 1),
                  bare=bool(open_.mean() >= .7 and rest_mean is not None and rest_mean < min(.35 * painted_mean, thr)))
    return ended_by, (last + 1) * STEP_FT, L, ev


def probe_end(td, blocked, inside, frame, a, b, back=3., past=PAST_FT, tip_gap=.5, weak=.6):
    """Feet that the paint runs on past the end b of line a->b, measured from b alone (0 when it does not).
    Paint must be seen within `back` ft inside b; past b it is followed through gaps of at most `tip_gap` ft
    at `weak` x the noise threshold (a faded tip is fainter than the line), never through a blocked stretch."""
    a, b = np.asarray(a, float), np.asarray(b, float); L = float(np.linalg.norm(b - a))
    if L < back + 1: return 0.
    d = (b - a) / L; s0 = b - d * back; n = int((back + past) / STEP_FT)
    con, noise = signal(td, frame, s0, d, n)
    px = np.round(frame.to_px(s0 + np.outer(np.arange(n) * STEP_FT, d))).astype(int)
    ok = (px[:, 0] >= 0) & (px[:, 1] >= 0) & (px[:, 0] < blocked.shape[1]) & (px[:, 1] < blocked.shape[0])
    blk = np.ones(n, bool); vis = np.zeros(n, bool)
    blk[ok] = blocked[px[ok, 1], px[ok, 0]]; vis[ok] = inside[px[ok, 1], px[ok, 0]]
    thr = max(6., 3. * noise); strong = (con > thr) & vis & ~blk; faint = (con > weak * thr) & vis & ~blk
    k0 = int(back / STEP_FT)
    if strong[max(0, k0 - int(1.5 / STEP_FT)):k0].sum() < int(.5 / STEP_FT): return 0.     # no clear paint at the end itself
    last, gap = k0 - 1, 0
    for i in range(k0, n):
        if blk[i] or not vis[i]: break
        if faint[i]: last, gap = i, 0; continue
        gap += 1
        if gap > tip_gap / STEP_FT: break
    if last >= n - 1: return 0.          # runs on to the search limit: other paint (a crossing line), not this tip
    return max(0., (last + 1 - k0) * STEP_FT)


def photo_paint_share(det_photo, ground, a, b, n=60, tol=3):
    """Share of samples along the line (photo px) within `tol` px of detected paint in the photo."""
    q = ground.to_photo(np.linspace(np.asarray(a, float), np.asarray(b, float), n))
    near = cv.dilate((det_photo > 0).astype(np.uint8), np.ones((2 * tol + 1,) * 2, np.uint8)) if not hasattr(photo_paint_share, '_c') else photo_paint_share._c
    photo_paint_share._c = near
    x, y = np.round(q[:, 0]).astype(int), np.round(q[:, 1]).astype(int)
    ok = (x >= 0) & (y >= 0) & (x < near.shape[1]) & (y < near.shape[0])
    return float(near[y[ok], x[ok]].mean()) if ok.any() else 0.


def main(argv=None):
    p = argparse.ArgumentParser(prog='natural lengths', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--td', type=Path, required=True); p.add_argument('--marks', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--report', type=Path)
    p.add_argument('--min-share', type=float, default=.12, help='a visible end shorter than this share of the overlay is not trusted')
    a = p.parse_args(argv)
    frame, td, tdb, tl, tb, ppf, det = load_td(a.td)
    inside = cv.imread(str(a.td / 'td_inside.png'), 0) > 0
    doc = json.loads(a.marks.read_text()); marks = doc['marks']
    lines = [e for e in marks if e['kind'] == 'line' and e.get('type') in STALL_TYPES and len(e['pts']) == 2]
    res = {}
    meta = json.loads((a.td / 'td.json').read_text()); ground = Ground.load(meta['camera'])
    detp = cv.imread(str(a.td / 'det_photo.png'), 0)
    for e in lines:
        st, vis_len, L, ev = walk(td, tb, inside & tl | inside, frame, e['pts'][0], e['pts'][1])
        res[e['id']] = dict(status=st, visible_ft=round(vis_len, 2), overlay_ft=round(L, 2), **ev)
        if st == 'paint' and vis_len >= L + PAST_FT - .4:
            res[e['id']]['status'] = 'runs_on'            # paint all the way to the search limit: other paint, not this line's end
        elif st == 'paint' and vis_len < L - .3 and not ev.get('bare'):
            res[e['id']]['status'] = 'faint_end'          # paint seen, but the rest is not clearly bare: the overlay end stays
        elif st == 'paint' and vis_len < L - .3 and detp is not None:
            # the drone view calls the rest bare; the photo's own paint detector must agree before the line is cut
            pa, pb = np.asarray(e['pts'][0], float), np.asarray(e['pts'][1], float)
            cut = pa + (pb - pa) * min(1., (vis_len + .5) / max(L, 1e-6))
            share = photo_paint_share(detp, ground, cut, pb); res[e['id']]['rest_photo_paint'] = round(share, 2)
            if share >= REST_PHOTO_PAINT: res[e['id']]['status'] = 'faint_end'
        if st == 'none' and ev['seen'] >= .7 and detp is not None:
            res[e['id']]['photo_paint'] = round(photo_paint_share(detp, ground, *e['pts']), 2)
    # neighbours: same row and side, ordered by index
    by_half = {}
    for e in lines: by_half.setdefault((e.get('group'), e.get('side')), []).append(e)
    changed = 0
    for key, es in by_half.items():
        es.sort(key=lambda e: e.get('index') or 0)
        trusted = {e['id']: res[e['id']]['visible_ft'] for e in es
                   if res[e['id']]['status'] == 'paint' and res[e['id']]['visible_ft'] >= a.min_share * res[e['id']]['overlay_ft']}
        for i, e in enumerate(es):
            r = res[e['id']]; pts = np.asarray(e['pts'], float); d = pts[1] - pts[0]; L = np.linalg.norm(d)
            if r['status'] == 'runs_on': r['decision'] = 'kept (paint runs on past the search: not its own end)'; continue
            if r['status'] == 'faint_end':
                if r['visible_ft'] > L + .3: new, how = r['visible_ft'], 'visible paint end'
                else: r['decision'] = 'kept (faint end, rest not clearly bare)'; continue
            elif r['status'] == 'none' and r.get('photo_paint', 1.) < .08:
                e['kind'] = 'deleted'; r['decision'] = 'dropped: no paint in clear view (drone view and photo detector)'; changed += 1; continue
            elif e['id'] in trusted:
                new, how = trusted[e['id']], 'visible paint end'
            else:
                near = [trusted[x['id']] for x in es[max(0, i - 3):i + 4] if x['id'] in trusted]
                if len(near) < 2: near = list(trusted.values()) if len(trusted) >= 3 else []
                if not near: r['decision'] = 'kept (fewer than two measured neighbours agree)'; continue
                if np.ptp(near) > .35 * np.median(near) + 1.: r['decision'] = f'kept (neighbours disagree: {sorted(round(v, 1) for v in near)})'; continue
                new, how = float(np.median(near)), f'neighbours ({r["status"]})'
            if abs(new - L) < .3: r['decision'] = 'kept (within 0.3 ft)'; continue
            e['pts'] = [pts[0].tolist(), (pts[0] + d / L * new).tolist()]
            e['length_source'] = how; e['source'] = 'paint' if how == 'visible paint end' else 'neighbour'
            r['decision'] = f'{how}: {L:.1f} -> {new:.1f} ft'; changed += 1
    # outer ends: a line whose walk was blocked near its start still has its own visible tip; paint running on past
    # the end extends it (never shortens it)
    for e in lines:
        if e['kind'] == 'deleted' or e.get('length_source') == 'visible paint end': continue
        ext = probe_end(td, tb, inside & tl | inside, frame, e['pts'][0], e['pts'][1])
        if ext >= .3:
            pts = np.asarray(e['pts'], float); d = pts[1] - pts[0]; L = np.linalg.norm(d)
            e['pts'] = [pts[0].tolist(), (pts[0] + d / L * (L + ext)).tolist()]; e['tip_extended_ft'] = round(ext, 2)
            r = res[e['id']]; r['decision'] = (r.get('decision') or 'kept') + f'; tip runs on: +{ext:.1f} ft'; changed += 1
    doc['marks'] = [m for m in marks if m['kind'] != 'deleted']
    a.out.write_text(json.dumps(doc, indent=1))
    rep = dict(lines=len(lines), changed=changed, status={s: sum(1 for r in res.values() if r['status'] == s) for s in set(r['status'] for r in res.values())},
               per_line=res)
    if a.report: a.report.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != 'per_line'}))


if __name__ == '__main__':
    main()
