"""Lines onto the clean slab, checked sector by sector until right, then painted.

    python -m pipeline.v3.lines finish --photo PHOTO --slab SLAB --lot LOT --keep KEEP --out OUT
        [--daylight IMG] [--cars MASK] [--trace trace.json] [--before marks.json] [--calls N]

Stages (each saved under OUT/state, so a stopped run picks up where it was; --fresh starts over):
place the overhead trace on the photo (the RE-054 fit, trace reused when given), write the lines
as they were before measuring, build the visibility map, measure every line and zone from the
photo, review sector by sector with an independent reviewer and fix, then paint a fresh and a
slightly worn version and review the paint once. OUT must be outside the repository.
"""
import argparse
import json
import pickle
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from ..loop import rules
from ..loop.place import Placer
from ..loop.site import Site
from . import marks as mk, paint as painter, review as rv, visibility
from .scene import Scene

PRIVATE = ('_expected', '_ext', '_side', '_mask_ring', '_follow')


def public(marks):
    return [{k: v for k, v in m.items() if k not in PRIVATE} for m in marks]


def mask(path, shape):
    m = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if m is None: raise SystemExit(f'cannot read mask {path}')
    if m.ndim == 3: m = m[..., 3] if m.shape[2] == 4 and m[..., 3].min() < 255 else m[..., :3].max(axis=2)
    if m.shape[:2] != shape[:2]: m = cv.resize(m, (shape[1], shape[0]), interpolation=cv.INTER_NEAREST)
    return m > 127


def preview(path, img, width=2400):
    f = min(1., width / img.shape[1])
    cv.imwrite(str(path), cv.resize(img, None, fx=f, fy=f, interpolation=cv.INTER_AREA) if f < 1 else img, [cv.IMWRITE_JPEG_QUALITY, 90])


class Run:
    def __init__(self, a, out, log):
        self.a = a; self.out = out; self.log = log; self.state_dir = out / 'state'; self.state_dir.mkdir(parents=True, exist_ok=True)
        self.progress = dict(stages={}, started=time.strftime('%Y-%m-%d %H:%M:%S')); self.reused = set()
        if (out / 'progress.json').exists() and not a.fresh:
            try: self.progress = json.loads((out / 'progress.json').read_text())
            except ValueError: pass

    def mark(self, stage, status, **detail):
        self.progress['stages'][stage] = dict(status=status, at=time.strftime('%H:%M:%S'), **detail)
        (self.out / 'progress.json').write_text(json.dumps(mk.jsonable(self.progress), indent=1))

    def stage(self, name, fn):
        """Run a stage once; its pickled result is reused by a later run of the same command."""
        path = self.state_dir / f'{name}.pkl'
        if path.exists() and not self.a.fresh and self.progress['stages'].get(name, {}).get('status') == 'done':
            self.log(f'{name}: reusing the saved result'); self.reused.add(name); return pickle.loads(path.read_bytes())
        self.mark(name, 'running'); t = time.time(); value = fn()
        path.write_bytes(pickle.dumps(value)); self.mark(name, 'done', seconds=round(time.time() - t, 1))
        return value


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m pipeline.v3.lines finish', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--photo', type=Path, required=True, help='the original photo (its EXIF/XMP is the camera prior)')
    p.add_argument('--slab', type=Path, required=True, help='the clean slab: same frame, vehicles and old paint removed')
    p.add_argument('--out', type=Path, required=True, help='private output folder (outside the repository)')
    p.add_argument('--daylight', type=Path, help='same-frame daylight image to measure paint on (default: the photo)')
    p.add_argument('--lot', type=Path, help='lot mask; built automatically when omitted')
    p.add_argument('--keep', type=Path, help='mask of things that stay on top of any line (corrals, poles, sign bases, buildings)')
    p.add_argument('--cars', type=Path, help='mask of what hides the ground in the photo (vehicles, people); built automatically when omitted')
    p.add_argument('--pads', type=Path, help='optional mask of concrete pads: paint over them is lifted a little more')
    p.add_argument('--trace', type=Path, help='reuse a saved overhead trace (trace.json) instead of capturing and tracing again')
    p.add_argument('--before', type=Path, help="marks.json of the earlier line layer, for the before pictures (default: this run's placement before measuring)")
    p.add_argument('--overhead', type=Path, help='temp folder with overhead.png/overhead.json to reuse (never inside the repo)')
    p.add_argument('--county-directory', default=None)
    p.add_argument('--center', nargs=2, type=float, metavar=('LAT', 'LON'), help='camera position when the photo carries no GPS')
    p.add_argument('--calls', type=int, default=110, help='reviewer call budget for this photo (line review and paint review together); 0 = no reviewer')
    p.add_argument('--rounds', type=int, default=8, help='review rounds per sector at most')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--effort', default='medium', choices=('low', 'medium', 'high'))
    p.add_argument('--no-aerial-cards', action='store_true', help='do not capture an overhead for the reviewer cards')
    p.add_argument('--reopen', help="on a finished run: review these sectors again with the calls a larger --calls leaves (comma-separated sector ids, or 'failed'); every other sector keeps its result")
    p.add_argument('--fresh', action='store_true', help='ignore saved stage results and start over')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args(argv)
    repo = Path(__file__).resolve().parents[4]; out = a.out.resolve()
    if out.is_relative_to(repo): p.error('--out must be outside the repository (client photos stay private)')
    if a.overhead and a.overhead.resolve().is_relative_to(repo): p.error('--overhead must be outside the repository')
    out.mkdir(parents=True, exist_ok=True); cv.setNumThreads(4)
    logf = (out / 'finish.log').open('a')
    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"; print(line, flush=True); logf.write(line + '\n'); logf.flush()
    run = Run(a, out, log); log('finish: ' + ' '.join(str(v) for v in (argv if argv is not None else sys.argv[1:])))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))      # a stopped run still deletes its overhead pixels
    site = Site(a.photo, out / 'state', a.daylight, a.lot, a.cars).load()
    if a.center: site.cam['lat'], site.cam['lon'] = a.center
    slab = cv.imread(str(a.slab), cv.IMREAD_COLOR)
    if slab is None: p.error(f'cannot read --slab {a.slab}')
    if slab.shape[:2] != site.base.shape[:2]: p.error(f'--slab is {slab.shape[1]}x{slab.shape[0]}, the photo frame is {site.base.shape[1]}x{site.base.shape[0]}')
    keep = mask(a.keep, slab.shape) if a.keep else np.zeros(slab.shape[:2], bool)
    pads = mask(a.pads, slab.shape) if a.pads else None
    own_temp = a.overhead is None
    temp = Path(tempfile.mkdtemp(prefix='lines-finish-')) if own_temp else a.overhead.resolve()
    try:
        # ---- 1. placement of the overhead trace (RE-054 fit) -------------------------
        def place():
            if a.trace: trace = json.loads(a.trace.read_text())
            else:
                from ..loop import aerial, trace as tracer
                if not (temp / 'overhead.png').exists():
                    meta = aerial.capture(site, temp, a.county_directory or aerial.COUNTY)
                    log(f"overhead: {meta['source']} {meta['size']} px at {meta['pixel_ft']:.3f} ft/px")
                trace = tracer.run(site, temp, out / 'state')
            (out / 'trace.json').write_text(json.dumps(trace))
            if a.lot is None: site.refine_lot(trace.get('lot_photo'))
            from ..loop.run import fit
            state, placement = fit(site, trace, Placer(site), out / 'state', log)
            return dict(state=state, trace=trace, lot=site.lot)
        placed = run.stage('place', place); state = placed['state']; trace = placed['trace']; site.lot = placed['lot']
        sc = Scene(site, slab, keep, state, log)
        # ---- 2. the layer as it was, before anything is measured ----------------------
        if a.before: before = mk.load(a.before)
        else: before = mk.from_state(state)
        before = before['marks'] if isinstance(before, dict) else before
        for m in before:
            for k in ('ends', 'outline', 'path'):
                if k in m: m[k] = np.asarray(m[k], float)
            for pc in m.get('pieces', []):
                pc['outline'] = np.asarray(pc['outline'], float); pc['stripes'] = [np.asarray(s, float) for s in pc.get('stripes', [])]
        (out / 'before').mkdir(exist_ok=True)
        if not (out / 'before' / 'before_on_slab.jpg').exists() or a.fresh:
            mk.write_set(out / 'before', 'before', before, slab, sc.lot & ~sc.keep_solid, note='the line layer before this command measured anything')
            preview(out / 'before' / 'before_on_photo.jpg', mk.composite(site.base, mk.layer(before, slab.shape, sc.lot)), 5280)
        run.mark('before', 'done', marks=len(before))
        # ---- 3. visibility -------------------------------------------------------------
        vis_rep = sc.see()
        cv.imwrite(str(out / 'visibility.png'), (sc.vis.astype(np.uint16) * 127).clip(0, 255).astype(np.uint8))
        preview(out / 'visibility_preview.jpg', visibility.preview(site.base, sc.vis, sc.lot))
        (out / 'visibility.json').write_text(json.dumps(dict(vis_rep, values={'0': 'blocked', '127': 'partly blocked', '254': 'clear'}), indent=1))
        run.mark('visibility', 'done', **vis_rep); log(f'visibility: {vis_rep}')
        # ---- 4. measure every line and zone from the photo ----------------------------
        def measure():
            rep = sc.measure(); return dict(marks=sc.marks, report=rep)
        measured = run.stage('measure', measure); sc.marks = measured['marks']; sc.index(); sc.report.update(measured['report'])
        (out / 'measured').mkdir(exist_ok=True)
        mk.write_set(out / 'measured', 'measured', public(sc.live()), slab, sc.allowed, counts_by_evidence=sc.counts())
        preview(out / 'measured' / 'measured_on_photo.jpg', mk.composite(site.base, mk.layer(sc.live(), slab.shape, sc.lot)), 5280)
        log(f"measured: {sc.counts()}")
        # ---- 5. sector review loop -----------------------------------------------------
        reviewer = rv.Reviewer(temp / 'reviewer', a.calls, workers=a.workers, effort=a.effort, log=log)
        paint_reserve = 0
        def overhead_cards():
            if a.calls <= 0 or a.no_aerial_cards: return None, None
            try:
                if not (temp / 'overhead.png').exists():
                    from ..loop import aerial
                    meta = aerial.capture(site, temp, a.county_directory or aerial.COUNTY)
                    log(f"overhead for the reviewer cards: {meta['source']} {meta['size']} px at {meta['pixel_ft']:.3f} ft/px")
                meta = json.loads((temp / 'overhead.json').read_text())
                return cv.imread(str(temp / 'overhead.png')), state.hg @ np.asarray(meta['to_feet'], float)
            except Exception as exc:
                log(f'no overhead for the reviewer cards ({type(exc).__name__}: {str(exc)[:200]}); cards go without it'); return None, None
        def review():
            nonlocal paint_reserve
            aerial_img, a2p = overhead_cards()
            partial = out / 'state' / 'review_partial.pkl'
            r = rv.Review(sc, out, reviewer, aerial=aerial_img, aerial_to_photo=a2p, rounds=a.rounds, before=before, log=log, seed=a.seed)
            paint_reserve = len(r.sectors) if a.calls > 0 else 0
            reviewer.budget = max(0, a.calls - paint_reserve)      # one paint-review call per sector is held back
            r.save = lambda: partial.write_bytes(pickle.dumps(dict(marks=sc.marks, used=reviewer.used)))
            rep = r.run() if a.calls > 0 else dict(r.numeric_only(), note='reviewer off (--calls 0): numeric checks and their own fixes only')
            return dict(marks=sc.marks, report=rep, used=reviewer.used, sectors=[dict(id=s['id'], box=s['box']) for s in r.sectors])
        reviewed = run.stage('review', review); sc.marks = reviewed['marks']; sc.index(); reviewer.used = max(reviewer.used, reviewed['used']); reviewer.budget = a.calls
        paint_file = out / 'state' / 'paint.pkl'; prev_paint = None
        if paint_file.exists() and not a.fresh:
            try: prev_paint = pickle.loads(paint_file.read_bytes()); reviewer.used = max(reviewer.used, prev_paint.get('used', 0))
            except Exception: prev_paint = None
        if a.reopen and 'review' in run.reused and reviewed['report'].get('sectors'):      # more review for the sectors named, from the saved result
            old = reviewed['report']; known = {x['id'] for x in old['sectors']}
            ids = {x['id'] for x in old['sectors'] if x['status'] != 'passed'} if a.reopen.strip().lower() == 'failed' else {x.strip() for x in a.reopen.split(',') if x.strip()}
            if ids - known: p.error(f"--reopen: no sector named {sorted(ids - known)}; this photo has {sorted(known)}")
            sc.clip(); aerial_img, a2p = overhead_cards()
            asked = set((prev_paint or {}).get('review') or {})
            reviewer.budget = max(0, a.calls - sum(1 for x in reviewed['sectors'] if x['id'] not in asked))      # paint-review calls still owed stay held back
            r = rv.Review(sc, out, reviewer, aerial=aerial_img, aerial_to_photo=a2p, rounds=a.rounds, before=before, log=log, seed=a.seed + int(reviewer.used), sectors=reviewed['sectors'])
            r.resume(old, ids)
            more = r.run() if reviewer.left() > 0 else None
            if more is None: log('review again: no reviewer calls left under --calls, nothing reviewed'); more = r.report()
            reviewed = dict(marks=sc.marks, report=more, used=reviewer.used, sectors=reviewed['sectors'])
            (out / 'state' / 'review.pkl').write_bytes(pickle.dumps(reviewed)); reviewer.budget = a.calls
        rep = reviewed['report']; sc.clip()
        open_ids = {x['id'] for x in rep['sectors'] if x['status'] != 'passed'}
        tips = sc.refine(open_ids)['tips'] if open_ids else 0      # in sectors that did not pass, line ends go out to their paint tips once more
        col = sc.colours()
        cards = rv.Review(sc, out, reviewer, sectors=reviewed['sectors'])
        for x in cards.sectors: cards.keep_card(x, 'after')          # the after crops show the marks exactly as they are painted
        log(f"last touches: {tips} line ends moved out to their paint tips; {col['zones']} zones and {col['marks']} arrows/symbols take the colour their own paint shows, {col['lines']} lines take their row's colour")
        (out / 'review.json').write_text(json.dumps(mk.jsonable(rep), indent=1))
        (out / 'final').mkdir(exist_ok=True)
        mk.write_set(out / 'final', 'final', public(sc.live()), slab, sc.allowed, counts_by_evidence=sc.counts())
        mk.save(out / 'final' / 'final_all_marks.json', public(sc.marks), note='every mark, the dropped ones with their reason')
        preview(out / 'final' / 'final_on_photo.jpg', mk.composite(site.base, mk.layer(sc.live(), slab.shape, sc.lot)), 5280)
        cond = rep.get('condition', [])
        (out / 'condition.json').write_text(json.dumps(cond, indent=1))
        (out / 'condition.md').write_text('# Places where the slab pavement does not match the original photo\n\nReported by the line reviewer; not fixed by this command.\n\n'
                                          + ('\n'.join(f"- sector {c['sector']} at photo pixel ({c['at'][0]:.0f}, {c['at'][1]:.0f}): {c['note']} (crop: sectors/{c['sector']}_after.jpg)" for c in cond) or '- none reported') + '\n')
        log(f"review: {rep.get('passed')} sectors passed, {rep.get('failed')} failed; reviewer calls {rep.get('reviewer_calls')}; planted mistakes caught {rep.get('controls_caught')}")
        # ---- 6. paint ------------------------------------------------------------------
        def paint():
            """Always drawn from the marks as they are now. The realism review is asked once per sector and kept."""
            defaults = dict(factor=1., opacity=.97, soften=.45, tone=1.)
            answers = dict((prev_paint or {}).get('review') or {})
            todo = [x for x in reviewed['sectors'] if answers.get(x['id']) is None]
            if todo and a.calls > 0 and reviewer.left() > 0:
                fresh, worn, info = painter.render(sc, sc.live(), pads=pads, **defaults)
                new, _ = rv.paint_review(sc, fresh[0], worn[0], todo, reviewer, out, log); answers.update(new)
            tally = {}
            for v in answers.values():
                for f in (v or {}).get('findings', []): tally[f['problem']] = tally.get(f['problem'], 0) + 1
            n = max(1, sum(v is not None for v in answers.values())); thr = max(2, int(np.ceil(.25 * n))); settings = dict(defaults)
            if tally.get('too_wide', 0) >= thr and tally.get('too_wide', 0) > tally.get('too_thin', 0): settings['factor'] = .82
            if tally.get('too_thin', 0) >= thr and tally.get('too_thin', 0) > tally.get('too_wide', 0): settings['factor'] = 1.2
            if tally.get('too_bright', 0) >= thr and tally.get('too_bright', 0) > tally.get('too_dull', 0): settings['tone'] = .93
            if tally.get('too_dull', 0) >= thr and tally.get('too_dull', 0) > tally.get('too_bright', 0): settings['tone'] = 1.07
            if tally.get('edges_jagged', 0) >= thr: settings['soften'] = .8
            if tally.get('edges_blurry', 0) >= thr: settings['soften'] = 0.
            spots = [f['at'] for v in answers.values() if v for f in v['findings'] if f['problem'] == 'on_object' and f.get('at')]
            cut = 0
            if spots:      # paint flagged on an object: whatever is not pavement near that spot goes back on top
                gray = cv.cvtColor(slab, cv.COLOR_BGR2GRAY); r = int(.012 * sc.w)
                for x, y in spots:
                    x0, y0, x1, y1 = int(max(x - r, 0)), int(max(y - r, 0)), int(min(x + r, sc.w)), int(min(y + r, sc.h))
                    if x1 - x0 < 4 or y1 - y0 < 4: continue
                    win = gray[y0:y1, x0:x1]; lot_px = win[sc.allowed[y0:y1, x0:x1]]
                    if len(lot_px) < 30: continue
                    obj = cv.dilate((cv.absdiff(win, np.full_like(win, int(np.median(lot_px)))) > 26).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    cut += int((obj & sc.allowed[y0:y1, x0:x1]).sum()); sc.allowed[y0:y1, x0:x1] &= ~obj
            history = [dict(settings=defaults, tally=tally, objects_cut_px=cut)] if (settings != defaults or cut) else []
            fresh, worn, info = painter.render(sc, sc.live(), pads=pads, **settings)
            if history: log(f'paint: drawn after its review with {settings}; {cut} px put back on top of objects')
            return dict(fresh=fresh[0], worn=worn[0], fresh_layer=fresh[1], worn_layer=worn[1], info=info, review=answers, tally=tally, history=history, settings=settings, used=reviewer.used)
        run.mark('paint', 'running'); t0 = time.time(); painted = paint(); reviewer.used = max(reviewer.used, painted['used'])
        paint_file.write_bytes(pickle.dumps(dict(painted, fresh=None, worn=None, fresh_layer=None, worn_layer=None))); run.mark('paint', 'done', seconds=round(time.time() - t0, 1))
        for name in ('fresh', 'worn'):
            cv.imwrite(str(out / f'painted_{name}.png'), painted[name]); preview(out / f'painted_{name}.jpg', painted[name], 5280)
            cv.imwrite(str(out / f'paint_layer_{name}.png'), painted[f'{name}_layer'])
        (out / 'paint.json').write_text(json.dumps(mk.jsonable(dict(info=painted['info'], review=painted['review'], tally=painted['tally'], settings=painted['settings'], history=painted['history'])), indent=1))
        (out / 'sectors').mkdir(exist_ok=True)
        for s in reviewed['sectors']:
            frame, k = rv.card_frame(sc, s['box'])
            both = [rv.draw_card(painted[n], None, frame, k, s['box']) for n in ('fresh', 'worn')]
            cv.imwrite(str(out / 'sectors' / f"{s['id']}_painted.jpg"), np.hstack(both) if both[0].shape[1] < both[0].shape[0] * 1.3 else np.vstack(both), [cv.IMWRITE_JPEG_QUALITY, 88])
        # ---- 7. summary ----------------------------------------------------------------
        counts = sc.counts()
        summary = dict(photo=str(a.photo), slab=str(a.slab), frame=[sc.w, sc.h], visibility=vis_rep, counts=counts, rows=sc.report.get('rows'),
                       clip=sc.report.get('clip'), sectors=dict(total=len(rep['sectors']), passed=rep.get('passed'), failed=rep.get('failed')),
                       reviewer=dict(budget=a.calls, used=reviewer.used, errors=rep.get('reviewer_errors'), controls_caught=rep.get('controls_caught')),
                       paint=dict(settings=painted['settings'], tally=painted['tally'], colours={k: v.get('used_bgr') for k, v in painted['info'].items() if isinstance(v, dict) and 'used_bgr' in v}),
                       condition_notes=len(cond))
        (out / 'summary.json').write_text(json.dumps(mk.jsonable(summary), indent=1))
        run.mark('summary', 'done'); log(f"done: {json.dumps(mk.jsonable(dict(counts=counts, sectors=summary['sectors'], reviewer=summary['reviewer'])))}")
        return 0
    finally:
        if own_temp: shutil.rmtree(temp, ignore_errors=True)      # overhead pixels and reviewer cards never outlive the run


if __name__ == '__main__':
    raise SystemExit(main())
