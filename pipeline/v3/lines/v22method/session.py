"""The v22 method as Codex agent sessions (ChatGPT login, Python + image viewing), then up to
five inspect -> render -> compare -> correct rounds; the best round is kept.

The session folder is a private temp folder (overhead pixels never enter the repository). The
model reads endpoints and vertices from coordinate-ticked cards; code draws, measures stripe
grids, runs the handicap subroutine and the built-in checks.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from ..loop.trace import agent_session
from . import export

REPO = Path(__file__).resolve().parents[4]

SHIM = '''import os, sys
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2'); os.environ.setdefault('OMP_NUM_THREADS', '2')
sys.dont_write_bytecode = True
sys.path.insert(0, {repo!r})
from pipeline.v3.lines.v22method.tools import main
main()
'''

METHOD = '''You are tracing the painted parking layout of ONE property from an overhead image, using a fixed
method: whole-lot inventory first, then coordinate-ticked zoomed crops of everything, colour-boosted
views for faint paint, a dedicated handicap subroutine, and inspect -> render -> compare -> correct
rounds. YOU read endpoints and vertices off the ticked cards; CODE draws, measures and checks.
You have never seen this lot. Do not assume any layout, count, angle or spacing: measure them here.

FILES (this folder; create files only here, temporary files in ./tmp; the rest of the disk is off limits)
- survey.png (attached): the whole overhead ({W}x{H} px, {FT:.4f} ft/px, north up) shrunk by {SV:.4f};
  survey px x {SVI:.3f} = overhead px. Never take coordinates from the survey: only from ticked cards.
- photo_small.jpg (attached): the drone photo shrunk by {PS:.4f} (photo.jpg is {PW}x{PH}). The drone was
  above overhead px ({CX:.0f},{CY:.0f}); its compass heading ({YAW:.0f} deg) can be 60 deg off.
- tools.py (run with {PY} tools.py ...; view every PNG it writes with your image viewer):
    crop x0 y0 x1 y1 SCALE --view V      ticked card of the overhead (ticks = overhead px)
    overlay x0 y0 x1 y1 SCALE --view V   the same with the current trace drawn by code
       views V: raw | sat (saturation x2.6, contrast x1.35) | blue (B-(R+G)/2) | resid (local B-R
       Gaussian residual: faint blue lines) | white (thin bright marks) | yellow
    rowframe ROW [x0 y0 x1 y1] --view V  the row straightened: its stall lines vertical, labelled by index
    photo x0 y0 x1 y1 SCALE              ticked card of the drone photo (photo px)
    topdown x0 y0 x1 y1 SCALE --view V   the drone photo laid onto the overhead grid through your photo
                                         matches, ticked in OVERHEAD px: read paint the overhead does
                                         not resolve (needs 8+ matches in layout.json, step E0)
    plan                                 inventory.json -> plan.json: every card the method needs
    fitgrid ZONE|all                     measures a wedge/sign zone's stripe grid from the pixels and
                                         draws its stripes (keeps your angle within 15 deg)
    handicap GROUP|all                   the handicap subroutine (below) from handicap_inputs.json
    check                                built-in checks + paint score -> checks.json, cards of problems
    snapshot NAME                        keep the current state as rounds/NAME
  Working zoom: boxes 150-450 px wide at SCALE 2-4.

METHOD, IN THIS ORDER
A. FULL-LOT INVENTORY. From the survey and lot-wide cards (SCALE 0.5-1), find the lot the photo shows
   and list EVERYTHING painted on it before tracing anything. Write inventory.json:
   {{"lot_box":[x0,y0,x1,y1],
     "rows":[{{"id":"R1","kind":"double|single","ends":[[x,y],[x,y]],"color":"white|yellow|blue","stalls_est":12}}],
     "zones":[{{"id":"Z1","type":"end_triangle|small_v|band|curb_zone|crosswalk|stop_bar|arrow|unrecognised","box":[x0,y0,x1,y1]}}],
     "handicap":[{{"id":"H1","row":"R3","box":[x0,y0,x1,y1]}}],
     "building_sides":[{{"id":"B1","box":[x0,y0,x1,y1]}}],
     "buildings":[[[x,y],...]], "notes":"..."}}
   "ends" = the row's two end points along its length (divider or curb-side ends). A handicap group is
   every blue / accessible structure at a row end or along a building: access aisles, accessible stalls,
   end triangles. Look for faint blue with the blue/resid/sat views across the WHOLE lot, not only where
   you see wheelchair symbols. Then run `tools.py plan`.
B. TICKED CROPS OF EVERYTHING. Make and view every card in plan.json (rows in overlapping windows, BOTH
   ends of every row, building sides, every zone and handicap group, with the listed views). From them
   read, for every row: kind; divider (double row: the painted centre line end to end; single row: the
   line through the closed stall ends); EVERY stall line with its two true ends, in order along the row
   (lines hidden under cars only where visible lines on both sides fix the spacing: list their indices in
   "inferred"); stall_count; colour; herringbone (two halves with different directions: give half-lines).
   Write them to layout.json and check them with `overlay` cards: lines must sit on the paint. Stall
   lines in one row are parallel and evenly spaced unless the paint says otherwise.
C. BOOSTED VIEWS. Wherever paint is faint (worn stripes, blue paint, building sides) read from the sat,
   blue, resid and white views as well as raw. Car edges, shadows and blue cars are not paint.
D. WEDGES AND OTHER ZONES. For every striped wedge, band, small V and curb/sign zone read its corners
   (corners where painted lines meet; a corner on a stall-line or divider end uses the SAME coordinates
   as that line end), which edges are painted, and the stripe angle/spacing seen on the card. Add zones
   to layout.json: {{"id","type","row","end","outline":[[x,y],...],"edges":[{{"painted":true,"against":null}},...],
   "stripe_angle_deg" (image degrees: 0=+x, 90=+y),"stripe_spacing_px","color","note"}}; edge k runs
   from corner k to corner k+1 (last back to 0); an edge that only follows a curb, island, pad or
   building is "painted":false with "against". Then `tools.py fitgrid all` and view overlays: the drawn
   stripes must lie on the painted stripes and the outline on the painted border.
E0. PHOTO LINKS FIRST (needed by `topdown`): add step F's matches to layout.json now.
E. HANDICAP SUBROUTINE, for EVERY accessible group (do not put these groups in layout.json zones):
   1. `tools.py rowframe ROW --view sat` (and --view resid): the row straightened, stall lines vertical.
   2. Boosted ticked crops (blue, resid, sat) at SCALE 3-4 of the group and both sides of the row end.
   3. Read the structure: striped access aisle(s); UNSTRIPED accessible stall(s) (outlined, maybe with a
      symbol); a striped end triangle if there is one. Read each part's corners off the ticked cards.
   4. Read ONE clearly visible stripe of the group: `topdown` cards of the group (sat and raw views,
      SCALE 3-4) show the drone photo's stripes in overhead px. Read the stripe's two ends and one point
      on the NEXT stripe. The overhead often shows where the blue is without resolving its stripes;
      the code fits the stripes near your read and uses your read when the overhead cannot measure them.
      Leave "stripe" out if no stripe is clearly visible.
   5. Write handicap_inputs.json: {{"H1":{{"row":"R3","box":[x0,y0,x1,y1],
        "read":[{{"kind":"aisle","polygon":[[x,y],...]}},{{"kind":"stall","polygon":[...]}},{{"kind":"triangle","polygon":[...]}}],
        "stripe":{{"on":[[x,y],[x,y]],"next":[x,y]}},
        "occluders":[[x0,y0,x1,y1],...]}}}}   (box = the whole group plus a few feet; occluders = cars on it)
   6. `tools.py handicap H1`. The code builds the row frame from the row's clear stall lines, finds the
      blue band from local profiles, compares your read with alternative structures on pixel support,
      fits ONE stripe grid (angle, pitch, phase) for the whole group restricted to exposed paint, keeps
      the stripes ACROSS the aisle (never along its edges), and clips them to the striped parts minus
      the stall. It measures the stripes on every evidence source it has (the overhead, a Google
      satellite capture of the group when the run captured one, the drone photo laid on the overhead)
      and keeps the one its own checks rate strongest; it prints that table. View groups/H1_frame.png
      and the overlay card it prints. If the pixels prefer another hypothesis, look again at the
      boosted crops and correct your read, then rerun.
   Rules (each was a correction from a human reviewer on an earlier lot, now checked by code):
   - keep a coherent striped structure that the paint supports; never erase it, only tighten it;
   - get the whole group: check both sides of the row end and the neighbouring stalls;
   - one stripe system per group: one angle, one pitch, one phase for all its striped parts;
   - accessible stalls stay unstriped; stripes run across the aisle;
   - stripes can be right while the outline is off: check every corner against the paint.
F. PHOTO LINKS (start them at E0). matches: at least 8 ground-level points visible in BOTH the overhead and the photo,
   spread over the lot (wedge corners, divider ends, curb tips, pole bases, building base corners;
   never roofs, cars or shadows): {{"name","aerial_px":[x,y],"photo_px":[x,y],"kind"}}; read photo px with
   photo cards. lot_photo: this property's pavement outline in the PHOTO, full-resolution photo px, one
   or more polygons of 5-30 corners following curbs and building feet.
G. INSPECT -> RENDER -> COMPARE -> CORRECT. Run `tools.py check`; it renders overlay cards of every
   problem and lists missing plan cards. Compare each against raw and boosted crops, correct, rerun
   fitgrid/handicap and check. Repeat up to three times; `tools.py snapshot pass1` etc. before big edits.

OUTPUT: layout.json (valid JSON, overhead px, floats allowed):
{{"lot_box":[x0,y0,x1,y1],"rows":[{{"id","kind","divider","stall_lines","stall_count","herringbone","inferred","color","note"}}],
  "zones":[...],"buildings":[[[x,y],...]],"matches":[...],"lot_photo":[[[x,y],...]],"notes":"what you could not resolve"}}
plus handicap_inputs.json (the subroutine writes groups/*.json). Save layout.json early and update it as
you go. Finish by printing a one-paragraph summary.
'''

ROUND = '''You are continuing a parking-layout trace of ONE property in this folder (round {K} of at most {N}).
Your previous work is in layout.json, handicap_inputs.json and groups/; the tools and method are the same
as before (read METHOD.txt; tools.py usage is in its first lines: run {PY} tools.py with no arguments).
checks.json holds the built-in check findings and the paint self-score of the current trace;
round_feedback.json holds numbers only (self-score per round and, when present, an external score per
category: higher on-paint / explained / matched is better, lower error is better). There is no
reference picture: judge only from the overhead.

Do one INSPECT -> RENDER -> COMPARE -> CORRECT pass:
1. For every finding in checks.json, and for every row end, wedge and handicap group whose category
   scores worst, make overlay cards (sat and raw views, SCALE 3-4) and the matching raw crops.
2. Compare the drawn trace with the paint (for handicap stripes also `topdown` cards of the drone photo).
   Correct endpoints, corners, structure and read stripes in layout.json and handicap_inputs.json; rerun `tools.py fitgrid all` and `tools.py handicap all`.
3. Keep everything that is right. Never erase a striped zone the paint supports; only tighten it.
4. Run `tools.py check` and fix what it still reports.
Print a short summary of what you changed and why.
'''


def setup(work, overhead_dir, site):
    """Fill the session folder: overhead (png + memmap), survey, photo, tools shim, method text."""
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(overhead_dir) / 'overhead.json').read_text())
    over = cv.imread(str(Path(overhead_dir) / 'overhead.png'))
    np.save(work / 'overhead.npy', over)
    (work / 'overhead.json').write_text(json.dumps(meta, indent=1))
    h, w = over.shape[:2]; sv = 2000 / max(h, w)
    cv.imwrite(str(work / 'survey.png'), cv.resize(over, None, fx=sv, fy=sv, interpolation=cv.INTER_AREA))
    ph, pw = site.base.shape[:2]; ps = 1600 / pw
    cv.imwrite(str(work / 'photo.jpg'), site.base, [cv.IMWRITE_JPEG_QUALITY, 92])
    cv.imwrite(str(work / 'photo_small.jpg'), cv.resize(site.base, None, fx=ps, fy=ps, interpolation=cv.INTER_AREA))
    (work / 'tools.py').write_text(SHIM.format(repo=str(REPO)))
    cam = np.linalg.solve(np.asarray(meta['to_feet']), [0, 0, 1.])
    prompt = METHOD.format(W=w, H=h, FT=meta['pixel_ft'], SV=sv, SVI=1 / sv, PW=pw, PH=ph, PS=ps,
                           CX=cam[0] / cam[2], CY=cam[1] / cam[2], YAW=site.cam.get('yaw_deg', 0.), PY=sys.executable)
    (work / 'METHOD.txt').write_text(prompt)
    return meta, prompt


def refresh_handicap(work, log=print):
    """Parent-side step after a session (the agent sandbox has no network): capture Google satellite
    around every handicap group not yet covered (only when the run enabled it), then rerun the
    handicap step so the groups use that evidence too. Pixels stay in the session's temp folder."""
    from .sources import capture_google, google_enabled, provider
    from .handicap import run_group
    work = Path(work)
    if not google_enabled(work) or not (work / 'handicap_inputs.json').exists():
        return 0
    specs = json.loads((work / 'handicap_inputs.json').read_text())
    new = capture_google(work, [s['box'] for s in specs.values() if s.get('box')], log=log)
    if not new:
        return 0
    lay = json.loads((work / 'layout.json').read_text()) if (work / 'layout.json').exists() else {}
    meta = json.loads((work / 'overhead.json').read_text())
    img = np.load(work / 'overhead.npy', mmap_mode='r')
    srcs = provider(work, img, meta, lay)
    (work / 'groups').mkdir(exist_ok=True)
    for gid, spec in specs.items():
        res = run_group(img, meta['pixel_ft'], lay, spec, gid, work / 'groups', sources=srcs)
        (work / 'groups' / f'{gid}.json').write_text(json.dumps(res, indent=1))
        ev = res.get('evidence') or {}
        log(f"handicap {gid} refreshed with Google: evidence {ev.get('chosen')}/{ev.get('channel')} (passes {ev.get('passes')}), grid {(res.get('grid') or {}).get('source')}")
    return new


def state(work):
    """(layout, groups) currently in the session folder."""
    work = Path(work)
    lay = json.loads((work / 'layout.json').read_text()) if (work / 'layout.json').exists() else {}
    gs = []
    for p in sorted((work / 'groups').glob('*.json')) if (work / 'groups').exists() else []:
        g = json.loads(p.read_text())
        if g.get('ok'):
            gs.append(g)
    return lay, gs


def evaluate(work, previous=None):
    """Checks + self-score of the session folder's current state (outer loop, same code as `check`)."""
    from .checks import run_checks, self_score, verdict
    work = Path(work)
    lay, gs = state(work)
    meta = json.loads((work / 'overhead.json').read_text())
    img = np.load(work / 'overhead.npy', mmap_mode='r')
    findings = run_checks(img, meta['pixel_ft'], lay, gs, previous)
    score = self_score(img, meta['pixel_ft'], lay, gs, lay['lot_box']) if lay.get('lot_box') else {}
    return dict(findings=findings, score=score, key=list(verdict(findings, score)),
                high=sum(f['severity'] == 'high' for f in findings), medium=sum(f['severity'] == 'medium' for f in findings))


def keep_round(work, name):
    work = Path(work); d = work / 'rounds' / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for n in ('layout.json', 'handicap_inputs.json', 'checks.json', 'inventory.json'):
        if (work / n).exists():
            shutil.copyfile(work / n, d / n)
    if (work / 'groups').exists():
        shutil.copytree(work / 'groups', d / 'groups', ignore=shutil.ignore_patterns('*.png'))
    return d


def restore_round(work, name):
    work = Path(work); d = work / 'rounds' / name
    for n in ('layout.json', 'handicap_inputs.json'):
        if (d / n).exists():
            shutil.copyfile(d / n, work / n)
    if (work / 'groups').exists():
        shutil.rmtree(work / 'groups')
    if (d / 'groups').exists():
        shutil.copytree(d / 'groups', work / 'groups')


def feedback_numbers(cmd, trace_path, timeout=900):
    """Run an external scorer (numbers only) on a round's trace.json; returns its JSON or an error."""
    try:
        r = subprocess.run(cmd.format(trace=str(trace_path)), shell=True, capture_output=True, text=True, timeout=timeout)
        data = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return _numbers_only(data)


def _numbers_only(x):
    """Keep only numbers (and their keys) so no geometry can pass to the tracer."""
    if isinstance(x, dict):
        out = {k: _numbers_only(v) for k, v in x.items()}
        return {k: v for k, v in out.items() if v is not None and v != {}}
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return round(float(x), 4)
    return None


def run(site, overhead_dir, work, out, rounds=5, feedback_cmd=None, log=print,
        first_timeout=6000, round_timeout=2100, effort='high', review_dir=None, google_cdp=None):
    """Trace session + up to `rounds - 1` correction rounds; keeps the best round; exports it.
    `google_cdp`: a managed Chrome endpoint; when given, the handicap step also rates Google
    satellite captures of each group (sources.py), captured by this process between sessions."""
    work, out = Path(work), Path(out)
    meta, prompt = setup(work, overhead_dir, site)
    from .sources import CONFIG
    if google_cdp and site.cam.get('lat') is not None:
        (work / CONFIG).write_text(json.dumps(dict(cdp=google_cdp, lat=site.cam['lat'], lon=site.cam['lon'])))
    elif (work / CONFIG).exists():
        (work / CONFIG).unlink()
    history = []
    receipt = agent_session(work, [work / 'survey.png', work / 'photo_small.jpg'], prompt, effort=effort, timeout=first_timeout)
    log(f"round 1 (trace session): exit {receipt['exit']} in {receipt['seconds']:.0f} s")
    if not (work / 'layout.json').exists():
        raise RuntimeError(f'trace session wrote no layout.json: {receipt}')
    refresh_handicap(work, log)
    shutil.copyfile(work / 'answer.txt', out / 'round1_answer.txt') if (work / 'answer.txt').exists() else None
    prev = None
    for k in range(1, rounds + 1):
        ev = evaluate(work, prev)
        kept = keep_round(work, f'r{k}')
        (kept / 'evaluation.json').write_text(json.dumps(ev, indent=1))
        entry = dict(round=k, receipt=receipt, high=ev['high'], medium=ev['medium'], score=ev['score'], key=ev['key'])
        if feedback_cmd:
            _, full = export.build(*state(work), meta)
            tp = work / 'tmp' / f'round{k}_trace_v22method.json'; tp.write_text(json.dumps(full))
            entry['external'] = feedback_numbers(feedback_cmd, tp)
        history.append(entry)
        log(f"round {k}: {ev['high']} high / {ev['medium']} medium findings, self-score {ev['score']}"
            + (f", external {json.dumps(entry.get('external'))[:300]}" if feedback_cmd else ''))
        (out / 'rounds.json').write_text(json.dumps(history, indent=1, default=str))
        if k == rounds:
            break
        if ev['high'] == 0 and ev['medium'] == 0 and k >= 2 and history[-1]['score'].get('f', 0) <= history[-2]['score'].get('f', 0) + .002:
            log('no findings left and the paint score stopped improving: stop early')
            break
        (work / 'checks.json').write_text(json.dumps(dict(score=ev['score'], findings=ev['findings']), indent=1))
        (work / 'round_feedback.json').write_text(json.dumps([{kk: h.get(kk) for kk in ('round', 'high', 'medium', 'score', 'external')} for h in history], indent=1))
        prev = dict(zip(('layout', 'groups'), state(work)))
        receipt = agent_session(work, [], ROUND.format(K=k + 1, N=rounds, PY=sys.executable), effort=effort, timeout=round_timeout)
        if (work / 'answer.txt').exists():
            shutil.copyfile(work / 'answer.txt', out / f'round{k + 1}_answer.txt')
        log(f"round {k + 1} session: exit {receipt['exit']} in {receipt['seconds']:.0f} s")
        refresh_handicap(work, log)
    best = max(history, key=lambda h: tuple(h['key']))
    restore_round(work, f"r{best['round']}")
    lay, gs = state(work)
    extra = dict(rounds=[{kk: h.get(kk) for kk in ('round', 'high', 'medium', 'score', 'external')} for h in history],
                 best_round=best['round'], method='v22method (RE-060)')
    trace, full = export.write(out, lay, gs, meta, extra)
    for n in ('inventory.json', 'handicap_inputs.json'):
        if (work / n).exists():
            shutil.copyfile(work / n, out / n)
    (out / 'evaluation_best.json').write_text((work / 'rounds' / f"r{best['round']}" / 'evaluation.json').read_text())
    img = np.load(work / 'overhead.npy', mmap_mode='r')
    export.pictures(img, full, out / 'topdown', review_dir)
    log(f"kept round {best['round']}: {len(trace['rows'])} rows, {len(trace['zones'])} zones, {len(gs)} handicap groups")
    return trace, full, history
