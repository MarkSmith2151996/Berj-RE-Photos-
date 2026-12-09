"""Sector-by-sector review: an independent reviewer looks at every part of the lot until it is right.

The lot is cut into sectors. For each sector the reviewer (GPT through the Codex login; it never
fixes anything) gets full-size crops of the same ground: the photo untouched, the photo with the
lines drawn over it, the clear slab with the lines, and, when an overhead was captured, the
overhead warped to the same view (checking only; it stays in the temp folder). It answers with a
verdict and a list of mistakes, each with a place. The fixer turns each mistake into one fine fix,
the sector is redrawn and reviewed again. A sector passes when its numeric checks pass and two of
three separate reviewer calls on the same drawing say it is right. Every round also sends a few
copies with a planted mistake, to know the reviewer is looking.
"""
import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from shapely.geometry import LineString, Polygon

from ...judge.codex import Codex
from ..loop.site import tf
from . import fixes, marks as mk, zones

QUESTION = """You are an independent checker of parking-lot line placement for ONE sector of a drone photo. You did not draw these lines and you cannot change them; you only report.

The images show the same crop at the same size, in this order:
1. PHOTO: the drone photo, untouched. This is the truth wherever the ground is visible.
2. PHOTO+LINES: the same photo with the proposed markings drawn over it, each with a small label.
3. SLAB+LINES: the cleared lot (vehicles removed) with the same markings. Use it to see the markings that vehicles cover in image 2.
{aerial}
Drawing key: cyan = stall line (labels L..), magenta = row divider (D..), orange = outline of a striped zone or wedge with its stripes in lighter orange (Z..), green = arrow or symbol (A..). A label ending in "h" marks a marking the photo cannot see (it was inferred).
The thin white box frames the sector to judge. Ignore everything outside the white box.

What "right" means:
- Where the photo shows the ground, each drawn marking sits on the painted marking: same place, same angle, and it starts and stops where the paint starts and stops (not longer, not shorter). Faded paint counts as paint, at its visible length.
- Every painted marking that the photo shows inside the white box has a drawn marking; nothing is drawn where the photo clearly shows bare pavement.
- Where the ground is hidden (vehicle, truck, person, deep shadow, sign), the drawn marking is consistent with its visible neighbours (same spacing, sensible length){aerial_rule}.
- Striped zones and wedges: the outline lies on the painted outline, the stripes follow the painted angle and spacing, every part of the zone is striped, a wedge touches the row it ends.
- No stall line runs through a striped zone. Nothing is drawn on a building, sidewalk, grass, street, or outside the lot.
Offsets smaller than about one line width do not count as mistakes.

Answer with ONE JSON object and nothing else:
{{"verdict": "right" or "wrong", "findings": [{{"id": "<label or null>", "problem": "<one of {kinds}>", "x": <int>, "y": <int>, "note": "<short reason>"}}], "condition": [{{"x": <int>, "y": <int>, "note": "<where the pavement of image 3 does not match the pavement condition of image 1: missing crack, patch, stain, wrong tone>"}}]}}
x, y are pixel coordinates in image 2 and always point at where the marking SHOULD be, never at the wrong drawing:
- too_long / too_short: the point where that end of the line should be.
- off_paint / wrong_angle: a point on the paint the marking should sit on.
- missing_line / missing_zone: a point on the painted marking that has no drawn marking.
- wrong_arrow: the centre of the painted arrow or symbol the drawn one should sit on; use null for x and y when the photo shows clear pavement and no such paint (the drawn one is then removed).
- zone_shape: the point where the nearest corner of the outline should be.
- extra_line / extra_zone / zone_stripes / on_object_or_outside: x and y may be null; name the label.
The drawn markings are already cut where a building, pole, sign or cart corral stands in front of them; a marking that simply disappears behind such an object is not a mistake.
"verdict" is "right" only when "findings" is empty. List at most 8 findings, the worst first, and only ones you are sure of. "condition" may be empty; it does not affect the verdict.
Sector: {label}"""

PAINT_QUESTION = """You are an independent checker of how realistic repainted parking-lot lines look in ONE sector of an edited drone photo.

The images show the same crop at the same size, in this order:
1. PHOTO: the original drone photo (old paint, vehicles).
2. FRESH: the cleared lot with all lines repainted fresh.
3. WORN: the same with slightly worn paint.
Judge only the painted lines in images 2 and 3 inside the thin white box: line width (compare with the paint in image 1), colour (white, yellow or blue as in image 1, as fresh or slightly worn paint would look in this light), edges (not jagged, not glowing, not blurred), nothing painted over a building, kerb, cart corral, pole or sign base, no broken or doubled lines. Do not judge where the lines are placed.

Answer with ONE JSON object and nothing else:
{{"verdict": "realistic" or "not_realistic", "findings": [{{"problem": "<one of {kinds}>", "image": 2 or 3, "x": <int>, "y": <int>, "note": "<short reason>"}}]}}
x, y are pixel coordinates in the image named. "verdict" is "realistic" only when "findings" is empty. At most 6 findings.
Sector: {label}"""

PAINT_PROBLEMS = ('too_wide', 'too_thin', 'too_bright', 'too_dull', 'colour_off', 'edges_jagged', 'edges_blurry', 'on_object', 'broken_line', 'other')
PLANTS = ('half_stall_shift', 'long_lines', 'missing_zone_piece')


class Reviewer:
    """Budgeted, parallel reviewer calls on the Codex login. Every call (retries too) counts against the budget."""
    def __init__(self, temp, budget, workers=4, effort='medium', timeout=420, log=print):
        self.temp = Path(temp); self.temp.mkdir(parents=True, exist_ok=True)
        self.codex = Codex(self.temp, vision_limit=300, generation_limit=0, ephemeral=True, reasoning_effort=effort, vision_timeout=timeout)
        self.budget = budget; self.used = 0; self.errors = 0; self.workers = workers; self.lock = threading.Lock(); self.log = log; self.n = 0

    def left(self):
        return self.budget - self.used

    def take(self):
        with self.lock:
            if self.used >= self.budget: return False
            self.used += 1; return True

    def ask(self, items, valid):
        """items: dict(key, images=[(name, bgr)], prompt). Returns one parsed answer (or None) per item."""
        def one(it):
            for attempt in range(2):
                if not self.take(): return None
                with self.lock: self.n += 1; folder = self.temp / f"{self.n:04d}-{it['key']}"
                folder.mkdir(parents=True, exist_ok=True); paths = []
                for name, img in it['images']:
                    paths.append(folder / f'{name}.jpg'); cv.imwrite(str(paths[-1]), img, [cv.IMWRITE_JPEG_QUALITY, 92])
                try:
                    value, receipt = self.codex.vision(folder, paths, it['prompt'])
                except Exception as exc:
                    value, receipt = {}, dict(error=f'{type(exc).__name__}: {exc}')
                if value and value.get('verdict') in valid: return value
                with self.lock: self.errors += 1
                self.log(f"  reviewer call for {it['key']} gave no verdict ({str(receipt.get('error'))[:160]}); " + ('retrying' if attempt == 0 else 'giving up'))
            return None
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(one, items))


def make_sectors(sc, share=1 / 5.5, crowded=60):
    """Tiles over the lot; a crowded tile (far rows) is split in four so its card can be enlarged."""
    ys, xs = np.nonzero(sc.lot)
    if not len(xs): return []
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    tile = max(sc.w * share, 260.); nx = int(np.ceil((x1 - x0) / tile)); ny = int(np.ceil((y1 - y0) / tile))
    zones.soft(sc, 'white'); zones.soft(sc, 'yellow'); zones.soft(sc, 'blue')
    paint = sc.cache['white_hard'] | sc.cache['yellow_hard'] | sc.cache['blue_hard']
    cen = [(m, mk.centre(m)) for m in sc.marks]
    out = []
    def add(name, bx):
        a, b, c, d = (int(round(v)) for v in bx)
        if c - a < 8 or d - b < 8 or sc.lot[b:d, a:c].mean() < .04: return
        mine = [m for m, p in cen if a <= p[0] < c and b <= p[1] < d]
        live = [m for m in mine if not m.get('dropped')]
        if not live and paint[b:d, a:c].sum() < 500: return
        if len(live) > crowded and (c - a) > 500 and len(name) < 4:
            mx, my = (a + c) / 2, (b + d) / 2
            for k, sub in enumerate(((a, b, mx, my), (mx, b, c, my), (a, my, mx, d), (mx, my, c, d))): add(name + 'abcd'[k], sub)
            return
        for m in mine: m['sector'] = name
        out.append(dict(id=name, box=[a, b, c, d]))
    for j in range(ny):
        for i in range(nx):
            add(f'{chr(65 + j)}{i + 1}', (x0 + i * (x1 - x0) / nx, y0 + j * (y1 - y0) / ny, x0 + (i + 1) * (x1 - x0) / nx, y0 + (j + 1) * (y1 - y0) / ny))
    for m in sc.marks:      # a mark whose centre fell in no sector goes with the nearest one
        if 'sector' not in m and out:
            p = mk.centre(m); m['sector'] = min(out, key=lambda s: abs((s['box'][0] + s['box'][2]) / 2 - p[0]) + abs((s['box'][1] + s['box'][3]) / 2 - p[1]))['id']
    return out


def card_frame(sc, box, margin=.09, target=1500, max_scale=3.):
    a, b, c, d = box; mx = (c - a) * margin; my = (d - b) * margin
    x0, y0 = int(max(a - mx, 0)), int(max(b - my, 0)); x1, y1 = int(min(c + mx, sc.w)), int(min(d + my, sc.h))
    s = float(np.clip(target / max(x1 - x0, y1 - y0), .75, max_scale))
    return (x0, y0, x1, y1), s


def labels_for(marks):
    """Short per-sector labels: L1.. lines, D1.. dividers, Z1.. zones, A1.. arrows and symbols."""
    out = {}; n = dict(L=0, D=0, Z=0, A=0)
    for m in marks:
        if m.get('dropped'): continue
        k = 'Z' if m['kind'] == 'wedge' else 'A' if m['kind'] != 'line' else 'D' if m['type'] == 'divider' else 'L'
        n[k] += 1; out[f'{k}{n[k]}'] = m
    return out


def draw_card(img, marks, frame, s, box, labels=None, width=2, allowed=None):
    """One card image. With `allowed` the marks are cut exactly as the delivered layer is (lot only, kept objects on top)."""
    (x0, y0, x1, y1) = frame
    out = cv.resize(img[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv.INTER_CUBIC if s > 1 else cv.INTER_AREA)
    if marks is not None:
        live = [m for m in marks if not m.get('dropped')]
        if allowed is None: mk.draw(out, live, offset=(x0, y0), scale=s, width=width)
        else:
            lay = np.zeros_like(out); a = np.zeros(out.shape[:2], np.uint8)
            mk.draw(lay, live, offset=(x0, y0), scale=s, width=width, alpha=a)
            ok = cv.resize(allowed[y0:y1, x0:x1].astype(np.uint8), (out.shape[1], out.shape[0]), interpolation=cv.INTER_NEAREST) > 0
            a[~ok] = 0; af = a[..., None].astype(np.float32) / 255
            out = np.rint(out * (1 - af) + lay * af).astype(np.uint8)
    if labels:
        for name, m in labels.items():
            if m['kind'] == 'line':
                e = np.asarray(m['ends'], float); p = e[1] + (e[1] - e[0]) / max(np.linalg.norm(e[1] - e[0]), 1e-9) * (6 / s) if m['type'] != 'divider' else e.mean(axis=0)
            else: p = mk.centre(m)
            q = (int((p[0] - x0) * s) - 8, int((p[1] - y0) * s) + 4); text = name + ('' if m.get('visible') else 'h')
            if not (0 <= q[0] < out.shape[1] - 10 and 8 <= q[1] < out.shape[0]): continue
            cv.putText(out, text, q, cv.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 3, cv.LINE_AA); cv.putText(out, text, q, cv.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv.LINE_AA)
    a, b, c, d = box
    cv.rectangle(out, (int((a - x0) * s), int((b - y0) * s)), (int((c - x0) * s) - 1, int((d - y0) * s) - 1), (255, 255, 255), 1)
    return out


# ---- numeric checks ----------------------------------------------------------------
def numeric(sc, sector, marks):
    """The checks a sector must pass whatever the reviewer says. Returns dict(ok, <check>: dict(n, bad=[...]))."""
    live = [m for m in marks if not m.get('dropped')]
    lines = [m for m in live if m['kind'] == 'line']; stalls = [m for m in lines if m['type'] != 'divider']; wedges = [m for m in live if m['kind'] == 'wedge']
    rep = {}
    # 1. in clear view, lines sit on visible paint
    seen = []; bad = []
    for m in lines:
        if m.get('evidence') != 'photo': continue
        share, view = fixes.on_paint(sc, m)
        if share is None or view < .3: continue
        seen.append(m['id'])
        if share < .5: bad.append([m['id'], round(share, 2)])
    rep['on_paint'] = dict(n=len(seen), bad=bad, ok=len(bad) <= max(0, int(np.ceil(.1 * len(seen))) - (len(seen) < 8)))
    # 2. ends match the paint ends
    bad = []; n = 0; owner = owner_map(sc)
    for m in stalls:
        if m.get('evidence') != 'photo': continue
        e = np.asarray(m['ends'], float); length = np.linalg.norm(e[1] - e[0])
        if length < 12: continue
        ppf = length / max(m.get('length_ft') or 0., 1.) if m.get('length_ft') else length / 18.
        d = (e[1] - e[0]) / length; ind = zones.soft(sc, fixes.colour_key(m)); idx = sc.marks.index(m) + 1 if m in sc.marks else -1
        for k, out_dir in ((0, -d), (1, d)):
            if (m.get('end_evidence') or ['photo', 'photo'])[k] != 'photo': continue
            n += 1
            t = np.arange(.6 * ppf, 3.2 * ppf, 1.5)
            if len(t) < 4: continue
            def strip(pts):
                best = np.zeros(len(pts), np.float32)
                for off in (-2, -1, 0, 1, 2): best = np.maximum(best, zones._lookup(ind, pts + np.array([-d[1], d[0]]) * off)[0])
                see = zones._lookup(sc.ev.weight, pts)[0] > .75
                return best, see
            beyond = e[k] + out_dir * t[:, None]; inside = e[k] - out_dir * t[:, None]
            bv, bs = strip(beyond); own = zones._lookup(owner, beyond)[0]; free = bs & ((own == 0) | (own == idx)) & sc.inside(beyond)
            if free.sum() >= 5 and float((bv[free] > .3).mean()) >= .75 and (own == 0).all(): bad.append([m['id'], k, 'paint runs on past this end'])
            iv, is_ = strip(inside)
            if is_.sum() >= 5 and float((iv[is_] > .3).mean()) <= .12 and min(length, 3.2 * ppf) >= 3.2 * ppf - 1: bad.append([m['id'], k, 'no paint under the last stretch'])
    rep['ends'] = dict(n=n, bad=bad, ok=len(bad) <= max(0, int(np.ceil(.1 * n)) - (n < 8)))
    # 3. nothing outside the lot or (for most of its length) on a kept object
    bad = []
    if 'lot_near' not in sc.cache: sc.cache['lot_near'] = cv.dilate(sc.lot.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0      # a zone cut at the lot edge runs along it
    for m in live:
        pts, _ = mk.sample(m, 3.)
        if not len(pts): continue
        q = np.rint(pts).astype(int); ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < sc.w) & (q[:, 1] < sc.h)
        lot = np.zeros(len(q), bool); lot[ok] = sc.cache['lot_near'][q[ok, 1], q[ok, 0]]; free = np.zeros(len(q), bool); free[ok] = sc.allowed[q[ok, 1], q[ok, 0]]
        if lot.mean() < .97: bad.append([m['id'], f'{1 - lot.mean():.0%} outside the lot'])
        elif free.mean() < .35: bad.append([m['id'], f'{1 - free.mean():.0%} under kept objects'])
    rep['inside_lot'] = dict(n=len(live), bad=bad, ok=not bad)
    # 4. no stall line inside a striped zone
    bad = []; polys = []
    for z in wedges:
        for p in z.get('pieces', []):
            r = np.asarray(p['outline'], float)
            if len(r) >= 3:
                g = Polygon(r).buffer(0).buffer(-2.5)
                if not g.is_empty: polys.append((z['id'], g))
    for m in stalls + [m for m in lines if m['type'] == 'divider' and not m.get('of')]:      # a zone's own outline is its edge; a row divider stops there too
        g = LineString(np.asarray(m['ends'], float))
        if g.length < 6: continue
        share = .04 if m['type'] == 'divider' else .15
        for zid, poly in polys:
            part = g.intersection(poly).length
            if part > share * g.length and part > 8: bad.append([m['id'], zid, round(part / g.length, 2)]); break
    rep['lines_in_zones'] = dict(n=len(stalls), bad=bad, ok=not bad)
    # 4b. no added line that only repeats a line already there
    bad = []
    for m in lines:
        if not m.get('added'): continue
        o = fixes.duplicate_of(sc, m)
        if o is not None: bad.append([m['id'], o['id']])
    rep['duplicates'] = dict(n=sum(1 for m in lines if m.get('added')), bad=bad, ok=not bad)
    # 5. every wedge joins its row
    bad = []; n = 0
    for z in wedges:
        g = z.get('row'); mates = [m for m in sc.marks if m['kind'] == 'line' and m.get('row') == g and not m.get('dropped')] if g else []
        if not mates: continue
        n += 1; ring = Polygon(np.asarray(z['outline'], float)).buffer(0) if len(z['outline']) >= 3 else None
        if ring is None or ring.is_empty: continue
        gap = min(ring.distance(LineString(np.asarray(m['ends'], float))) for m in mates)
        c = np.asarray(z['outline'], float).mean(axis=0); ft = tf(np.linalg.inv(sc.state.hg), [c])[0]
        from .paint import local_scale
        ppf = local_scale(sc.state.hg, ft) if np.isfinite(ft).all() else 8.
        if gap > 3.5 * ppf: bad.append([z['id'], round(gap / max(ppf, 1e-6), 1)])
    rep['wedge_joins_row'] = dict(n=n, bad=bad, ok=not bad)
    rep['ok'] = all(v['ok'] for v in rep.values())
    return rep


owner_map = fixes.owner_map


def auto_fix(sc, marks, rep):
    """What the numeric checks can put right on their own."""
    done = []; by = {m['id']: m for m in marks}
    for mid, k, why in rep['ends']['bad']:
        r = fixes.extend_to_paint(sc, by[mid], k)
        if r: done.append(dict(r, why=why))
    for mid, share in rep['on_paint']['bad']:
        r = fixes.nudge_line(sc, by[mid], reach_ft=2.5)
        if r: done.append(dict(r, why='numeric: off its paint'))
    for mid, zid, share in rep['lines_in_zones']['bad']:
        m = by[mid]; z = sc.by_id.get(zid)
        if z is None: continue
        g = LineString(np.asarray(m['ends'], float)); rest = g
        for p in z.get('pieces', []):
            if len(p['outline']) >= 3: rest = rest.difference(Polygon(np.asarray(p['outline'], float)).buffer(0))
        parts = [x for x in getattr(rest, 'geoms', [rest]) if x.geom_type == 'LineString' and x.length > 4]
        if not parts: done.append(fixes.remove(m, 'inside a striped zone')); continue
        best = max(parts, key=lambda x: x.length); e = np.asarray(best.coords)
        a = np.asarray(m['ends'], float)
        m['ends'] = np.array([e[0], e[-1]]) if np.linalg.norm(e[0] - a[0]) <= np.linalg.norm(e[-1] - a[0]) else np.array([e[-1], e[0]])
        m['stops_at'] = 'wedge'; done.append(dict(fix='trim_at_wedge', id=mid, zone=zid))
    for mid, other in rep.get('duplicates', {}).get('bad', []):
        if not by[mid].get('dropped'): done.append(fixes.remove(by[mid], f'repeats {other}'))
    for mid, why in rep['inside_lot']['bad']:
        m = by[mid]; r = sc.clip_one(m)
        if not m.get('dropped') and m['kind'] == 'line': sc.trim_to_ground(m)
        if not m.get('dropped') and 'under kept objects' in why: m['dropped'] = 'under a kept object'
        done.append(dict(fix='clip', id=mid, why=why, dropped=bool(m.get('dropped'))))
    return done


# ---- planted mistakes ----------------------------------------------------------------
def plant(marks, kind, rng):
    """A copy of a sector's marks with one planted mistake; returns (marks, ids touched) or None."""
    ms = copy.deepcopy(marks); live = [m for m in ms if not m.get('dropped')]
    stalls = [m for m in live if m['kind'] == 'line' and m['type'] != 'divider' and m.get('visible')]
    if kind in ('half_stall_shift', 'long_lines'):
        rows = {}
        for m in stalls: rows.setdefault((m.get('row'), m.get('side')), []).append(m)
        rows = [v for v in rows.values() if len(v) >= 3]
        if not rows: return None
        row = rows[int(rng.integers(len(rows)))]; row.sort(key=lambda m: m.get('index') if m.get('index') is not None else 0)
        if kind == 'half_stall_shift':
            c = np.array([np.asarray(m['ends'], float).mean(axis=0) for m in row]); step = np.median(np.linalg.norm(np.diff(c, axis=0), axis=1))
            d = (c[-1] - c[0]) / max(np.linalg.norm(c[-1] - c[0]), 1e-9)
            for m in row: m['ends'] = np.asarray(m['ends'], float) + d * step / 2
        else:
            for m in row:
                e = np.asarray(m['ends'], float); m['ends'] = np.array([e[0], e[1] + (e[1] - e[0]) * .45])
        return ms, [m['id'] for m in row]
    zs = [m for m in live if m['kind'] == 'wedge' and m.get('visible') and m.get('pieces')]
    if not zs: return None
    z = zs[int(rng.integers(len(zs)))]
    if len(z['pieces']) > 1: z['pieces'] = z['pieces'][:1]
    else:
        ring = np.asarray(z['pieces'][0]['outline'], float); c = ring.mean(axis=0)
        z['pieces'][0]['outline'] = c + (ring - c) * .55; z['pieces'][0]['stripes'] = []
    z['outline'] = z['pieces'][0]['outline']
    return ms, [z['id']]


# ---- the loop ----------------------------------------------------------------------
# how much one reviewer finding counts when a failed sector's best version is chosen: a mark that is missing or
# should not be there weighs more than a wrong shape, and that more than a length a little off
SEVERITY = dict(missing_line=3, extra_line=3, missing_zone=3, extra_zone=3, on_object_or_outside=3, off_paint=2, wrong_angle=2, zone_shape=2,
                zone_stripes=2, wrong_arrow=2, other=2, too_long=1, too_short=1)


def weight(findings):
    return sum(SEVERITY.get(f.get('problem'), 2) for f in findings)


class Review:
    def __init__(self, sc, out, reviewer, *, aerial=None, aerial_to_photo=None, rounds=8, before=None, log=print, seed=0, save=None, sectors=None):
        self.sc = sc; self.out = Path(out); self.rv = reviewer; self.rounds = rounds; self.log = log
        self.aerial = aerial; self.a2p = aerial_to_photo; self.before = before; self.rng = np.random.default_rng(seed)
        self.sectors = [dict(id=s['id'], box=list(s['box'])) for s in sectors] if sectors else make_sectors(sc)
        self.controls = []; self.condition = []; self.save = save or (lambda: None); self.round0 = 0
        for s in self.sectors: s.update(status='open', version=0, right=0, wrong=0, rounds=[], versions={}, last=None)
        (self.out / 'sectors').mkdir(parents=True, exist_ok=True)

    def resume(self, prev, ids):
        """Carry an earlier run's result. The sectors named in `ids` are opened again (their rounds go on counting);
        every other sector keeps its result, and one that did not pass gets the numeric tidy-up once more."""
        old = {s['id']: s for s in prev.get('sectors', [])}
        self.controls = list(prev.get('controls', [])); self.condition = list(prev.get('condition', []))
        self.round0 = max([s.get('rounds', 0) for s in old.values()] + [0])
        for s in self.sectors:
            o = old.get(s['id'])
            if o is None: continue
            s['rounds'] = list(o.get('history', [])); s['last'] = o.get('last'); s['version_kept'] = o.get('version_kept')
            s['version'] = max([r.get('version', 0) for r in s['rounds']] + [o.get('version_kept') or 0]) + 1
            for k, v in (o.get('cards') or {}).items(): s['card_' + k] = v
            if s['id'] in ids: s['reopened'] = True; continue
            s['status'] = o['status']; s['reason'] = o.get('reason'); s['right'] = (o.get('final_votes') or {}).get('right', 0); s['wrong'] = (o.get('final_votes') or {}).get('wrong', 0)
            s['numeric_final'] = o.get('numeric_final'); s['frozen'] = True
            if s['status'] != 'passed':
                rep = numeric(self.sc, s, self.marks_of(s)); auto = auto_fix(self.sc, self.marks_of(s), rep)
                if auto:
                    s['auto_fixes_final'] = mk.jsonable(auto); s['numeric_final'] = numeric(self.sc, s, self.marks_of(s)); s['card_after'] = self.keep_card(s, 'after')
        self.log(f"review again: sectors {sorted(ids)} are opened again; the others keep their result")

    def marks_of(self, s):
        return [m for m in self.sc.marks if m.get('sector') == s['id']]

    def images(self, s, marks, with_aerial=True):
        sc = self.sc; frame, k = card_frame(sc, s['box']); labels = labels_for(marks)
        around = [m for m in sc.marks if m.get('sector') != s['id']] + [m for m in marks]
        photo = draw_card(sc.base, None, frame, k, s['box'])
        lined = draw_card(sc.base, around, frame, k, s['box'], labels, width=2, allowed=sc.allowed)
        slab = draw_card(sc.slab, around, frame, k, s['box'], None, width=2, allowed=sc.allowed)
        imgs = [('1_photo', photo), ('2_photo_lines', lined), ('3_slab_lines', slab)]
        if with_aerial and self.aerial is not None:
            t = np.array([[k, 0, -frame[0] * k], [0, k, -frame[1] * k], [0, 0, 1.]]) @ self.a2p
            warped = cv.warpPerspective(self.aerial, t, (lined.shape[1], lined.shape[0]), flags=cv.INTER_LINEAR)
            if (warped.sum(axis=2) > 0).mean() > .3:
                a, b, c, d = s['box']
                cv.rectangle(warped, (int((a - frame[0]) * k), int((b - frame[1]) * k)), (int((c - frame[0]) * k) - 1, int((d - frame[1]) * k) - 1), (255, 255, 255), 1)
                imgs.append(('4_aerial', warped))
        return imgs, labels, frame, k

    def prompt(self, s, n_images):
        has = n_images > 3
        return QUESTION.format(label=s['id'], kinds=list(fixes.PROBLEMS),
                               aerial='4. AERIAL: an overhead image of the same ground, warped to this view. It is older and blurrier and does not show the vehicles; use it only for places the photo cannot see.\n' if has else '',
                               aerial_rule=' and with the aerial (image 4)' if has else '')

    def keep_card(self, s, tag, marks=None):
        """Deliverable crop for a sector (photo with lines beside slab with lines; never the aerial)."""
        imgs, _, _, _ = self.images(s, self.marks_of(s) if marks is None else marks, with_aerial=False)
        both = np.hstack([imgs[1][1], imgs[2][1]]) if imgs[1][1].shape[1] < imgs[1][1].shape[0] * 1.3 else np.vstack([imgs[1][1], imgs[2][1]])
        path = self.out / 'sectors' / f"{s['id']}_{tag}.jpg"; cv.imwrite(str(path), both, [cv.IMWRITE_JPEG_QUALITY, 88]); return path.name

    def findings(self, s, answer, labels, frame, k):
        out = []
        for f in (answer.get('findings') or [])[:8]:
            if not isinstance(f, dict): continue
            at = None
            try:
                x, y = float(f.get('x')), float(f.get('y'))
                if 0 <= x <= (frame[2] - frame[0]) * k and 0 <= y <= (frame[3] - frame[1]) * k: at = np.array([x / k + frame[0], y / k + frame[1]])
            except (TypeError, ValueError): pass
            mark = labels.get(str(f.get('id') or '').rstrip('h').strip())
            out.append(dict(problem=str(f.get('problem')), id=mark and mark['id'], label=f.get('id'), at=None if at is None else [round(float(v), 1) for v in at], note=str(f.get('note', ''))[:240], _mark=mark, _at=at))
        for c in (answer.get('condition') or [])[:6]:
            try: self.condition.append(dict(sector=s['id'], at=[round(float(c['x']) / k + frame[0], 1), round(float(c['y']) / k + frame[1], 1)], note=str(c.get('note', ''))[:240]))
            except (TypeError, ValueError, KeyError): pass
        return out

    def vote(self, group, rnd, tag):
        """One reviewer call for each sector in `group`. Returns {sector id: (answer, findings)}."""
        items = []; ctx = {}
        for s in group:
            marks = self.marks_of(s); imgs, labels, frame, k = self.images(s, marks)
            items.append(dict(key=f"{s['id']}-r{rnd}{tag}", images=imgs, prompt=self.prompt(s, len(imgs)))); ctx[s['id']] = (labels, frame, k)
        answers = self.rv.ask(items, ('right', 'wrong'))
        out = {}
        for s, a in zip(group, answers):
            if a is None: out[s['id']] = (None, []); continue
            f = self.findings(s, a, *ctx[s['id']])
            verdict = 'right' if a['verdict'] == 'right' and not f else 'wrong'
            out[s['id']] = (verdict, f)
        return out

    def run_controls(self, active, rnd):
        """Planted mistakes for this round: the reviewer must call them wrong."""
        items = []; meta = []
        order = list(self.rng.permutation(len(active)))
        for kind in (PLANTS[(rnd - 1) % len(PLANTS)], PLANTS[rnd % len(PLANTS)]):
            for i in order:
                s = active[i]
                if any(m[0] == s['id'] for m in meta): continue
                p = plant(self.marks_of(s), kind, self.rng)
                if p is None: continue
                marks, ids = p; imgs, labels, frame, k = self.images(s, marks)
                items.append(dict(key=f"{s['id']}-r{rnd}-control", images=imgs, prompt=self.prompt(s, len(imgs)))); meta.append((s['id'], kind, ids, labels, frame, k)); break
        if not items or self.rv.left() < len(items) + len(active): return None
        answers = self.rv.ask(items, ('right', 'wrong')); caught = 0; asked = 0
        for (sid, kind, ids, labels, frame, k), a in zip(meta, answers):
            if a is None: continue
            asked += 1; hit = a['verdict'] == 'wrong'; caught += hit
            named = [str(f.get('id')) for f in (a.get('findings') or []) if isinstance(f, dict)]
            touched = {name for name, m in labels.items() if m['id'] in ids}
            self.controls.append(dict(round=rnd, sector=sid, kind=kind, caught=bool(hit), named_planted=bool(touched & {n.rstrip('h') for n in named})))
            self.log(f"  control {sid} ({kind}): {'caught' if hit else 'MISSED'}")
        return (caught, asked) if asked else None

    def signature(self, s):
        """What is drawn in a sector, to 2 px: a fix that leaves this unchanged changed nothing."""
        out = []
        for m in self.marks_of(s):
            if m.get('dropped'): continue
            q = mk.points(m); out.append((m['id'], tuple(np.round(q[np.isfinite(q).all(axis=1)] / 2).astype(int).ravel().tolist())))
        return hash(tuple(sorted(out)))

    def snapshot(self, s, rep, findings):
        bad = sum(len(v['bad']) for k, v in rep.items() if k != 'ok')
        s['versions'][s['version']] = dict(marks=copy.deepcopy(self.marks_of(s)), score=(0 if rep['ok'] else 1, s['wrong'] - s['right'], weight(findings), bad))

    def restore(self, s, version):
        snap = s['versions'][version]['marks']
        self.sc.marks = [m for m in self.sc.marks if m.get('sector') != s['id']] + copy.deepcopy(snap); self.sc.index(); s['version_kept'] = version

    def run(self):
        sc = self.sc; log = self.log
        log(f"review: {len(self.sectors)} sectors, up to {self.rounds} rounds, {self.rv.left()} reviewer calls available")
        for s in self.sectors:
            if 'card_measured' not in s: s['card_measured'] = self.keep_card(s, 'measured')
        for rnd in range(self.round0 + 1, self.round0 + self.rounds + 1):
            active = [s for s in self.sectors if s['status'] == 'open']
            if not active: break
            if self.rv.left() < 1:
                log(f'review: the reviewer budget is used up before round {rnd}'); break
            reps = {}
            for s in active:      # numeric checks first, with the fixes they can make on their own
                marks = self.marks_of(s); rep = numeric(sc, s, marks); auto = auto_fix(sc, marks, rep)
                if auto:
                    s['version'] += 1; s['right'] = s['wrong'] = 0; rep = numeric(sc, s, self.marks_of(s))
                reps[s['id']] = (rep, auto)
            ctl = self.run_controls(active, rnd)
            trusted = ctl is None or ctl[0] > 0
            if not trusted: log(f'  round {rnd}: every planted mistake was missed, so "right" votes of this round are not counted')
            changed = set(); recs = {}
            for call in (1, 2, 3):
                group = [s for s in active if s['id'] not in changed and s['right'] < 2 and s['wrong'] < 2 and s['right'] + s['wrong'] < 3]
                group = group[:max(0, self.rv.left())]
                if not group: break
                votes = self.vote(group, rnd, 'abc'[call - 1])
                for s in group:
                    verdict, found = votes[s['id']]; rep, auto = reps[s['id']]
                    rec = recs.setdefault(s['id'], dict(round=rnd, version=s['version'], numeric={k: (v if k == 'ok' else dict(n=v['n'], bad=v['bad'][:12], ok=v['ok'])) for k, v in rep.items()}, auto_fixes=auto, votes=[], fixes=[]))
                    if verdict is None: rec['votes'].append(dict(verdict=None)); continue
                    pub = [{k: v for k, v in f.items() if not k.startswith('_')} for f in found]
                    rec['votes'].append(dict(verdict=verdict, findings=pub, counted=bool(trusted or verdict == 'wrong')))
                    s['last'] = dict(round=rnd, verdict=verdict, findings=pub)
                    if verdict == 'right':
                        if trusted: s['right'] += 1
                        self.snapshot(s, rep, []); continue
                    s['wrong'] += 1; self.snapshot(s, rep, found)
                    pool = [m for m in self.marks_of(s) if not m.get('dropped')]; did = []; sig = self.signature(s)
                    for f in found:
                        try: r = fixes.apply(sc, f, f['_mark'], f['_at'], pool)
                        except Exception as exc: r = dict(skipped=f'{type(exc).__name__}: {exc}', problem=f['problem'])
                        if r is None: r = dict(skipped='no change', problem=f['problem'])
                        did.append(mk.jsonable(r))
                    for m in sc.marks:
                        if 'sector' not in m: m['sector'] = s['id']
                    for m in self.marks_of(s):      # whatever a fix moved still ends at the lot edge and at solid kept objects
                        if m.get('dropped'): continue
                        sc.clip_one(m)
                        if m['kind'] == 'line' and not m.get('dropped'): sc.trim_to_ground(m)
                    rec['fixes'] += did
                    if self.signature(s) != sig:      # only a fix that changed the drawing starts a new version
                        changed.add(s['id']); s['version'] += 1; s['right'] = s['wrong'] = 0
            for s in active:
                rec = recs.get(s['id'])
                if rec is None: continue
                s['rounds'].append(rec); rep = reps[s['id']][0]
                if s['id'] in changed:
                    s['card_last'] = self.keep_card(s, f'r{rnd}'); continue
                if s['right'] >= 2 and rep['ok']: s['status'] = 'passed'; s['version_kept'] = s['version']
                elif s['right'] >= 2: s['status'] = 'failed'; s['reason'] = 'reviewer says right, numeric checks do not pass'
                elif s['wrong'] >= 2: s['status'] = 'failed'; s['reason'] = 'reviewer still finds mistakes the fixer could not put right'
            n = dict(passed=0, failed=0, open=0)
            for s in self.sectors: n[s['status']] += 1
            log(f"review round {rnd}: {n['passed']} passed, {n['failed']} failed, {n['open']} open; {len(changed)} sectors changed; reviewer calls used {self.rv.used}/{self.rv.budget}")
            self.save()
        for s in self.sectors:
            if s.get('frozen'): continue
            if s['status'] == 'open':
                s['status'] = 'failed'; s['reason'] = 'rounds or reviewer budget used up before two "right" votes'
            if s['status'] == 'failed' and s['versions']:      # keep the best version seen
                cur = s['version']; rep = numeric(sc, s, self.marks_of(s))
                if cur not in s['versions']: s['versions'][cur] = dict(marks=copy.deepcopy(self.marks_of(s)), score=(0 if rep['ok'] else 1, 0, weight((s.get('last') or {}).get('findings', [])), sum(len(v['bad']) for k, v in rep.items() if k != 'ok')))
                best = min(s['versions'], key=lambda v: (s['versions'][v]['score'], -v))
                if best != cur: self.restore(s, best)
                s['version_kept'] = best
            rep = numeric(sc, s, self.marks_of(s))
            if not rep['ok'] and s['status'] != 'passed':      # last tidy-up the numeric checks can do on their own
                s['auto_fixes_final'] = mk.jsonable(auto_fix(sc, self.marks_of(s), rep))
            s['numeric_final'] = numeric(sc, s, self.marks_of(s))
            s['card_after'] = self.keep_card(s, 'after')
            if self.before is not None: s['card_before'] = self.keep_before(s, None)
        return self.report()

    def numeric_only(self):
        """Without the reviewer: the numeric checks and the fixes they can make on their own, once per sector."""
        for s in self.sectors:
            marks = self.marks_of(s); auto = auto_fix(self.sc, marks, numeric(self.sc, s, marks))
            if auto: s['auto_fixes_final'] = mk.jsonable(auto)
            s['numeric_final'] = numeric(self.sc, s, self.marks_of(s)); s['status'] = 'not reviewed'; s['card_after'] = self.keep_card(s, 'after')
            if self.before is not None: s['card_before'] = self.keep_before(s, None)
        return self.report()

    def keep_before(self, s, old):
        sc = self.sc; frame, k = card_frame(sc, s['box'])
        lined = draw_card(sc.base, self.before, frame, k, s['box'], None, width=2, allowed=sc.lot); slab = draw_card(sc.slab, self.before, frame, k, s['box'], None, width=2, allowed=sc.lot & ~sc.keep_solid)
        both = np.hstack([lined, slab]) if lined.shape[1] < lined.shape[0] * 1.3 else np.vstack([lined, slab])
        path = self.out / 'sectors' / f"{s['id']}_before.jpg"; cv.imwrite(str(path), both, [cv.IMWRITE_JPEG_QUALITY, 88]); return path.name

    def report(self):
        secs = []
        for s in self.sectors:
            votes = [v['verdict'] for r in s['rounds'] for v in r['votes']]
            secs.append(dict(id=s['id'], box=s['box'], status=s['status'], reason=s.get('reason'), rounds=len(s['rounds']), votes=votes, reopened=bool(s.get('reopened')),
                             auto_fixes_final=s.get('auto_fixes_final'),
                             final_votes=dict(right=s['right'], wrong=s['wrong']), version_kept=s.get('version_kept'), last=s.get('last'),
                             numeric_final=s.get('numeric_final'), cards={k[5:]: s[k] for k in s if k.startswith('card_')}, history=s['rounds']))
        caught = sum(c['caught'] for c in self.controls)
        return dict(sectors=secs, controls=self.controls, controls_caught=f'{caught}/{len(self.controls)}', condition=self.condition,
                    reviewer_calls=self.rv.used, reviewer_errors=self.rv.errors,
                    passed=sum(s['status'] == 'passed' for s in self.sectors), failed=sum(s['status'] == 'failed' for s in self.sectors))


def paint_review(sc, fresh, worn, sectors, reviewer, out, log=print):
    """One realism call per sector on the painted result. Returns (answers per sector, tally of problems)."""
    items = []; frames = {}
    for s in sectors:
        frame, k = card_frame(sc, s['box']); frames[s['id']] = (frame, k)
        items.append(dict(key=f"{s['id']}-paint", prompt=PAINT_QUESTION.format(label=s['id'], kinds=list(PAINT_PROBLEMS)),
                          images=[('1_photo', draw_card(sc.base, None, frame, k, s['box'])), ('2_fresh', draw_card(fresh, None, frame, k, s['box'])), ('3_worn', draw_card(worn, None, frame, k, s['box']))]))
    items = items[:max(0, reviewer.left())]
    answers = reviewer.ask(items, ('realistic', 'not_realistic')); res = {}; tally = {}
    for s, a in zip(sectors, answers):
        if a is None: res[s['id']] = None; continue
        frame, k = frames[s['id']]; fs = []
        for f in (a.get('findings') or [])[:6]:
            if not isinstance(f, dict): continue
            p = str(f.get('problem')); tally[p] = tally.get(p, 0) + 1
            try: at = [round(float(f['x']) / k + frame[0], 1), round(float(f['y']) / k + frame[1], 1)]
            except (TypeError, ValueError, KeyError): at = None
            fs.append(dict(problem=p, image=f.get('image'), at=at, note=str(f.get('note', ''))[:240]))
        res[s['id']] = dict(verdict='realistic' if a['verdict'] == 'realistic' and not fs else 'not_realistic', findings=fs)
    log(f"paint review: {sum(1 for v in res.values() if v and v['verdict'] == 'realistic')}/{len(res)} sectors realistic; problems {tally}")
    return res, tally
