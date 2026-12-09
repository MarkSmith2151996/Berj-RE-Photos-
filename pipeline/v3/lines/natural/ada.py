"""Handicap groups rebuilt on the row's own stall slots.

Command: python -m pipeline.v3.lines.natural ada --marks marks.json --photo original.jpg --camera loop.json
           --map map.png --groups-from ZONES_DIR/ada_jobs.json --out OUT_DIR [--stage pick|build|all]
Faded blue paint is too weak to trace shape by shape, but the slots it sits in are known: every stall slot of the
layout (the space between two neighbouring stall lines of a row half) near a handicap group is drawn numbered on
the colour-boosted photo and on a blue-paint map, and GPT says which slots are access aisles (blue hatch) and which
are accessible stalls (blue side lines, wheelchair symbol). The code then builds the group:
  access aisle   - both side lines blue, hatch stripes measured in that aisle (angle and spacing of the blue paint,
                   best even grid); when too little paint shows, an even 2 ft hatch at 45 deg marked as a fill
  accessible stall - both side lines blue, one wheelchair symbol in the stall facing the aisle-side open end
Earlier marks of the group's zones are replaced. Writes marks.json and ada.json (per group: slots, answers,
measurements).
"""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from shapely.geometry import LineString, Polygon

from . import marks as mk
from . import pick
from .ground import Ground, boost, ticks
from .render import read_map
from .zones import grid_fit

STALL = ('stall', 'angled_stall')
VEHICLE = (2, 3, 4, 10)
PROMPT = '''This is a handicap (accessible) parking area of a parking lot, photographed by a drone. The blue paint is old and
FADED. Image 1: the colour-boosted photo; image 2: the same crop where every pixel bluer than the pavement around it
is painted bright cyan (cars, windows and shadows also show up: judge only the PAVEMENT between and beside the cars).
Both images show the row's parking slots outlined in thin white with a NUMBER in each slot.
Expected here: {expect}
An access aisle is a slot filled with blue diagonal hatch stripes. An accessible stall is a slot next to an aisle
with blue side lines and (often) a wheelchair symbol; a car may stand in it. Ordinary stalls have yellow/white lines.
Answer only with JSON: {{"aisles": [slot numbers], "accessible": [slot numbers], "note": "what you saw"}}
List a slot only when blue paint in or around that slot supports it; use [] when none.'''


def slots(marks):
    by = {}
    for e in marks:
        if e['kind'] == 'line' and e.get('type') in STALL and len(e['pts']) == 2:
            by.setdefault((e.get('group'), e.get('side')), []).append(e)
    out = []
    for (g, s), es in by.items():
        es.sort(key=lambda e: e.get('index') or 0)
        for a, b in zip(es, es[1:]):
            pa, pb = np.asarray(a['pts'], float), np.asarray(b['pts'], float)
            w = float(np.linalg.norm(pa[0] - pb[0]))
            if not 5 < w < 16: continue
            L = max(np.linalg.norm(pa[1] - pa[0]), np.linalg.norm(pb[1] - pb[0]))
            d = (pa[1] - pa[0] + pb[1] - pb[0]); d /= np.linalg.norm(d)
            q = np.array([pa[0], pa[0] + d * L, pb[0] + d * L, pb[0]])
            out.append(dict(row=g, side=s, lines=[a['id'], b['id']], poly=q.tolist(), axis=d.tolist(),
                            center=q.mean(axis=0).tolist(), width=w, depth=float(L)))
    return out


def blue_residual(photo):
    o = photo.astype(np.float32); blu = o[..., 0] - (o[..., 1] + o[..., 2]) / 2
    bg = cv.medianBlur(np.clip(blu + 128, 0, 255).astype(np.uint8), 41).astype(np.float32) - 128
    return blu - bg


def blue_view(photo, res):
    g = cv.cvtColor(photo, cv.COLOR_BGR2GRAY).astype(np.float32) * .55
    a = np.clip((res - 4) / 10, 0, 1)[..., None]
    return (np.repeat(g[..., None], 3, 2) * (1 - a) + np.array([255, 230, 40], np.float32) * a).astype(np.uint8)


def card(img, box, cand, ground, out):
    x0, y0, x1, y1 = [int(v) for v in box]; x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    c = img[y0:y1, x0:x1]; s = float(np.clip(1300 / c.shape[1], .8, 5.)); z = cv.resize(c, None, fx=s, fy=s, interpolation=cv.INTER_CUBIC)
    for k, sl in enumerate(cand):
        q = (ground.to_photo(sl['poly']) - [x0, y0]) * s
        cv.polylines(z, [np.round(q).astype(np.int32)], True, (255, 255, 255), 1, cv.LINE_AA)
        cx, cy = np.round(q.mean(axis=0)).astype(int); t = str(k + 1)
        cv.putText(z, t, (cx - 8, cy + 6), cv.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(z, t, (cx - 8, cy + 6), cv.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 1, cv.LINE_AA)
    cv.imwrite(str(out), z, [cv.IMWRITE_JPEG_QUALITY, 92]); return out


def paint_points(sl, ground, res, veh, step=.1, thr=7.):
    """Ground points inside a slot (0.3 ft in from its lines) where the photo is bluer than the pavement."""
    q = np.asarray(sl['poly']); poly = Polygon(q).buffer(-.3)
    if poly.is_empty: return np.zeros((0, 2)), 0
    x0, y0, x1, y1 = poly.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step)); G = np.c_[gx.ravel(), gy.ravel()]
    from shapely import contains_xy
    G = G[contains_xy(poly, G[:, 0], G[:, 1])]
    p = np.round(ground.to_photo(G)).astype(int)
    ok = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < res.shape[1]) & (p[:, 1] < res.shape[0]); G, p = G[ok], p[ok]
    free = ~veh[p[:, 1], p[:, 0]]; G, p = G[free], p[free]
    return G[res[p[:, 1], p[:, 0]] > thr], len(G)


def measure_hatch(P, axis):
    """Stripe direction and even grid from blue points: (dir, spacing ft, phase ft, hits) or None."""
    if len(P) < 40: return None
    a = np.asarray(axis); best = None
    for th in np.radians(np.arange(15, 166, 5)):          # stripes across the aisle, never along it
        c, s = np.cos(th), np.sin(th); d = np.array([a[0] * c - a[1] * s, a[0] * s + a[1] * c]); n = np.array([-d[1], d[0]])
        pr = P @ n; h, e = np.histogram(pr, bins=np.arange(pr.min() - .5, pr.max() + .6, .2))
        sharp = float(((h - h.mean()) ** 2).mean() / max(h.mean(), 1e-6))
        if best is None or sharp > best[0]: best = (sharp, d, n, h, e)
    _, d, n, h, e = best; h = np.convolve(h, [1, 2, 1], 'same')
    peaks = [(e[i] + e[i + 1]) / 2 for i in range(1, len(h) - 1) if h[i] >= h[i - 1] and h[i] >= h[i + 1] and h[i] >= .35 * h.max()]
    if len(peaks) < 3: return None
    g = grid_fit(np.array(peaks) * 10, lo=12, hi=45, tol=3)      # 1.2 - 4.5 ft between stripes
    if g is None: return None
    sp, ph = g[0] / 10, g[1] / 10
    hits = sum(1 for p in peaks if abs((p - ph) / sp - round((p - ph) / sp)) * sp < .3)
    return dict(dir=d.tolist(), spacing=sp, phase=ph, peaks=len(peaks), hits=hits)


def hatch(sl, meas):
    q = np.asarray(sl['poly']); poly = Polygon(q).buffer(-.15)
    if meas: d, sp, ph = np.asarray(meas['dir']), meas['spacing'], meas['phase']
    else:
        a = np.asarray(sl['axis']); th = np.radians(45); d = np.array([a[0] * np.cos(th) - a[1] * np.sin(th), a[0] * np.sin(th) + a[1] * np.cos(th)])
        sp, ph = 2., float(q.mean(axis=0) @ np.array([-d[1], d[0]]))
    n = np.array([-d[1], d[0]]); pr = q @ n; reach = 40.; out = []
    for k in range(int(np.floor((pr.min() - ph) / sp)), int(np.ceil((pr.max() - ph) / sp)) + 1):
        c = n * (ph + k * sp); seg = LineString([c - d * reach, c + d * reach]).intersection(poly)
        for g in getattr(seg, 'geoms', [seg]):
            if g.geom_type == 'LineString' and g.length > 1.: out.append(np.asarray(g.coords).tolist())
    return out


def extend_heads(marks, ground, res, veh, pav, thr=.2, min_n=500, max_new=2):
    """Rows whose painted blue head stalls are missing from the layout: add stall lines one row spacing beyond the
    end line while the next slot holds blue paint (and lies on pavement)."""
    by = {}
    for e in marks:
        if e['kind'] == 'line' and e.get('type') in STALL and len(e['pts']) == 2: by.setdefault((e.get('group'), e.get('side')), []).append(e)
    new = []
    for (grp, side), es in by.items():
        es.sort(key=lambda e: e.get('index') or 0)
        if len(es) < 3: continue
        for a, b, sgn in ((es[1], es[0], -1), (es[-2], es[-1], 1)):
            pa, pb = np.asarray(a['pts'], float), np.asarray(b['pts'], float); step = pb[0] - pa[0]; idx = b.get('index') or 0
            for k in range(1, max_new + 1):
                q = np.array([pb[0] + (k - 1) * step, pb[1] + (k - 1) * step, pb[1] + k * step, pb[0] + k * step])
                P, n = paint_points(dict(poly=q.tolist()), ground, res, veh)
                c = np.round(ground.to_photo([q.mean(axis=0)])[0]).astype(int)
                on = 0 <= c[1] < pav.shape[0] and 0 <= c[0] < pav.shape[1] and pav[c[1], c[0]]
                if n < min_n or len(P) / n < thr or not on: break
                line = dict(b, id=f'{b["id"]}+{k}', pts=(pb + k * step).tolist(), index=idx + sgn * k, color='blue', source='paint',
                            ada=True, length_source='row extended over blue paint', extended=True)
                new.append(line)
    return new


def blue_slots(S, ground, res, veh, thr=.15, min_n=400):
    out = []
    for sl in S:
        P, n = paint_points(sl, ground, res, veh)
        if n >= min_n and len(P) / n >= thr: out.append((sl, len(P) / n, P))
    return out


def build_measured(marks, groups, ground, res, veh, pav):
    """Code-only handicap groups: rows extended over blue paint, then every slot with blue paint classified by its
    paint (an even hatch grid = access aisle, otherwise accessible stall with a symbol)."""
    marks = [dict(m) for m in marks]
    ext = extend_heads(marks, ground, res, veh, pav); marks += ext
    S = slots(marks); found = blue_slots(S, ground, res, veh)
    def group_of(sl):
        c = ground.to_photo([sl['center']])[0]
        for grp in groups:
            x0, y0, x1, y1 = grp['box']
            if x0 <= c[0] <= x1 and y0 <= c[1] <= y1: return grp['ids'][0], grp['ids']
        return None, None
    per = {}; listed = []
    for sl, share, P in found:
        zid, ids = group_of(sl)
        if zid is None:      # blue outside every traced handicap area: car reflections and sky-lit shadows read blue too
            listed.append(dict(slot=sl['lines'], share=round(share, 3), note='blue slot outside the traced handicap areas: listed, not drawn')); continue
        per.setdefault(zid, dict(ids=ids, slots=[]))['slots'].append((sl, share, P))
    byid = {m['id']: m for m in marks}; recs = []
    drop = set()
    for zid, gg in per.items(): drop |= set(gg['ids'])
    # the GPT-picked aisles (outline edges p*e*, hatch p*h*) and symbols stay; loose blue lines give way to the slot
    # build, which turns the slot lines blue and adds a symbol to an accessible stall that has none yet
    marks = [m for m in marks if not (m.get('zone') in drop and m['kind'] == 'line' and '/l' in m['id'])]
    picked_sym = {}
    for m in marks:
        if m['kind'] == 'symbol' and m.get('zone') in drop: picked_sym.setdefault(m['zone'], []).append(np.asarray(m['center'], float))
    byid = {m['id']: m for m in marks}
    from shapely import contains_xy
    hatch_mid = {}
    for m in marks:
        if m['kind'] == 'stripe' and m.get('zone') in drop: hatch_mid.setdefault(m['zone'], []).append(np.asarray(m['pts'], float).mean(axis=0))
    for zid, gg in per.items():
        rec = dict(zone=zid, ids=gg['ids'], aisles=[], accessible=[])
        for k, (sl, share, P) in enumerate(gg['slots']):
            for lid in sl['lines']:
                if lid in byid: byid[lid].update(color='blue', zone=zid, ada=True)
            meas = measure_hatch(P, sl['axis'])
            mids = np.array([q for z in gg['ids'] for q in hatch_mid.get(z, [])]).reshape(-1, 2)
            if len(mids) and contains_xy(Polygon(sl['poly']), mids[:, 0], mids[:, 1]).sum() >= 2:
                rec['aisles'].append(dict(slot=sl['lines'], share=round(share, 3), hatch='GPT-picked aisle hatch inside the slot')); continue
            if meas and meas['hits'] >= 3 and 1.2 <= meas['spacing'] <= 4.5:
                for j, sg in enumerate(hatch(sl, meas)):
                    marks.append(dict(id=f'{zid}/aisle{k}h{j}', kind='stripe', color='blue', pts=sg, zone=zid, source='paint', type='access_aisle'))
                rec['aisles'].append(dict(slot=sl['lines'], share=round(share, 3), hatch=meas))
            else:
                c = np.asarray(sl['center']); a = np.asarray(sl['axis'])
                syms = np.array([q for z in gg['ids'] for q in picked_sym.get(z, [])]).reshape(-1, 2)
                has = bool(len(syms) and contains_xy(Polygon(sl['poly']), syms[:, 0], syms[:, 1]).any())
                if not has:
                    marks.append(dict(id=f'{zid}/slotsym{k}', kind='symbol', color='blue', center=(c + a * .1 * sl['depth']).tolist(),
                                      heading_deg=float(np.degrees(np.arctan2(a[1], a[0]))), size_ft=3.5, zone=zid, source='paint', type='ada_symbol'))
                rec['accessible'].append(dict(slot=sl['lines'], share=round(share, 3), symbol='picked' if has else 'added'))
        recs.append(rec)
    keep_ext = {l for r in recs for k in ('aisles', 'accessible') for x in r[k] for l in x['slot']}
    marks = [m for m in marks if not m.get('extended') or m['id'] in keep_ext]      # rows extended only where a group uses the slot
    if listed: recs.append(dict(zone='listed', slots=listed))
    return marks, recs, [e['id'] for e in ext if e['id'] in keep_ext]


def build(marks, groups, cand_by, ground, res, veh):
    marks = [dict(m) for m in marks]; byid = {m['id']: m for m in marks}; recs = []
    for gi, grp in enumerate(groups):
        ans = grp.get('answer') or {}; cand = cand_by[gi]; zid = grp['ids'][0]
        aisles = [cand[k - 1] for k in ans.get('aisles', []) if 1 <= k <= len(cand)]
        acc = [cand[k - 1] for k in ans.get('accessible', []) if 1 <= k <= len(cand)]
        if not aisles and not acc: recs.append(dict(group=grp['ids'], built=False, note=ans.get('note'))); continue
        gone = set(grp['ids'])
        marks = [m for m in marks if not (m.get('zone') in gone and m['kind'] in ('line', 'stripe', 'symbol', 'outline'))]
        byid = {m['id']: m for m in marks}; rec = dict(group=grp['ids'], aisles=[], accessible=[], note=ans.get('note'))
        for sl in aisles + acc:
            for lid in sl['lines']:
                if lid in byid: byid[lid].update(color='blue', zone=zid, ada=True)
        for k, sl in enumerate(aisles):
            P, n = paint_points(sl, ground, res, veh); meas = measure_hatch(P, sl['axis'])
            src = 'paint' if meas and meas['hits'] >= 3 else 'aerial'
            for j, s in enumerate(hatch(sl, meas if src == 'paint' else None)):
                marks.append(dict(id=f'{zid}/aisle{k}h{j}', kind='stripe', color='blue', pts=s, zone=zid, source=src, type='access_aisle'))
            rec['aisles'].append(dict(slot=sl['lines'], blue_points=len(P), sampled=n, hatch=meas, source=src))
        for k, sl in enumerate(acc):
            P, n = paint_points(sl, ground, res, veh); share = len(P) / max(n, 1)
            c = np.asarray(sl['center']); a = np.asarray(sl['axis'])
            marks.append(dict(id=f'{zid}/sym{k}', kind='symbol', color='blue', center=(c + a * .1 * sl['depth']).tolist(),
                              heading_deg=float(np.degrees(np.arctan2(a[1], a[0]))), size_ft=3.5, zone=zid,
                              source='paint' if share > .06 else 'neighbour', type='ada_symbol'))
            rec['accessible'].append(dict(slot=sl['lines'], blue_share=round(share, 3)))
        recs.append(dict(rec, built=True))
    return marks, recs


def main(argv=None):
    p = argparse.ArgumentParser(prog='natural ada', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--marks', type=Path, required=True); p.add_argument('--photo', type=Path, required=True)
    p.add_argument('--camera', type=Path, required=True); p.add_argument('--map', type=Path, required=True)
    p.add_argument('--groups-from', type=Path, required=True, help='ada_jobs.json from zones --stage ada (ids and photo box per group)')
    p.add_argument('--out', type=Path, required=True); p.add_argument('--stage', choices=('pick', 'build', 'all'), default='all')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--lot', type=Path, help='pavement mask (extended rows must stay on it)')
    p.add_argument('--extra-pavement', type=Path)
    p.add_argument('--measured', action='store_true', help='build from the measured blue paint (row ends extended, slots classified by paint)')
    a = p.parse_args(argv); a.out.mkdir(parents=True, exist_ok=True)
    g = Ground.load(a.camera); photo = cv.imread(str(a.photo)); res = blue_residual(photo)
    veh = cv.dilate(np.isin(read_map(a.map), VEHICLE).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    marks = mk.load(a.marks); S = slots(marks)
    groups = json.loads(a.groups_from.read_text())['jobs']; cand_by = []
    for grp in groups:
        x0, y0, x1, y1 = grp['box']
        cand = [s for s in S if x0 + 20 <= g.to_photo([s['center']])[0][0] <= x1 - 20 and y0 + 10 <= g.to_photo([s['center']])[0][1] <= y1 - 10]
        cand.sort(key=lambda s: tuple(np.round(g.to_photo([s['center']])[0][::-1] / 40)))
        cand_by.append(cand)
    state = a.out / 'ada.json'
    if a.stage in ('pick', 'all') and not a.measured:      # the measured build reads only the paint, no GPT answers
        pb, bv = boost(photo, 2.4, 1.15), blue_view(photo, res); jobs = []
        for grp, cand in zip(groups, cand_by):
            i1 = card(pb, grp['box'], cand, g, a.out / f"{grp['job']}_slots_photo.jpg")
            i2 = card(bv, grp['box'], cand, g, a.out / f"{grp['job']}_slots_blue.jpg")
            jobs.append((grp['job'], [i1, i2], PROMPT.format(expect=', '.join(grp['ids']) + ' - one handicap group (aisle(s) and accessible stall(s))'),
                         a.out / f"{grp['job']}_slots.answer.txt"))
        r = pick.ask_many(jobs, a.workers)
        for grp in groups: grp['answer'] = r.get(grp['job'], (None, {}))[0]
        state.write_text(json.dumps(dict(groups=[dict(job=x['job'], ids=x['ids'], box=x['box'], answer=x.get('answer'),
                                                      candidates=[c['lines'] for c in cb]) for x, cb in zip(groups, cand_by)]), indent=1))
    if a.measured:
        from .render import read_mask
        pav = read_mask(a.lot) > 0
        if a.extra_pavement: pav |= read_mask(a.extra_pavement) > 0
        out, recs, ext = build_measured(marks, groups, g, res, veh, pav)
        mk.save(a.out / 'marks.json', out, g, note='handicap groups from measured blue paint (natural ada --measured)')
        (a.out / 'ada_measured.json').write_text(json.dumps(dict(extended=ext, groups=recs), indent=1, default=float))
        print('extended', ext); print(json.dumps(recs, default=float)[:3000]); return
    if a.stage in ('build', 'all'):
        st = json.loads(state.read_text())['groups']
        for grp, s in zip(groups, st): grp['answer'] = s.get('answer')
        out, recs = build(marks, groups, cand_by, g, res, veh)
        mk.save(a.out / 'marks.json', out, g, note='handicap groups rebuilt on stall slots (natural ada)')
        st2 = json.loads(state.read_text()); st2['built'] = recs; state.write_text(json.dumps(st2, indent=1))
        print(json.dumps(recs)[:2000])


if __name__ == '__main__':
    main()
