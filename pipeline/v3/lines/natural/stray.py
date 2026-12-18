"""Stray-stroke check on a magnet overlay (RE-090 switch `stray_cleanup`).

`python -m pipeline.v3.lines.natural stray --result RESULT --photo PHOTO --camera CAMERA --map MAP --lot LOT
    [--objects O --wires W] [--aerial A --coarse-aerial C --drone D --retraces R] [--marks MARKS --apply] --out DIR`

Every mark that is short (under `short_ft`) or not attached to a row or zone (no inherited row or zone) gets five
answers, each 'yes', 'no' or 'unclear', with the numbers behind it:

1. visible_paint -- supporting paint in the raw photo where the pavement there is visible: RE-080's audit detector
   (`grade.evidence.Evidence`: native strip detector, pavement test, blocked masks) along the mark. yes: the audit's
   `on_paint`; no: enough visible, sharp samples and at most the audit's `no_paint_share` of them on paint; else unclear.
2. aerial_support -- credible support in the placed aerial (`--aerial`; the coarse aerial only lends row and zone): a stroke along it (within `aerial_near_ft` and
   `aerial_deg`) for at least `aerial_cover` of its length, or its own aerial source lying within `aerial_far_ft`.
   unclear: aerial paint within `aerial_far_ft` of at least `aerial_some` of it.
3. part_of_marking -- part of a larger marking: an inherited row or zone; a piece of a longer line (same direction,
   on its line, near its extent); both ends on larger markings; or one end on a larger marking along it or square to
   it. unclear: one end touching a larger marking at another angle.
4. occlusion -- plausibly hidden in the raw photo: the share of it under a vehicle, shadow, temporary object, kept
   fixture or wire (slab class map, standing-object and wire layers). yes: at least `hidden_yes`; unclear: at least
   `hidden_some`, or an end within `hidden_touch_ft` of one.
5. purpose -- a structural marking by itself: arrow, accessibility symbol, zone or wedge edge, divider. unclear: a
   stroke within `glyph_near_ft` of an arrow or symbol (it may be part of the glyph).

Decision: delete only when all five answers are no; flag (stays painted, goes on the review list) when none is yes
and at least one is unclear; keep otherwise. With --apply and --marks, the renderer marks copy without the deleted
marks is written next to the ledger. No site name, coordinate or count is in the code.
"""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import cv2 as cv
import numpy as np

CHECKS = ('visible_paint', 'aerial_support', 'part_of_marking', 'occlusion', 'purpose')
GLYPHS = ('arrow', 'symbol')
STRUCTURAL = {'arrow': 'arrow', 'symbol': 'accessibility symbol', 'zone_edge': 'zone or wedge edge',
              'divider': 'divider'}
LARGER = ('stall_line', 'divider', 'zone_edge')


@dataclass(frozen=True)
class Settings:
    short_ft: float = 4.
    sample_ft: float = .25
    tile_ft: float = 50.
    part_ft: float = 1.
    piece_deg: float = 10.
    piece_offset_ft: float = .5
    piece_gap_ft: float = 2.
    square_deg: float = 15.
    aerial_near_ft: float = 1.
    aerial_far_ft: float = 3.
    aerial_deg: float = 15.
    aerial_cover: float = .5
    aerial_some: float = .25
    hidden_yes: float = .5
    hidden_some: float = .1
    hidden_touch_ft: float = 1.
    glyph_near_ft: float = 2.
    grow_px: int = 2
    sharp_share: float = .5


def length(p):
    p = np.asarray(p, float)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.


def dens(p, step):
    from ..magnet.merge import dens as _dens
    p = np.asarray(p, float)
    return _dens(p, step) if len(p) > 1 and length(p) > 0 else p[:1]


def directions(q):
    if len(q) < 2:
        return np.zeros(len(q))
    v = np.gradient(q, axis=0)
    return np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 180


def angle_diff(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 90) % 180 - 90)


def main_direction(p):
    p = np.asarray(p, float)
    d = p[-1] - p[0] if len(p) > 1 else np.array([1., 0.])
    if np.linalg.norm(d) < 1e-9:
        d = np.array([1., 0.])
    return float(np.degrees(np.arctan2(d[1], d[0])) % 180)


# --------------------------------------------------------------------------------------------------- candidates

def candidates(marks, inherited, s):
    """Ids of the marks that are short or not attached to a row or zone."""
    out = []
    for m in marks:
        rec = inherited.get(m['id'], {})
        if length(m['ground_ft']) < s.short_ft or not (rec.get('row') or rec.get('zone')):
            out.append(m['id'])
    return out


# ------------------------------------------------------------------------------------------------ the five checks

def visible_paint(stats, cfg, s):
    """Answer from the audit detector's stats along the mark (`Evidence.__call__`)."""
    vis_n = stats['eligible_samples']
    sharp_n = round(stats['open_sharp_fraction'] * stats['samples'])
    why = (f"{vis_n} of {stats['samples']} samples on visible pavement ({sharp_n} sharp); "
           f"paint on {stats['paint_fraction'] if stats['paint_fraction'] is None else round(stats['paint_fraction'], 2)} of them")
    if stats['on_paint']:
        return 'yes', why
    if (vis_n >= cfg.min_samples and sharp_n >= s.sharp_share * vis_n
            and (stats['paint_fraction'] or 0.) <= cfg.no_paint_share):
        return 'no', why
    return 'unclear', why


def aerial_support(q, t, own_ids, aerial, s):
    """aerial: {id: (samples, directions)} of every aerial stroke; own_ids: the mark's own aerial sources."""
    from scipy.spatial import cKDTree
    if not aerial:
        return 'no', dict(cover_near=0., cover_far=0., own=[]), 'no aerial strokes'
    ids = list(aerial)
    P = np.vstack([aerial[i][0] for i in ids]); T = np.concatenate([aerial[i][1] for i in ids])
    owner = np.repeat(np.arange(len(ids)), [len(aerial[i][0]) for i in ids])
    d, j = cKDTree(P).query(q)
    near = (d <= s.aerial_near_ft) & (angle_diff(t, T[j]) <= s.aerial_deg) if len(q) > 1 else d <= s.aerial_near_ft
    far = d <= s.aerial_far_ft
    own = []
    for i in own_ids:
        if i in aerial:
            dd = cKDTree(aerial[i][0]).query(q)[0]
            if dd.min() <= s.aerial_far_ft:
                own.append(dict(id=i, min_ft=round(float(dd.min()), 2), median_ft=round(float(np.median(dd)), 2)))
    nums = dict(cover_near=round(float(near.mean()), 3), cover_far=round(float(far.mean()), 3), own=own,
                nearest=ids[int(owner[j[np.argmin(d)]])], nearest_ft=round(float(d.min()), 2))
    if near.mean() >= s.aerial_cover or own:
        why = (f"its own aerial stroke {own[0]['id']} is {own[0]['median_ft']} ft away" if own else
               f"aerial paint runs along {near.mean():.0%} of it")
        return 'yes', nums, why
    if far.mean() >= s.aerial_some:
        return 'unclear', nums, f"aerial paint within {s.aerial_far_ft:g} ft of {far.mean():.0%} of it, not along it"
    return 'no', nums, f"no aerial paint along it (nearest {nums['nearest']} at {nums['nearest_ft']} ft)"


def part_of_marking(m, rec, others, s):
    """others: [(id, kind, pts, row_or_zone)] of the other marks."""
    if rec.get('row') or rec.get('zone'):
        return 'yes', dict(row=rec.get('row'), zone=rec.get('zone')), \
            f"inherits {'row ' + rec['row'] if rec.get('row') else 'zone ' + rec['zone']}"
    from shapely.geometry import LineString, Point
    p = np.asarray(m['ground_ft'], float); L = length(p); a = main_direction(p)
    ends = [Point(p[0]), Point(p[-1])]
    touches, pieces = [], []
    for oid, kind, op, attached in others:
        if oid == m['id'] or len(op) < 2:
            continue
        ol = LineString(op); oL = ol.length
        larger = attached or kind in LARGER or oL >= s.short_ft
        if not larger or oL <= L:
            continue
        b = main_direction(op)
        if angle_diff(a, b) <= s.piece_deg:
            u = np.array([np.cos(np.radians(b)), np.sin(np.radians(b))]); n = np.array([-u[1], u[0]])
            off = np.abs((p - op[0]) @ n); along = (p - op[0]) @ u; ext = (np.asarray(op) - op[0]) @ u
            gap = max(0., ext.min() - along.max(), along.min() - ext.max())
            if off.max() <= s.piece_offset_ft and gap <= s.piece_gap_ft and oL >= 2 * L:
                pieces.append(dict(id=oid, kind=kind, offset_ft=round(float(off.max()), 2), gap_ft=round(gap, 2)))
        for k, e in enumerate(ends):
            if ol.distance(e) <= s.part_ft:
                ang = float(angle_diff(a, b))
                touches.append(dict(end=k, id=oid, kind=kind, angle_deg=round(ang, 1)))
    nums = dict(pieces=pieces[:3], touches=touches[:6])
    if pieces:
        return 'yes', nums, f"a piece of the longer {pieces[0]['kind']} {pieces[0]['id']} ({pieces[0]['offset_ft']} ft across, {pieces[0]['gap_ft']} ft gap)"
    ends_on = {t['end'] for t in touches}
    if len(ends_on) == 2 and L > 0:
        return 'yes', nums, 'both ends on larger markings'
    square = [t for t in touches if t['angle_deg'] <= s.square_deg or t['angle_deg'] >= 90 - s.square_deg]
    if square:
        return 'yes', nums, f"an end on the {square[0]['kind']} {square[0]['id']}, {'along' if square[0]['angle_deg'] <= s.square_deg else 'square to'} it"
    if touches:
        return 'unclear', nums, f"an end touches the {touches[0]['kind']} {touches[0]['id']} at {touches[0]['angle_deg']} deg"
    return 'no', nums, 'not in a row or zone and not attached to a larger marking'


def occluders(cls, objects=None, wires=None, grow_px=2):
    """Per-cause occluder masks in the photo frame: slab classes vehicle, shadow, temporary, fixture, wire, plus the
    standing-object and wire layers (alpha > 8%), grown by `grow_px`."""
    from ...slab.common import CODE
    k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * grow_px + 1,) * 2)
    out = {}
    for name in ('vehicle', 'shadow', 'temporary', 'fixture', 'wire'):
        out[name] = cls == CODE[name]
    for name, lay in (('object', objects), ('wire', wires)):
        if lay is not None:
            a = (lay[..., -1] if lay.ndim == 3 else lay) > 20
            out[name] = out[name] | a if name in out else a
    return {n: cv.dilate(m.astype(np.uint8), k) > 0 for n, m in out.items() if m.any()}


def occlusion(photo_pts, ends_px, touch_px, occ, s):
    """photo_pts: (n, 2) samples in photo px; ends_px: (2, 2); touch_px: hidden_touch_ft in photo px at each end."""
    h, w = next(iter(occ.values())).shape if occ else (0, 0)
    xy = np.rint(photo_pts).astype(int)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    hid = np.zeros(len(xy), bool); causes = {}
    for name, m in occ.items():
        hit = np.zeros(len(xy), bool); hit[inside] = m[xy[inside, 1], xy[inside, 0]]
        if hit.any():
            causes[name] = round(float(hit.mean()), 3)
        hid |= hit
    share = float(hid.mean()) if len(hid) else 0.
    near = []
    for (x, y), r in zip(ends_px, touch_px):
        r = int(max(1, np.ceil(r))); x0, y0 = int(round(x)) - r, int(round(y)) - r
        for name, m in occ.items():
            win = m[max(0, y0):max(0, y0 + 2 * r + 1), max(0, x0):max(0, x0 + 2 * r + 1)]
            if win.size and win.any():
                near.append(name)
    nums = dict(hidden_share=round(share, 3), causes=causes, end_near=sorted(set(near)))
    if share >= s.hidden_yes:
        return 'yes', nums, f"{share:.0%} of it is under {', '.join(sorted(causes, key=lambda c: -causes[c]))} in the raw photo"
    if share >= s.hidden_some or near:
        return 'unclear', nums, (f"{share:.0%} under {', '.join(causes)}" if share >= s.hidden_some else
                                 f"an end is within {s.hidden_touch_ft:g} ft of {', '.join(sorted(set(near)))}") + ': possible, unproven'
    return 'no', nums, 'nothing in the raw photo could have hidden it'


def purpose(m, glyphs, s):
    """glyphs: [(id, pts)] of arrows and symbols."""
    kind = m['kind']
    if kind in STRUCTURAL:
        return 'yes', dict(kind=kind), f'it is a {STRUCTURAL[kind]}'
    from shapely.geometry import LineString, Point
    p = np.asarray(m['ground_ft'], float)
    g = LineString(p) if len(p) > 1 else Point(p[0])
    near = [i for i, q in glyphs if i != m['id'] and g.distance(LineString(q) if len(q) > 1 else Point(q[0])) <= s.glyph_near_ft]
    if near:
        return 'unclear', dict(kind=kind, glyphs=near[:4]), f"within {s.glyph_near_ft:g} ft of the glyph {near[0]}: may be part of it"
    return 'no', dict(kind=kind), f'a {kind} stroke with no structural role by itself'


def decide(answers):
    vals = [answers[c] for c in CHECKS]
    if all(v == 'no' for v in vals):
        return 'delete'
    if any(v == 'yes' for v in vals):
        return 'keep'
    return 'flag'


# --------------------------------------------------------------------------------------------------- evidence

def _evidence_stats(job):
    """One group of marks in its own process: the audit detector on the photo around them, stats per mark."""
    from shapely.geometry import box
    from ..grade.evidence import Evidence
    ids, bounds = job
    st = _STATE
    try:
        e = Evidence(st['photo'], st['ground'], box(*bounds), st['layers'], st['cfg'])
    except ValueError as err:
        return {i: dict(error=str(err)) for i in ids}
    out = {}
    for i in ids:
        q = st['samples'][i]
        r = e(q)
        r['samples'] = len(q)
        out[i] = r
    return out


_STATE = {}


def evidence(photo, ground, layers, samples, s, cfg=None, workers=4, log=print):
    """Audit-detector stats per mark id (samples: {id: ground pts}), one detector run per `tile_ft` tile."""
    from ..grade.geometry import Settings as GradeSettings
    cfg = cfg or GradeSettings()
    tiles = {}
    for i, q in samples.items():
        c = q.mean(0); key = tuple(np.floor(c / s.tile_ft).astype(int))
        tiles.setdefault(key, []).append(i)
    jobs = []
    for key, ids in sorted(tiles.items()):
        allp = np.vstack([samples[i] for i in ids])
        lo, hi = allp.min(0) - 1, allp.max(0) + 1
        jobs.append((ids, (*lo, *hi)))
    _STATE.update(photo=photo, ground=ground, layers=layers, samples=samples, cfg=cfg)
    out = {}
    if workers > 1 and len(jobs) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
            for k, r in enumerate(pool.map(_evidence_stats, jobs), 1):
                out.update(r); log(f'evidence tile {k}/{len(jobs)}')
    else:
        for k, j in enumerate(jobs, 1):
            out.update(_evidence_stats(j)); log(f'evidence tile {k}/{len(jobs)}')
    return out, cfg


# ------------------------------------------------------------------------------------------------------- run

def _source_records(docs):
    """{(layer, id): record} for every input stroke, keyed as the magnet names its sources."""
    from .magnet import _records
    out = {}
    for layer, doc, prefix in docs:
        for r in _records(doc):
            out[(layer, prefix + str(r['id']))] = r
    return out


def check(result, photo, ground, cls, lot, objects=None, wires=None, aerial=None, coarse=None, drone=None,
          retraces=None, settings=None, workers=4, log=print):
    """The stray ledger of a magnet overlay: one row per candidate with its five answers and the decision."""
    from .magnet import inherited, source_index
    s = settings or Settings()
    marks = result['marks']
    index = source_index(drone, aerial, coarse, retraces)
    inh = {m['id']: inherited(m, index) for m in marks}
    recs = _source_records([('aerial', aerial, ''), ('aerial', coarse, 'coarse/'), ('drone', drone, ''),
                            ('drone', retraces, 'retrace/')])
    cand = candidates(marks, inh, s)
    log(f'{len(cand)} candidates of {len(marks)} marks')
    by_id = {m['id']: m for m in marks}
    samples = {i: dens(by_id[i]['ground_ft'], s.sample_ft) for i in cand}
    hard = np.zeros(photo.shape[:2], bool)
    layers = (cls, lot, objects if objects is not None else np.zeros(photo.shape[:2], np.uint8),
              wires if wires is not None else np.zeros(photo.shape[:2], np.uint8), hard)
    ev, cfg = evidence(photo, ground, layers, samples, s, workers=workers, log=log)
    aer = {}
    for (layer, rid), r in recs.items():
        if layer != 'aerial' or rid.startswith('coarse/'):   # the placed aerial only
            continue
        pts = r.get('ground_ft') or r.get('points') or r.get('pts')
        if pts is None or len(pts) < 2:
            continue
        q = dens(np.asarray(pts, float), s.sample_ft)
        aer[rid] = (q, directions(q))
    others = [(m['id'], m['kind'], np.asarray(m['ground_ft'], float), bool(inh[m['id']].get('row') or inh[m['id']].get('zone')))
              for m in marks]
    glyphs = [(m['id'], np.asarray(m['ground_ft'], float)) for m in marks if m['kind'] in GLYPHS]
    occ = occluders(cls, objects, wires, s.grow_px)
    rows = []
    for i in cand:
        m = by_id[i]; q = samples[i]; t = directions(q); p = np.asarray(m['ground_ft'], float)
        rec = inh[i]
        ans, nums, why = {}, {}, {}
        st = ev.get(i, {})
        if 'error' in st or not st:
            ans['visible_paint'], why['visible_paint'] = 'unclear', f"detector: {st.get('error', 'no result')}"
            nums['visible_paint'] = st
        else:
            ans['visible_paint'], why['visible_paint'] = visible_paint(st, cfg, s)
            nums['visible_paint'] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in st.items()}
        own = [src['id'] for src in m['sources'] if src['layer'] == 'aerial' and not src['id'].startswith('coarse/')]
        ans['aerial_support'], nums['aerial_support'], why['aerial_support'] = aerial_support(q, t, own, aer, s)
        ans['part_of_marking'], nums['part_of_marking'], why['part_of_marking'] = part_of_marking(m, rec, others, s)
        ph = ground.to_photo(q)
        ends = ground.to_photo(p[[0, -1]])
        lo_, hi_ = ground.ppf(ends)
        ans['occlusion'], nums['occlusion'], why['occlusion'] = occlusion(ph, ends, s.hidden_touch_ft * np.sqrt(lo_ * hi_), occ, s)
        ans['purpose'], nums['purpose'], why['purpose'] = purpose(m, glyphs, s)
        reasons = []
        for src in m['sources']:
            r = recs.get((src['layer'], src['id']))
            if r and r.get('reason'):
                reasons.append(f"{src['layer']} {src['id']}: {r['reason']}")
        rows.append(dict(id=i, kind=m['kind'], tag=m['tag'], group=m['group'], length_ft=round(length(p), 2),
                         row=rec.get('row'), zone=rec.get('zone'), short=length(p) < s.short_ft,
                         attached=bool(rec.get('row') or rec.get('zone')),
                         sources=[f"{src['layer']}:{src['id']}" for src in m['sources']][:12], source_notes=reasons[:6],
                         centre_ft=np.round(p.mean(0), 2).tolist(), photo_px=np.round(ground.to_photo(p), 1).tolist(),
                         answers=ans, why=why, numbers=nums, decision=decide(ans)))
    summary = dict(marks=len(marks), candidates=len(cand),
                   decisions={d: sum(r['decision'] == d for r in rows) for d in ('delete', 'flag', 'keep')},
                   settings=asdict(s), detector='grade.evidence.Evidence (RE-080 audit detector) on the raw photo',
                   detector_settings=dict(min_samples=cfg.min_samples, paint_share=cfg.paint_share,
                                          no_paint_share=cfg.no_paint_share, paint_band_ft=cfg.paint_band_ft,
                                          sharp_px_ft=cfg.sharp_px_ft))
    return dict(summary=summary, rule=__doc__.split('\n\n')[1].strip(), rows=rows)


def apply(marks, ledger):
    """Renderer marks without the deleted ones (`stray_cleanup` on)."""
    gone = {r['id'] for r in ledger['rows'] if r['decision'] == 'delete'}
    return [m for m in marks if m['id'] not in gone]


def crops(ledger, panels, out, scale=4, pad_px=30, max_px=260, decisions=('delete', 'flag'), prefix='stray'):
    """One JPG per listed decision: the given panels [(title, image)] side by side around the stroke at `scale`, with
    magenta corner marks around it. Returns {id: file name}."""
    from ..grade.pictures import caption, jpg
    out = Path(out); out.mkdir(parents=True, exist_ok=True); names = {}
    h, w = panels[0][1].shape[:2]
    rows = [r for r in ledger['rows'] if r['decision'] in decisions]
    for k, r in enumerate(rows, 1):
        p = np.asarray(r['photo_px']); c = p.mean(0)
        x0, y0 = np.maximum(0, p.min(0) - pad_px).astype(int); x1, y1 = np.minimum([w, h], p.max(0) + pad_px).astype(int)
        if x1 - x0 > max_px: x0, x1 = int(max(0, c[0] - max_px / 2)), int(min(w, c[0] + max_px / 2))
        if y1 - y0 > max_px: y0, y1 = int(max(0, c[1] - max_px / 2)), int(min(h, c[1] + max_px / 2))
        bx0, by0 = (np.maximum([x0, y0], p.min(0) - 6) - [x0, y0]) * scale
        bx1, by1 = (np.minimum([x1, y1], p.max(0) + 6) - [x0, y0]) * scale
        tiles = []
        for title, img in panels:
            t = cv.resize(img[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
            L = 14
            for (ax, ay), (dx, dy) in (((bx0, by0), (1, 1)), ((bx1, by0), (-1, 1)), ((bx0, by1), (1, -1)), ((bx1, by1), (-1, -1))):
                ax, ay = int(ax), int(ay)
                cv.line(t, (ax, ay), (ax + dx * L, ay), (255, 0, 255), 2); cv.line(t, (ax, ay), (ax, ay + dy * L), (255, 0, 255), 2)
            tiles.append(caption(t, title))
        sep = np.full((tiles[0].shape[0], 8, 3), (30, 25, 25), np.uint8)
        row = tiles[0]
        for t in tiles[1:]:
            row = np.hstack([row, sep, t])
        name = f"{prefix}-{k:02d}-{r['decision']}-{r['id']}.jpg"
        jpg(out / name, caption(row, f"{r['decision']} {r['id']} ({r['kind']}, {r['tag']}, {r['length_ft']} ft) | "
                                     f"x{x0}-{x1} y{y0}-{y1}, {scale}x | " + ' | '.join(f'{c[:4]} {r["answers"][c]}' for c in CHECKS)))
        names[r['id']] = name
    return names


def read_classes(path, shape):
    """Slab class map as class codes (a palette, grey or legend-coloured PNG), in the photo frame."""
    from ...slab.common import CLASSES
    m = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if m is None:
        raise SystemExit(f'not readable: {path}')
    if m.ndim == 3:
        rgb, m = m[:, :, :3], np.zeros(m.shape[:2], np.uint8)
        for code, _, _, color in CLASSES:
            m[np.all(rgb == color[::-1], axis=-1)] = code
    if m.shape != shape[:2]:
        raise SystemExit(f'{path} is not in the photo frame ({m.shape} vs {shape[:2]})')
    return m


def _read_alpha(path, shape):
    m = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if m is None:
        raise SystemExit(f'not readable: {path}')
    m = m[..., -1] if m.ndim == 3 else m
    if m.shape != shape[:2]:
        raise SystemExit(f'{path} is not in the photo frame')
    return m


def main(argv=None):
    p = argparse.ArgumentParser(prog='natural stray', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--result', type=Path, required=True, help="the magnet's result.json (a copy of it)")
    p.add_argument('--photo', type=Path, required=True, help='the raw photo, in the magnet frame')
    p.add_argument('--camera', type=Path, required=True)
    p.add_argument('--map', type=Path, required=True, help='slab class map (vehicle, shadow, temporary, fixture, wire)')
    p.add_argument('--lot', type=Path, required=True)
    p.add_argument('--objects', type=Path); p.add_argument('--wires', type=Path)
    for name in ('aerial', 'coarse-aerial', 'drone', 'retraces'):
        p.add_argument('--' + name, type=Path, help=f"the magnet's --{name} input")
    p.add_argument('--marks', type=Path, help='renderer marks of this overlay (natural magnet output)')
    p.add_argument('--apply', action='store_true', help='stray_cleanup on: write the marks copy without deletions')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    from .ground import Ground
    read = lambda path: json.loads(path.read_text()) if path else None
    result, ground = read(a.result), Ground.load(a.camera)
    photo = cv.imread(str(a.photo))
    if photo is None:
        raise SystemExit(f'Photo not readable: {a.photo}')
    shift = max((float(np.abs(ground.to_photo(np.asarray(m['ground_ft'])) - np.asarray(m['photo_px'])).max())
                 for m in result['marks']), default=0.)
    if shift > .5:
        raise SystemExit(f'--camera is not the magnet camera: photo_px differ by {shift:.2f} px')
    cls = read_classes(a.map, photo.shape)
    lot = _read_alpha(a.lot, photo.shape) > 0
    objects = _read_alpha(a.objects, photo.shape) if a.objects else None
    wires = _read_alpha(a.wires, photo.shape) if a.wires else None
    ledger = check(result, photo, ground, cls, lot, objects, wires, read(a.aerial), read(a.coarse_aerial),
                   read(a.drone), read(a.retraces), workers=a.workers)
    ledger['inputs'] = {k: str(v) for k, v in vars(a).items() if isinstance(v, Path)}
    a.out.mkdir(parents=True, exist_ok=True)
    if a.apply:
        if not a.marks:
            raise SystemExit('--apply needs --marks')
        doc = json.loads(a.marks.read_text())
        kept = apply(doc['marks'], ledger)
        doc['note'] = (doc.get('note', '') + f"; stray_cleanup: {len(doc['marks']) - len(kept)} stray marks deleted "
                       f"(ledger {a.out / 'stray.json'})").lstrip('; ')
        doc['marks'] = kept
        (a.out / 'marks_clean.json').write_text(json.dumps(doc, indent=1))
        ledger['applied'] = dict(marks_in=len(json.loads(a.marks.read_text())['marks']), marks_out=len(kept),
                                 path=str(a.out / 'marks_clean.json'))
    (a.out / 'stray.json').write_text(json.dumps(ledger, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    print(json.dumps(ledger['summary']['decisions']), '->', a.out / 'stray.json')


if __name__ == '__main__':
    main()
