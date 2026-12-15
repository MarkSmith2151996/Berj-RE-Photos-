"""Finish one screenshot trace with the replay chain plus three general reviewer rules.

Stages (each reuses the replay tools; nothing here names a site):
- ``retrace``: one focused session redraws only the chosen zone kinds (by default accessible groups,
  curved and sign zones), optionally only those reaching into an area of interest. Stall lines and
  wedge outlines are locked and shown only as read-only context.
- ``review``: the replay auditor's geometric flags plus parent rule leads go to one blind shape reviewer
  whose rules gain the three extra rules below, then one fix session; every correction passes the
  replay source gate (local paint precision and explained paint may not fall).
- ``rules``: the parent re-checks rule A on the result and trims a divider at the zone edge only when
  the same source gate passes.
- ``colour``: one colour per row, decided from the row's best-visible paint.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import time

import cv2 as cv
import numpy as np
from shapely.geometry import LineString, Polygon, shape as as_shape
from shapely.ops import unary_union

from ..replay import shape_pass
from ..replay.audit import audit
from ..replay.colour import label, samples
from ..replay.evaluate import dump, load, score
from ..replay.focused import KEYS, subset
from ..replay.render import boost, clip, render
from ..replay.review import REVIEW, review
from ..replay.session import DOCS, FORMAT, FIX, launch


@dataclass(frozen=True)
class Settings:
    target_kinds: tuple = ('handicap', 'curved', 'sign')
    area_min_share: float = .2          # a target must have this share of its clip inside the area of interest
    striped_kinds: tuple = ('wedge', 'handicap', 'sign', 'curved', 'other')  # zones that can hold a stripe family
    inside_tol_px: float = 1.5          # a divider may touch a zone edge by this much (rule A)
    min_inside_px: float = 4.           # shorter intrusions are ignored (rule A)
    geometric_flags: tuple = ('angle', 'striped_zone', 'spacing', 'near_duplicate', 'ends')
    colour_best_share: float = .5       # lines with at least this share of the row's best support count as best-visible
    colour_min_samples: int = 5
    colour_majority: float = .55        # same vote share the line labeller uses
    pitch_share: float = .52        # sample pitch = this share of the median stall length (as replay.colour)
    pitch_fallback: float = .02     # ... or this share of the image's short side when there are no stall lines
    white_min_delta_l: float = 3.  # a white vote needs this much lightness over the pavement (as replay.colour)
    retrace_timeout: int = 2700
    review_timeout: int = 1800


RETRACE = '''Retrace only the target areas listed in targets.json: accessible (handicap) groups and
curved or sign zones. Work only inside this folder; no external files, network or subagents. Read
method.md and lessons.md. Your output is a replacement subset for exactly those targets, not the full
trace. locked.png and locked-shapes.png are read-only context (stall lines and wedge outlines that stay
as they are): do not output or redraw any of those markings, and do not output unrelated dividers or
arrows. targets.json gives each target's kind, group and pixel bounding box only; it is a pointer to
where to look, not geometry to copy. First create and inspect close-up nearest-neighbour crops with
absolute pixel ticks of each target area in raw and boosted colour. Use Python math yourself (numpy,
cv2, shapely): isolate blue from local pavement and non-paint, search stripe angle, pitch and phase
against exposed evidence, use polygon unions and subtract usable bays as needed. An accessible area
follows its real painted outline, not a box around it, and its stripes are one evenly spaced family.
A divider stops at the edge of a wedge or striped zone and never runs inside it. Inspect your rendered
result and log the measured support, methods, ambiguities and the rationale for each target in
investigation.md. Keep the accessible aisles and bays distinguished. Use one consistent shared grid
where evidence supports one physical family. Draw only paint as explicit strokes; the clip boundary is
not itself a painted line. Every line you output names its owning zone in `zone`, and that zone is in
your output. Use stable descriptive IDs. Leave a target out only if the source shows no paint there,
and say so in investigation.md.

''' + FORMAT

EXTRA_RULES = '''
Also apply three more general rules. (A) A row's divider stops at the edge of a wedge or striped
zone and never runs inside it; propose an endpoint trim where one does. (B) All stall lines in one
row share one colour, decided from the row's best-visible paint, never line by line. Do not change
colours in corrections (a separate measured step applies one colour per row); instead list in
row_colours (array of {row, colour, evidence}) the colour each row's best-visible paint shows.
(C) An accessible (handicap) area follows its real painted outline, and its stripes are one evenly
spaced family; propose an outline or stripe-family correction where it does not. rule-leads.json
lists parent measurements for rules A and B; judge them like audit leads.
'''


def poly(zone):
    return clip(zone)


def targets(data, s=Settings(), area=None):
    """Zone IDs of the target kinds, closed over their group, optionally only where they reach into `area`."""
    zones = [z for z in data['zones'] if z['kind'] in s.target_kinds]
    pick = set()
    for z in zones:
        p = poly(z)
        if area is None or (p.area and p.intersection(area).area >= s.area_min_share*p.area):
            pick.add(z['id'])
    groups = {z.get('group') for z in zones if z['id'] in pick and z.get('group')}
    pick |= {z['id'] for z in zones if z.get('group') and z.get('group') in groups}
    return pick


def merge(data, replacement, target):
    """Replace the target zones and the non-stall lines and grids they own; everything else is kept as is."""
    if any(x['kind'] == 'stall_line' for x in replacement['lines']) or any(
            x['kind'] == 'wedge' for x in replacement['zones']):
        raise ValueError('Retrace attempted to add locked marking types')
    owned = {z['id'] for z in replacement['zones']}
    if any(x.get('zone') not in owned for x in replacement['lines']):
        raise ValueError('Retrace attempted to add an unowned line')
    if any(set(g['zones']) - owned for g in replacement['grids']):
        raise ValueError('Retrace grid clips an unknown zone')
    out = deepcopy(data)
    out['lines'] = [x for x in out['lines'] if x['kind'] == 'stall_line' or x.get('zone') not in target]
    out['zones'] = [x for x in out['zones'] if x['id'] not in target]
    grids = []
    for g in out['grids']:
        rest = [z for z in g['zones'] if z not in target]
        if rest:
            grids.append({**g, 'zones': rest})
    out['grids'] = grids
    for k in KEYS:
        out[k] = out[k] + deepcopy(replacement[k])
    ids = [x['id'] for k in KEYS for x in out[k]]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate marking IDs')
    return out


def stage_retrace(source, data, work, target):
    work = Path(work)
    work.mkdir(mode=0o700, parents=True)
    shutil.copyfile(source, work/'source.png')
    for name in ('method.md', 'lessons.md'):
        shutil.copyfile(DOCS/name, work/name)
    shutil.copyfile(Path(shape_pass.__file__).with_name('render.py'), work/'render.py')
    image = cv.imread(str(source))
    locked = subset(data, {z['id'] for z in data['zones'] if z['kind'] == 'wedge'}, stalls=True)
    for name, view in [('boosted', boost(image)), ('locked', render(image, locked)),
                       ('locked-shapes', render(image, locked, 'shapes'))]:
        cv.imwrite(str(work/f'{name}.png'), view)
        if name.startswith('locked'):
            (work/f'{name}.png').chmod(0o400)
    rows = []
    for z in data['zones']:
        if z['id'] in target:
            x0, y0, x1, y1 = poly(z).bounds
            rows.append(dict(kind=z['kind'], group=z.get('group'), box_px=[round(v) for v in (x0, y0, x1, y1)]))
    # Merge each group into one pointer: the session gets where to look, not the old outline.
    by = defaultdict(list)
    for r in rows:
        by[(r['kind'], r['group'] or tuple(r['box_px']))].append(r['box_px'])
    pointers = [dict(kind=k[0], box_px=[min(b[0] for b in v), min(b[1] for b in v), max(b[2] for b in v), max(b[3] for b in v)])
                for k, v in by.items()]
    (work/'targets.json').write_text(json.dumps(dict(targets=pointers), indent=1))
    return locked


def run_retrace(source, base, work, out, model, s=Settings(), area=None):
    data = load(base)
    target = targets(data, s, area)
    stage_retrace(source, data, work, target)
    receipt = launch(Path(work), RETRACE, s.retrace_timeout, model=model, effort='xhigh')
    if receipt['exit']:
        raise RuntimeError(receipt)
    result = merge(data, load(Path(work)/'result.json'), target)
    render(cv.imread(str(source)), result)   # validates every clip and grid
    dump(out, result)
    return dict(targets=sorted(target), receipt=receipt)


def zone_family(data, s=Settings()):
    """Zones that hold a stripe family (grid or explicit stripes) or are wedges: rule A's no-entry areas."""
    striped = {i for g in data['grids'] for i in g['zones']} | {
        l.get('zone') for l in data['lines'] if l['kind'] == 'stripe'}
    return {z['id']: poly(z) for z in data['zones'] if z['kind'] == 'wedge' or
            (z['id'] in striped and z['kind'] in s.striped_kinds)}


def divider_intrusions(data, s=Settings()):
    """Rule A: dividers (and row-owned lines of kind divider) running inside a wedge or striped zone."""
    zones = zone_family(data, s)
    out = []
    for l in data['lines']:
        if l['kind'] != 'divider' or (l.get('zone') in zones):
            continue
        line = LineString(l['points'])
        for zid, p in zones.items():
            inside = line.intersection(p.buffer(-s.inside_tol_px))
            if inside.length >= s.min_inside_px:
                out.append(dict(id=l['id'], row=l.get('row'), zone=zid, inside_px=round(inside.length, 2)))
    return out


def mixed_rows(data):
    rows = defaultdict(Counter)
    for l in data['lines']:
        if l['kind'] == 'stall_line' and l.get('row'):
            rows[l['row']][l.get('color')] += 1
    return {r: dict(c) for r, c in rows.items() if len(c) > 1}


def rule_leads(data, s=Settings()):
    return dict(rule_a_divider_inside_zone=divider_intrusions(data, s), rule_b_mixed_row_colours=mixed_rows(data))


def trim_divider(line, zones, s=Settings()):
    """Cut the parts of a divider inside the no-entry zones; keep the longest outside piece."""
    rest = LineString(line['points']).difference(unary_union([p.buffer(-s.inside_tol_px) for p in zones]))
    parts = [g for g in getattr(rest, 'geoms', (rest,)) if g.geom_type == 'LineString' and g.length > 0]
    if not parts:
        return None
    keep = max(parts, key=lambda g: g.length)
    return {**line, 'points': [list(map(float, c)) for c in keep.coords]}


def enforce_rule_a(source, data, pixel_ft, s=Settings()):
    """Trim residual rule-A intrusions one divider at a time, each kept only if the replay source gate passes."""
    h, w = cv.imread(str(source)).shape[:2]
    field = score.PaintField(cv.imread(str(source)), np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]), pixel_ft)
    current, ledger = deepcopy(data), []
    zones = zone_family(data, s)
    for hit in divider_intrusions(data, s):
        idx = next(i for i, l in enumerate(current['lines']) if l['id'] == hit['id'])
        line = current['lines'][idx]
        new = trim_divider(line, [p for z, p in zones.items() if LineString(line['points']).intersects(p)], s)
        row = dict(hit, status='reverted')
        if new is None or new['points'] == line['points']:
            row.update(reason='nothing outside the zone')
            ledger.append(row)
            continue
        candidate = deepcopy(current)
        candidate['lines'][idx] = new
        roi = LineString(line['points']).buffer(6).envelope
        old, after = (shape_pass.local_score(field, g, roi) for g in (current, candidate))
        row.update(before=old, after=after, trimmed_px=round(LineString(line['points']).length - LineString(new['points']).length, 2))
        if all(after[k] >= old[k] for k in old):
            current, row['status'] = candidate, 'kept'
        else:
            row['reason'] = 'local source precision or explained paint decreased'
        ledger.append(row)
    return current, ledger


def scoped(before, proposed, corrections):
    """Keep only the fix session's in-scope edits: out-of-scope records are restored from the candidate."""
    allowed = {i for c in corrections for i in c.get('ids', [])} | {i for c in corrections for i in c.get('add_ids', [])}
    out, restored = {k: [] for k in KEYS}, []
    new = {r['id']: (k, r) for k in KEYS for r in proposed.get(k, [])}
    for k in KEYS:
        for r in before[k]:
            if r['id'] in allowed:
                if r['id'] in new and new[r['id']][0] == k:
                    out[k].append(new[r['id']][1])
                continue
            out[k].append(r)
            if new.get(r['id'], (k, r)) != (k, r):
                restored.append(r['id'])
        old = {r['id'] for r in before[k]}
        out[k].extend(r for r in proposed.get(k, []) if r['id'] in allowed and r['id'] not in old)
        restored.extend(r['id'] for r in proposed.get(k, []) if r['id'] not in allowed and r['id'] not in old)
    return {**before, **out}, sorted(set(restored))


def run_review(source, candidate, work, out, model, pixel_ft, s=Settings(), focus=None):
    """Auditor leads + rule leads -> one ruled blind review -> one fix -> replay source gate.

    Resumes after finished sessions (review.json and the fix result present)."""
    work = Path(work)
    data = load(candidate)
    fix = work.with_name(work.name+'-fix')
    if (work/'review.json').is_file() and (fix/'result.json').is_file():
        verdict = load(work/'review.json')
        proposed, restored = scoped(data, load(fix/'result.json'), verdict['corrections'])
        locked = load(work.parent/f'{work.name}-locked.json')
        result, ledger = shape_pass.gate(cv.imread(str(source)), data, proposed, verdict['corrections'], locked, set(), pixel_ft)
        dump(fix/'gate.json', dict(corrections=ledger, restored_out_of_scope=restored))
        dump(out, result)
        rl = load(work.parent/f'{work.name}-rule-leads.json')
        return dict(corrections=len(verdict['corrections']), kept=sum(r.get('status') == 'kept' for r in ledger),
                    restored_out_of_scope=restored, rule_leads={k: len(v) for k, v in rl.items()}, resumed=True)
    flags = audit(data)
    leads = sorted(r['id'] for r in flags['lines'] if set(r['flags']) & set(s.geometric_flags))
    rl = rule_leads(data, s)
    leads = sorted(set(leads) | {r['id'] for r in rl['rule_a_divider_inside_zone']})
    side = work.parent
    dump(side/f'{work.name}-flags.json', flags)
    dump(side/f'{work.name}-audit-leads.json', dict(prior_unsure=[], new_leads=leads))
    dump(side/f'{work.name}-rule-leads.json', rl)
    locked = subset(data, {z['id'] for z in data['zones'] if z['kind'] == 'wedge'}, stalls=True)
    dump(side/f'{work.name}-locked.json', locked)
    extras = {'audit-leads.json': side/f'{work.name}-audit-leads.json', 'rule-leads.json': side/f'{work.name}-rule-leads.json'}
    prompt = REVIEW + shape_pass.RULES + EXTRA_RULES
    if focus is not None:
        extras['focus.png'] = focus
        prompt += ('\nfocus.png (released with the candidate) outlines in magenta the part of this image whose '
                   'markings will be used; spend your review time there first. Corrections elsewhere are allowed '
                   'but not needed.\n')
    verdict = review(work, source, candidate, s.review_timeout, prompt=prompt, extras=extras, model=model, effort='xhigh')
    fix = work.with_name(work.name+'-fix')
    fix.mkdir(mode=0o700)
    for name, path in [('source.png', source), ('candidate.json', candidate), ('review.json', work/'review.json'),
                       ('render.py', Path(shape_pass.__file__).with_name('render.py')), ('boosted.png', work/'boosted.png')]:
        shutil.copyfile(path, fix/name)
    receipt = launch(fix, FIX + '\nPreserve candidate metadata; preserve stall centerline on endpoint trims. '
                     'Merge split wedges only inside their original outer envelope, with one grid each. '
                     'Do not omit review.json corrections without reporting why. Output a full replay trace.',
                     s.review_timeout, model=model, effort='xhigh')
    if receipt['exit']:
        raise RuntimeError(receipt)
    proposed, restored = scoped(data, load(fix/'result.json'), verdict['corrections'])
    result, ledger = shape_pass.gate(cv.imread(str(source)), data, proposed, verdict['corrections'], locked, set(), pixel_ft)
    dump(fix/'gate.json', dict(corrections=ledger, restored_out_of_scope=restored))
    dump(out, result)
    return dict(corrections=len(verdict['corrections']), kept=sum(r.get('status') == 'kept' for r in ledger),
                restored_out_of_scope=restored, leads=len(leads), rule_leads={k: len(v) for k, v in rl.items()})


def snap(colour, delta_b, clusters, origin, palette, neutral_as=None):
    """Map a reading outside the site's palette to an allowed colour.

    A neutral (white) reading is inside the labeller's neutral band, so it is not measurably blue or yellow; the
    site input ``neutral_as`` says which palette colour faded paint belongs to. Otherwise the nearest pole in b* wins."""
    if not palette or colour in palette:
        return colour
    if colour == 'white' and neutral_as in palette:
        return neutral_as
    poles = {c: (clusters[c][1] if c in clusters else origin[1]) for c in palette}
    if delta_b is None:
        return min(palette, key=lambda c: abs(poles[c]-origin[1]))
    return min(palette, key=lambda c: abs(delta_b-poles[c]))


def row_colours(image, data, s=Settings(), palette=None, neutral_as=None):
    """One colour per row from its best-visible paint; zones and non-row lines keep the line labeller's reading.

    ``palette`` (optional site input, e.g. ('yellow', 'blue')) lists the paint colours a lot actually uses; a
    reading outside it (a row, zone or stroke measured white) is mapped to the nearest allowed pole and logged."""
    labelled, meas = label(image, data)
    clusters = {k: np.asarray(v) for k, v in meas['clusters_delta_ab'].items()}
    origin, noise = clusters['white'], meas['neutral_band_b']
    lab = cv.cvtColor(image.astype(np.float32)/255, cv.COLOR_BGR2LAB)
    sizes = [np.linalg.norm(np.diff(l['points'], axis=0), axis=1).sum() for l in data['lines'] if l['kind'] == 'stall_line']
    pitch = np.median(sizes)*s.pitch_share if sizes else min(image.shape[:2])*s.pitch_fallback
    rows = defaultdict(list)
    for l in labelled['lines']:
        if l.get('row') and l['kind'] in ('stall_line', 'divider') and not l.get('zone'):
            rows[l['row']].append(l)
    ledger = {}
    for rid, members in rows.items():
        stalls = [l for l in members if l['kind'] == 'stall_line']
        if not stalls:
            continue
        sampled = {l['id']: samples(lab, l['points'], np.zeros(2), pitch)[2] for l in stalls}
        # Visibility: supported samples times the median lightness contrast of the stroke.
        vis = {i: len(d)*max(0., float(np.median(d[:, 0]))) if len(d) else 0. for i, d in sampled.items()}
        top = max(vis.values())
        best = [i for i, v in vis.items() if top > 0 and v >= s.colour_best_share*top and len(sampled[i]) >= s.colour_min_samples]
        d = np.concatenate([sampled[i] for i in best]) if best else np.empty((0, 3))
        colour = 'unclear'
        if len(d) >= s.colour_min_samples:
            b = d[:, 2]-origin[1]
            votes = {'yellow': b > noise, 'blue': b < -noise, 'white': (abs(b) <= noise) & (d[:, 0] > s.white_min_delta_l)}
            name = max(votes, key=lambda n: votes[n].mean())
            if votes[name].mean() >= s.colour_majority and (name == 'white' or name in clusters):
                colour = name
        before = Counter(l.get('color') for l in members)
        if colour == 'unclear':
            colour, why = before.most_common(1)[0][0], 'best-visible paint unclear; kept the row majority'
        else:
            why = 'measured on the best-visible stall lines'
        measured = colour
        colour = snap(colour, None if not len(d) else float(np.median(d[:, 2])), clusters, origin, palette, neutral_as)
        if colour != measured:
            why += f'; measured {measured}, outside the site palette, mapped to the nearest allowed colour'
        for l in members:
            l['color'] = colour
        ledger[rid] = dict(colour=colour, measured=measured, why=why, best_visible=best, before=dict(before),
                           votes=None if not len(d) else {k: round(float(v.mean()), 3) for k, v in
                                                         {'yellow': d[:, 2]-origin[1] > noise, 'blue': d[:, 2]-origin[1] < -noise,
                                                          'white': abs(d[:, 2]-origin[1]) <= noise}.items()},
                           samples=int(len(d)), median_delta_lab=None if not len(d) else np.median(d, axis=0).round(3).tolist())
    others = {}
    if palette:
        in_rows = {l['id'] for m in rows.values() for l in m}
        zone_colour = {}
        # Zones first: an outline or stripe that reads neutral takes its own zone's colour (a blue handicap area stays
        # blue all round); anything else goes to the nearest allowed colour.
        for key in ('zones', 'lines', 'grids'):
            for rec in labelled[key]:
                owner = rec.get('zone') if key == 'lines' else (rec.get('zones') or [None])[0] if key == 'grids' else None
                if rec['id'] in in_rows or rec.get('color') in palette:
                    if key == 'zones':
                        zone_colour[rec['id']] = rec.get('color')
                    continue
                m = meas[key][rec['id']]
                db = m['delta_lab'][2] if m.get('delta_lab') else None
                if rec.get('color') == 'white' and zone_colour.get(owner) in palette:
                    new, why = zone_colour[owner], f'neutral reading; takes its zone {owner}'
                else:
                    new, why = snap(rec.get('color'), db, clusters, origin, palette, neutral_as), 'nearest allowed colour'
                others[rec['id']] = dict(kind=key, before=rec.get('color'), after=new, delta_b=db, why=why)
                rec['color'] = new
                if key == 'zones':
                    zone_colour[rec['id']] = new
    return labelled, dict(rows=ledger, palette=list(palette or []), neutral_as=neutral_as, outside_rows=others, line_labeller=meas)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='stage', required=True)
    r = sub.add_parser('retrace')
    for n in ('source', 'base', 'work', 'out'):
        r.add_argument(n, type=Path)
    r.add_argument('--model', required=True)
    r.add_argument('--area', type=Path, help='GeoJSON-like polygon of the area of interest in source pixels')
    v = sub.add_parser('review')
    for n in ('source', 'candidate', 'work', 'out'):
        v.add_argument(n, type=Path)
    v.add_argument('--model', required=True)
    v.add_argument('--pixel-ft', type=float, required=True)
    v.add_argument('--focus', type=Path)
    a = sub.add_parser('rules')
    for n in ('source', 'trace', 'out', 'ledger'):
        a.add_argument(n, type=Path)
    a.add_argument('--pixel-ft', type=float, required=True)
    c = sub.add_parser('colour')
    for n in ('source', 'trace', 'out', 'ledger'):
        c.add_argument(n, type=Path)
    c.add_argument('--palette', nargs='*', help="the site's paint colours, e.g. yellow blue (optional)")
    c.add_argument('--neutral-as', help='palette colour that faded paint read as white belongs to (site input)')
    x = p.parse_args()
    t = time.time()
    if x.stage == 'retrace':
        area = as_shape(load(x.area)) if x.area else None
        print(json.dumps(run_retrace(x.source, x.base, x.work, x.out, x.model, area=area)))
    elif x.stage == 'review':
        print(json.dumps(run_review(x.source, x.candidate, x.work, x.out, x.model, x.pixel_ft, focus=x.focus)))
    elif x.stage == 'rules':
        out, ledger = enforce_rule_a(x.source, load(x.trace), x.pixel_ft)
        dump(x.out, out); dump(x.ledger, ledger)
        print(json.dumps(Counter(r['status'] for r in ledger)))
    else:
        out, ledger = row_colours(cv.imread(str(x.source)), load(x.trace), palette=tuple(x.palette) if x.palette else None,
                                  neutral_as=x.neutral_as)
        dump(x.out, out); dump(x.ledger, ledger)
        print(json.dumps({k: v['colour'] for k, v in ledger['rows'].items()}))
    print(f'{x.stage} {time.time()-t:.1f}s', flush=True)


if __name__ == '__main__':
    main()
