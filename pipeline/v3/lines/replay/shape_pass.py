"""One blind shape review and one narrowly gated fix pass."""
import argparse
from pathlib import Path
import shutil

import cv2 as cv
import numpy as np
from shapely.geometry import LineString, box
from shapely.ops import unary_union

from .evaluate import dump, load, score
from .focused import KEYS
from .render import clip, paint
from .review import REVIEW, review, validate
from .session import FIX, launch

RULES = '''
Wait for candidate.json to appear after your inventory is written. At reveal also
read audit-leads.json: judge each newly flagged line, reporting keep, unsure or
propose a specific correction. Prior unsure IDs must be retained. Review the zones
for these general rules: a wedge is one shape with one stripe family. Join split
clips only at their internal separator, preserving the outer outline and visible
divider. A physical family shares angle, pitch and phase. Keep accessible aisles
within their real boundaries and entrances clear; no stall line runs through
the hatched interior. Every stroke ends on visible paint, a row edge or a divider.
Preserve otherwise locked stall centerlines; propose only supported local endpoint
trims or removal of a clearly false intrusion. No global redraws; keep colour as
is. For any split repair include all linked zone, line and grid IDs in one correction,
and avoid overlapping IDs among corrections. Include audit_verdicts (array, each
with id, verdict, evidence) in review.json. Findings must cite a specific visible
feature or make the uncertainty explicit. Work only in this folder.
'''


def index(data):
    return {r['id']: (k, r) for k in KEYS for r in data[k]}


def apply(data, proposed, ids):
    old, new = index(data), index(proposed)
    return {**data, **{k: [new[r['id']][1] if r['id'] in ids else r for r in data[k]
                           if r['id'] not in ids or (r['id'] in new and new[r['id']][0] == k)] +
                       [r for r in proposed[k] if r['id'] in ids and (r['id'] not in old or old[r['id']][0] != k)]
                       for k in KEYS}}


def region(data, other, ids):
    items = []
    for g in (data, other):
        selected = [r for k in KEYS for r in g[k] if r['id'] in ids]
        linked = {z for r in selected for z in r.get('zones', [])}
        items.extend(clip(z) for z in g['zones'] if z['id'] in linked)
        items.extend(clip(r) if 'polygon' in r else LineString(r['points']) for r in selected if 'zones' not in r)
    return unary_union(items).buffer(6).envelope


def local_score(field, data, area):
    lines = []
    for _, _, points, _ in paint(data):
        inter = LineString(points).intersection(area)
        lines.extend(np.asarray(s.coords) for s in getattr(inter, 'geoms', (inter,))
                     if s.geom_type == 'LineString' and s.length)
    valid = np.zeros(field.shape, np.uint8)
    cv.fillPoly(valid, [np.rint(np.asarray(area.exterior.coords)).astype(np.int32)], 1)
    valid = valid.astype(bool) & ~field.masks['occluded']
    hit, n = field.on_counts(lines, 'any_faint', valid)
    return dict(on_paint=hit/n if n else 0., explained=score._explained(field, lines, valid & field.masks['any_faint']) or 0.)


def check_locks(before, after, locked, ids, unsure):
    bi, ai = index(before), index(after)
    if ids & unsure:
        raise ValueError('Prior unsure mark must be retained')
    for s in locked['lines']:
        i = s['id']
        if i not in ids or s['kind'] != 'stall_line' or i not in ai:
            continue
        now = ai[i][1]
        if {k:v for k,v in s.items() if k != 'points'} != {k:v for k,v in now.items() if k != 'points'}:
            raise ValueError('Locked stall attributes changed')
        track = LineString(s['points'])
        if not track.buffer(.3).covers(LineString(now['points'])):
            raise ValueError('Locked stall moved off its original centerline')
    w0 = [z for z in before['zones'] if z['kind'] == 'wedge' and z['id'] in ids]
    w1 = [z for z in after['zones'] if z['kind'] == 'wedge' and z['id'] in ids]
    if w0 or w1:
        if len(w0) < 2 or len(w1) != 1 or len({z.get('group') for z in w0}) != 1:
            raise ValueError('Locked wedge outlines may change only to join split parts of one group')
        old = unary_union([clip(z) for z in w0]); new = clip(w1[0]); outer = old.convex_hull
        if not new.buffer(.35).covers(old) or not outer.buffer(.35).covers(new):
            raise ValueError('Wedge join shifted the original outer envelope')
        v = w1[0]['id']
        families = [g for g in after['grids'] if v in g['zones']]
        if len(families) != 1 or any(s['kind'] == 'stripe' and s.get('zone') == v for s in after['lines']):
            raise ValueError('Wedge join must use one grid, with no second explicit stripe family')


def gate(source, before, proposed, corrections, locked, unsure, pixel_ft):
    h, w = source.shape[:2]
    field = score.PaintField(source, np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]), pixel_ft)
    changed = set(validate(before, proposed, corrections))
    seen, ledger, current = set(), [], before
    for correction in corrections:
        ids = set(correction.get('ids', [])) | set(correction.get('add_ids', []))
        have = ids & changed
        row = dict(correction=correction, changed=sorted(have))
        ledger.append(row)
        if not have:
            row.update(status='not-applied', reason='Fix proposed no change')
            continue
        try:
            if ids & seen:
                raise ValueError('Correction overlaps a previous correction')
            seen |= ids
            candidate = apply(current, proposed, have)
            check_locks(current, candidate, locked, have, unsure)
            zids = {z['id'] for z in candidate['zones']}
            if any(set(g['zones']) - zids for g in candidate['grids']) or any(
                s.get('zone') is not None and s['zone'] not in zids for s in candidate['lines']
            ):
                raise ValueError('Dangling zone references')
            roi = region(current, candidate, have)
            old, new = [local_score(field, g, roi) for g in (current, candidate)]
            row.update(roi=list(roi.bounds), before=old, after=new)
            if any(new[k] < old[k] for k in old):
                raise ValueError('Local source precision or explained paint decreased')
        except (ValueError, KeyError) as e:
            row.update(status='reverted', reason=str(e))
        else:
            current = candidate
            row['status'] = 'kept'
    return current, ledger


def run(source, candidate, work, locked, leads, out, model, timeout, pixel_ft):
    verdict = review(work, source, candidate, timeout, prompt=REVIEW+RULES,
                     extras={'audit-leads.json': leads}, model=model, effort='xhigh')
    fix = work.with_name(work.name+'-fix')
    fix.mkdir(mode=0o700)
    for name, path in [('source.png', source), ('candidate.json', candidate), ('review.json', work/'review.json'),
                       ('render.py', Path(__file__).with_name('render.py')), ('boosted.png', work/'boosted.png')]:
        shutil.copyfile(path, fix/name)
    receipt = launch(fix, FIX + '\nPreserve candidate metadata; preserve stall centerline on endpoint trims. '
                     'Merge split wedges only inside their original outer envelope, with one grid each. '
                     'Do not omit review.json corrections without reporting why. Output a full replay trace.',
                     timeout, model=model, effort='xhigh')
    if receipt['exit']:
        raise RuntimeError(receipt)
    result, ledger = gate(cv.imread(str(source)), load(candidate), load(fix/'result.json'),
                          verdict['corrections'], load(locked), set(load(leads)['prior_unsure']), pixel_ft)
    dump(out, result)
    dump(fix/'gate.json', ledger)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'candidate', 'work', 'locked', 'leads', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--model', required=True)
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--pixel-ft', type=float, required=True)
    run(**vars(p.parse_args()))
