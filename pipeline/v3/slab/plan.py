"""Photo-bound scene authorization and sequential whole-object repairs for the slab."""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import cv2 as cv
import numpy as np

from .. import scene
from ..cleanslate import concrete
from . import clear, common as c, spotfix


def read(path, original, daylight, shape):
    ledger = c.load(path)
    h, w = shape
    if (ledger.get('pass'), ledger.get('source_sha256'), ledger.get('target_sha256'), ledger.get('size')) != (
            'B', c.sha(original), c.sha(daylight), [w, h]):
        raise ValueError('expected a Pass B plan bound to these exact original and daylight files')
    prior = {p for row in ledger['findings'] for p in row['previous_ids']}
    rows = scene.validate(ledger['findings'], (w, h), 'B', prior, standalone_b=bool(ledger.get('standalone_b')))
    rows = scene.removal_routes(rows)
    return dict(ledger, findings=rows)


def bind_run(a):
    root = Path(__file__).resolve().parents[3]
    if a.out.is_relative_to(root):
        raise ValueError('plan run output must be outside the source repository')
    path = a.out / 'plan_inputs.json'
    if a.stage and path.exists():
        return  # Top-level invocation checks the content hashes before running any child.
    args = ('original', 'daylight', 'lot', 'plan', 'road_donor', 'vehicle_weights')
    spec = {k: c.sha(getattr(a, k)) if getattr(a, k) else None for k in args}
    spec.update(scale=a.scale, tile_scale=a.tile_scale, max_tiles=a.max_tiles)
    if path.exists() and c.load(path) != spec:
        raise ValueError('slab plan inputs or geometry changed: use a fresh output folder')
    if not path.exists():
        c.dump(path, spec)


def removals(ledger):
    return [r for r in ledger['findings'] if r['outcome'] == 'remove']


def boxes(shape, rows):
    result = np.zeros(shape, bool)
    for row in rows:
        result[c.sl(row['box'])] = True
    return result


def affinity(a, b):
    x, y, r, t = a
    l, u, s, v = b
    overlap = max(0, min(r, s) - max(x, l)) * max(0, min(t, v) - max(y, u))
    return overlap / ((r-x)*(t-y) + (s-l)*(v-u) - overlap)


def is_frontage(row):
    return row['where'] in ('building', 'sidewalk') or bool(re.search(
        r'\b(shutter|glass|door|brick|wall|storefront|shop|walkway|curb)\w*\b', row.get('behind', '').lower()))


def ordered_groups(items, owners, units):
    """Greedily pair touching masks, never taking a rear object over a nearer neighbour."""
    pending = sorted(items, key=lambda i: (-i['box'][3], i['box'][0], i['id']))
    groups = []
    while pending:
        first = pending.pop(0)
        group = [first]
        if first['shape'] in ('vehicle', 'person') and pending:
            second = pending[0]
            x, y, r, b = first['box']
            q = units.pm(9)
            area = (max(0, x-q), max(0, y-q), r+q, b+q)
            view = owners[c.sl(area)]
            if (second['shape'] in ('vehicle', 'person') and not first.get('blocked') and not second.get('blocked')
                    and first['where'] == second['where'] and first['frontage'] == second['frontage']
                    and (c.dilate(view == first['owner'], q) & (view == second['owner'])).any()):
                group.append(pending.pop(0))
        groups.append(group)
    return groups


def lane_dashes(src):
    """Replay the source-visible bright lane dash; never draw a new one."""
    gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY).astype(np.float32)
    bright = (gray - cv.GaussianBlur(gray, (0, 0), 2) > 9) & (gray > 155) & (np.ptp(src, axis=2) < 32)
    return c.dilate(sum_components(bright, lambda w, h, n: w > 14 and n >= 18), 1)


def sum_components(mask, select):
    n, cc, stats, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return np.isin(cc, [j for j in range(1, n) if select(*stats[j, 2:])])


def fixture_evidence(base, ledger, masks, labels, paint, occupied):
    shape = labels.shape
    exact = np.zeros(shape, bool)
    evidence = (masks['pole'] | masks['light_pole'] | masks['wire'] | masks['edge'] |
                masks['loose_fixture'] | masks['strong'])
    for row in ledger['findings']:
        if row['outcome'] != 'leave' or row['level'] != 'item' or row['shape'] in ('vehicle', 'person'):
            continue
        noun = row['kind'].lower()
        if not re.search(r'\b(pole|light|lamp|sign|wheel stop|bumper|corral|manhole|cover|drain|grate|pad|curb|hydrant|bollard|cabinet|box|island|post|utility)\w*', noun):
            continue
        view = c.sl(row['box'])
        rgb = base[view]
        seen = evidence[view] & ~paint[view] & ~occupied[view]
        if re.search(r'(?:manhole|drain|grate|cover|pad|wheel stop|hydrant|bollard|^curb$)', noun) and seen.size < shape[0]*shape[1]*.004:
            # Tight ground boxes can enclose a flat top with little internal texture.
            # Keep its interior (including a visible rim) without replaying stripes/vehicles.
            seen |= ~paint[view] & ~occupied[view]
        else:
            gray = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY)
            edges = cv.Canny(gray, 32, 90) > 0
            upright = cv.morphologyEx(c.dilate(edges, 1).astype(np.uint8), cv.MORPH_OPEN,
                                      np.ones((max(3, rgb.shape[0] // 18), 1), np.uint8)) > 0
            seen |= upright & ~occupied[view] & ~paint[view]
        exact[view] |= seen
    return exact


def prepare(a, daylight, lot, units, labels, detections, masks, cm):
    from ..front.masks import foot_shadow, object_outline

    ledger = read(a.plan, a.original, a.daylight, lot.shape)
    rows = removals(ledger)
    root = a.out / 'work/plan'
    root.mkdir(parents=True, exist_ok=True)
    approved = boxes(lot.shape, rows)
    c.write_mask(root / 'approved.png', approved)
    c.dump(a.out / 'later_plan.json', {k: ledger[k] for k in ('source_sha256', 'target_sha256', 'size')} |
           {'findings': [r for r in ledger['findings'] if r['outcome'] in ('improve', 'our mistake')]})
    locks = [r for r in ledger['findings'] if r['outcome'] in ('leave', 'flag') and r['shape'] in ('vehicle', 'person')]
    standing = [r for r in rows + locks if r['shape'] in ('vehicle', 'person')]
    choices = [(affinity(r['box'], d['box']), r['id'], d['id']) for r in standing for d in detections
               if (d['cls'] == 'person') == (r['shape'] == 'person')]
    matches, used = {}, set()
    for score, k, n in sorted(choices, reverse=True):
        if score >= .18 and k not in matches and n not in used:
            matches[k] = n
            used.add(n)
    protected = np.zeros(lot.shape, bool)
    for row in locks:
        n = matches.get(row['id'])
        if n is None:
            protected[c.sl(row['box'])] = True
        else:
            protected |= c.dilate(labels == n, units.pm(1.3))
    for d in detections:
        if not d['accepted'] or d['id'] in used:
            continue
        view = c.sl(d['box'])
        hit = labels[view] == d['id']
        if not hit.any() or (hit & c.dilate(lot[view], units.pm(1))).sum() < .55*hit.sum():
            if (hit & lot[view]).any():
                protected[view] |= c.dilate(hit, units.pm(1.3))
            continue
        k = f'D{d["id"]:03}'
        rows.append(dict(id=k, box=d['box'], where='lot', shape='person' if d['cls'] == 'person' else 'vehicle',
                         kind=d['cls'], what=f'Unlisted on-lot {d["cls"]} (detector)', behind='', priority='medium'))
        matches[k] = d['id']
    paint = cm == c.CODE['paint']
    exact = fixture_evidence(daylight, ledger, masks, labels, paint, c.dilate(labels > 0, 1))
    owners = np.zeros_like(labels)
    body = np.zeros_like(labels)
    items = []
    for r in sorted(rows, key=lambda q: (-q['box'][3], q['box'][0], q['id'])):
        n = matches.get(r['id'])
        src = c.sl(r['box'])
        if n is not None:
            m = labels == n
            m = c.dilate(m, units.pm(.65)) & ((labels == 0) | (labels == n))
        elif r['shape'] in ('object', 'person', 'vehicle'):
            m = object_outline(daylight, r['box'], np.zeros_like(lot))
            m &= labels == 0
        else:
            m = np.zeros_like(lot)
            m[src] = True
        if r['shape'] == 'surface':
            exact[src] |= lane_dashes(daylight[src]) & ~lot[src]
        m &= ~(protected | exact | (body > 0))
        raw_count = int(m.sum())
        outside = m & ~lot & ~approved
        # A loose non-detector outline can extend into unrelated landscaping;
        # its native approval box, not the outline, is authoritative off-lot.
        blocked = None
        if n is not None and outside.sum() > max(units.area(8), .025*raw_count):
            blocked = 'object crosses the authorized region'
        uncut = m.copy()
        m &= lot | approved
        if not m.any():
            blocked = blocked or 'no usable unprotected silhouette'
        if r['shape'] == 'object' and not blocked and m[src].sum() < .22*m[src].size:
            blocked = 'occluded by another instance or a kept fixture'
        idx = len(items) + 1
        body[uncut if blocked else m] = idx
        core = uncut.copy() if blocked else m.copy()
        if core.any() and not blocked and r['shape'] in ('vehicle', 'person', 'object'):
            reach = units.pm(9 if r['shape'] != 'person' else 14)
            view = c.sl(c.bbox(core, pad=reach*2))
            ground = (lot | approved)[view] & (labels[view] == 0) & ~(protected | exact)[view]
            dark = foot_shadow(daylight[view], m[view], ground, lot[view], reach, bridge=paint[view] & ground,
                               streak=max(5, reach//3) if r['shape'] == 'person' else 0)
            core[view] |= dark | (masks['shadow'][view] & c.dilate(m[view], reach) & ground)
        owners[core & (owners == 0)] = idx
        items.append(dict(r, owner=idx, mask_box=list(c.bbox(core) or r['box']), frontage=is_frontage(r), blocked=blocked))
    owners[body > 0] = body[body > 0]
    # Hold actual visible edge detail around frontage occlusions, not the entire
    # surrounding box (which can also contain the lot's old parking paint).
    for item in items:
        if not item['frontage']:
            continue
        view = c.sl(c.bbox((owners == item['owner']), pad=units.pm(7)) or item['box'])
        core = owners[view] == item['owner']
        canny = cv.Canny(cv.cvtColor(daylight[view], cv.COLOR_BGR2GRAY), 45, 105) > 0
        boundary = c.dilate(~lot[view] | masks['edge'][view], units.pm(4))
        exact[view] |= c.dilate(canny, 1) & c.dilate(core, units.pm(6)) & boundary & (owners[view] == 0) & ~paint[view]
    groups = ordered_groups(items, owners, units)
    reserved = c.dilate(owners > 0, 1) | protected | exact
    c.write(root / 'owners.png', owners)
    c.write(root / 'bodies.png', body)
    for k, m in [('reserved', reserved), ('protected', protected), ('fixtures', exact)]:
        c.write_mask(root / f'{k}.png', m)
    c.dump(root / 'groups.json', groups)


def generation_count(out):
    root = out / 'work/plan'
    return sum(len(list(root.glob(p))) for p in ('jobs/*/spot*/attempt*/request.json', 'pass-c/*/attempt*/request.json'))


def anchors(ref, aligned, core, sides):
    """Hold out visible edge evidence on either side, before exact source paste-back."""
    edge = lambda im: cv.Canny(cv.cvtColor(im, cv.COLOR_BGR2GRAY), 35, 85) > 0
    fresh = c.dilate(edge(aligned), 2)
    fixed = edge(ref) & c.dilate(core, 13) & ~c.dilate(core, 2)
    return [dict(pixels=int((s & fixed).sum()), same=round(float((s & fixed & fresh).sum() / max(1, (s & fixed).sum())), 3)) for s in sides]


def repair(a, daylight, current, plate, covered, lot, units, progress, *, followup=None, extra=0):
    root = a.out / 'work/plan'
    groups = c.load(root / 'groups.json') if followup is None else followup
    owners = c.read(root / 'owners.png', cv.IMREAD_UNCHANGED)
    bodies = c.read(root / 'bodies.png', cv.IMREAD_UNCHANGED)
    exact, protected, approved = [c.read_mask(root / f'{k}.png', lot.shape) for k in ('fixtures', 'protected', 'approved')]
    donor = c.read(a.road_donor) if a.road_donor else None
    if donor is not None and donor.shape != daylight.shape:
        raise ValueError('road donor is not in the registered daylight frame')
    edit = np.zeros(lot.shape, bool)
    held = protected.copy()
    allowed = lot | approved
    paint = c.read_class_map(a.out / 'work/map/class_stage1.png') == c.CODE['paint']
    reviews = []
    limit = min(a.max_generations - clear.count_generations(a.out / 'work/tiles'),
                a.spot_generations if a.spot_generations is not None else a.max_generations)
    spent = generation_count(a.out)
    if followup is not None:
        limit = min(a.max_generations - clear.count_generations(a.out / 'work/tiles'), spent + extra)
    current = current.copy()
    for group in groups:
        key = '_'.join(r['id'] for r in group)
        xy = [r['mask_box'] for r in group]
        x, y = [max(0, min(b[i] for b in xy) - 3) for i in range(2)]
        r, b = [min(n, max(b[i] for b in xy) + 3) for i, n in ((2, lot.shape[1]), (3, lot.shape[0]))]
        box = (x, y, r, b)
        view = c.sl(box)
        ids = [j['owner'] for j in group]
        core = np.isin(owners[view], ids) & ~exact[view] & ~protected[view]
        body = np.isin(bodies[view], ids) & core
        if len(group) == 1 and group[0]['shape'] == 'surface':
            # The finding box locates the road trace; the dark trace itself,
            # not every pixel of the roadway in that box, is the removal target.
            src_gray = cv.cvtColor(daylight[view], cv.COLOR_BGR2GRAY).astype(np.float32)
            if donor is not None:
                don_gray = cv.cvtColor(donor[view], cv.COLOR_BGR2GRAY).astype(np.float32)
                trace = (don_gray - src_gray > 5) & core
            else:
                close = cv.morphologyEx(src_gray, cv.MORPH_CLOSE, c.ellipse(units.pm(4)))
                trace = (close - src_gray > 9) & core
            trace = c.dilate(c.remove_small(trace, units.area(2)), units.pm(.7)) & core
            core = body = trace
        hold = (c.dilate(core, 1) & (owners[view] == 0)) | core
        rejected = [j['blocked'] for j in group if j.get('blocked')]
        off_lot = bool((core & ~lot[view]).any())
        frontage = any(j['frontage'] for j in group)
        road = all(j['where'] == 'public road' for j in group)
        report = dict(id=key, box=list(box), items=group, frontage=frontage, off_lot=off_lot, attempts={}, selected=None)
        src, old = daylight[view], current[view]
        clash = ((owners[view] > 0) & ~core) | exact[view] | protected[view]
        # Retain visible frontage exactly outside the opaque object/shadow mask.
        # Do not feather back a rim of body, or old lot paint alongside it.
        ring = c.dilate(core, 2) & ~clash & allowed[view] & ~paint[view] if not frontage else core
        alpha = np.where(core, 255, np.where(ring, 85, 0)).astype(np.uint8)

        def evaluate(tile, valid, aligned=None):
            if not core.any() or not valid[core].all():
                return None, dict(accepted=False, rejected=['incomplete whole-object coverage'])
            candidate = c.blend(old, tile, np.where(valid, alpha, 0).astype(np.uint8))
            parts = [(j['id'], bodies[view] == j['owner']) for j in group]
            if not body.any():
                return None, dict(accepted=False, rejected=['empty body evidence'])
            verdict = spotfix.check(src, candidate, body, core, clash, parts)
            for j in group:
                tests = bodies[view] == j['owner']
                tests &= body
                dist = np.max(np.abs(src.astype(np.int16) - candidate), axis=2)
                # A whole retained fragment can be small relative to the body. Reject
                # connected source-textured fragments larger than a small fraction of it.
                texture = cv.Canny(cv.cvtColor(src, cv.COLOR_BGR2GRAY), 25, 65) > 0
                same = tests & (dist < 10) & c.dilate(texture, 1)
                residual = sum_components(same, lambda w, h, n: n >= max(12, .16*tests.sum()))
                if residual.any():
                    verdict['rejected'].append(f'{j["id"]}: connected source-like fragment')
            if frontage and aligned is not None:
                yy, xx = np.indices(core.shape)
                centre = float(np.median(xx[core]))
                verdict['frontage_anchors'] = anchors(src, aligned, core, [xx < centre, xx >= centre])
                if any(side['pixels'] >= 8 and side['same'] < .60 for side in verdict['frontage_anchors']):
                    verdict['rejected'].append('frontage edge did not align on both visible sides')
            verdict['accepted'] = not verdict['rejected']
            return candidate, verdict

        def accept(name, tile, valid, aligned=None):
            candidate, verdict = evaluate(tile, valid, aligned)
            report['attempts'][name] = verdict
            if not verdict['accepted']:
                return False
            pixels = (alpha > 0) & valid
            current[view][pixels] = candidate[pixels]
            edit[view] |= pixels
            report['selected'] = name
            return True

        if rejected or not core.any():
            report['reason'] = '; '.join(rejected) or 'empty whole-object mask'
        else:
            completed = False
            if road and donor is not None:
                # Source-visible joints/dashes survive the replay even when the donor redrew them.
                completed = accept('registered-road-donor', donor[view], np.ones(core.shape, bool))
            distant = r - x < units.pm(36) and b - y < units.pm(24)
            if not completed and not off_lot and (not frontage or distant):
                completed = accept('aligned-slab-donor', plate[view], covered[view], plate[view] if frontage else None)
            if not completed and len(group) == 1 and group[0]['shape'] == 'object' and core.sum() <= max(24, units.area(320)):
                local = cv.inpaint(old, core.astype(np.uint8), 3, cv.INPAINT_TELEA)
                completed = accept('small-clutter-fill', local, np.ones(core.shape, bool), local)
            if not completed:
                pad = max(38, round(.40 * max(r-x, b-y)))
                frame = clear.frame_43((x-pad, y-pad, r+pad, b+pad))
                context = clear.crop(current, frame, clear.GRAY)
                offset = (x-frame[0], y-frame[1], r-frame[0], b-frame[1])
                inner = c.sl(offset)
                fixed = clear.crop(np.ones(lot.shape, bool), frame)
                fixed[inner] &= ~c.dilate(core, 3)
                # Reference and holdouts are keyed by the actual preceding accepted image.
                digest = hashlib.sha256(context.tobytes() + core.tobytes()).hexdigest()[:16]
                job = root / 'jobs' / f'{key}-{digest}' / 'spot00'
                for number in (1, 2):
                    name = f'attempt{number}'
                    dest = job / name
                    # A rerun can evaluate a cached attempt, never buy a third attempt for this membership.
                    old_attempts = list((root / 'jobs').glob(f'{key}-*/spot*/attempt*/request.json'))
                    if not dest.is_dir() and (spent >= limit or len(old_attempts) >= 2):
                        report['reason'] = 'generation budget or two-attempt limit exhausted'
                        break
                    try:
                        if not dest.is_dir():
                            guide = context.copy()
                            if number == 2:
                                guide[inner][core] = clear.GRAY
                            c.write(job / 'input.png', guide)
                            text = spotfix.instruction({'items': [dict(j, kind=j['shape']) for j in group]}, frame, number == 2)
                            text += ('\nRemove existing paint only on the parking lot, never reproduce parking stalls or accessible paint. '
                                     'Do not remove or invent public lane dashes, real joints, or curb edges.')
                            progress.note('plate' if followup is None else 'sweep', f'{key} {name}: generating ({spent+1}/{limit} spots)')
                            spent += 1
                            clear.generate(job, name, text)
                        receipt = c.load(dest / 'receipt.json')
                        if not receipt['accepted'] or receipt['output_sha256'] != c.sha(dest / 'raw.png'):
                            raise ValueError(f'no audited generation (Codex exit {receipt.get("exit")})')
                        pixels, valid, fit = concrete.align(context, fixed, c.read(dest / 'raw.png'))
                        if not math.isfinite(fit['p90']) or fit['p90'] > 4:
                            raise ValueError(f'landmark p90 {fit["p90"]:.2f} px over 4 px')
                        completed = accept(name, pixels[inner], valid[inner], pixels[inner])
                        report['attempts'][name]['p90'] = fit['p90']
                        if completed:
                            break
                    except (OSError, ValueError, KeyError, cv.error) as exc:
                        report['attempts'][name] = dict(accepted=False, rejected=[f'{type(exc).__name__}: {exc}'])
                if not completed:
                    report.setdefault('reason', 'no attempt passed whole-object removal and alignment checks')
        if not report['selected']:
            held[view] |= hold
        progress.note('plate' if followup is None else 'sweep', f'{key}: {report["selected"] or report.get("reason")}')
        reviews.append(report)
        c.dump(root / ('progress.json' if followup is None else 'followup_progress.json'), reviews)
    # A failed object (or an unauthorized boundary vehicle) stays exactly as photographed.
    current[held | exact] = daylight[held | exact]
    edit &= ~(held | exact)
    if followup is None:
        c.write_mask(root / 'held_initial.png', held)
        c.write_mask(root / 'held.png', held)
        c.write_mask(root / 'exact.png', exact)
        c.dump(a.out / 'scene_spots.json', dict(generations=spent, groups=reviews))
    else:
        c.dump(a.out / 'pass_c_spots.json', dict(generations=spent, groups=reviews))
    return current, edit, held, exact


def pass_c_fixes(a, fixed, daylight, lot, cm, units, progress):
    """Offer scoped follow-up donors from the same slab stage and total cap."""
    root = a.out / 'work/plan'
    ledger = c.load(a.pass_c)
    h, w = lot.shape
    if (ledger.get('pass'), ledger.get('source_sha256'), ledger.get('target_sha256'), ledger.get('size')) != (
            'C', c.sha(a.original), c.sha(a.reviewed_slab), [w, h]):
        raise ValueError('Pass C ledger does not match the reviewed slab and original')
    prior = read(a.plan, a.original, a.daylight, lot.shape)
    rows = scene.validate(ledger['findings'], (w, h), 'C', {r['id'] for r in prior['findings']})
    pre = c.read(a.reviewed_slab)
    if not np.array_equal(pre, fixed):
        raise ValueError('Pass C fixes require the same pre-review sweep result the judge saw')
    edit = np.any(pre != daylight, axis=2)
    held_file = root / 'held_initial.png'
    if not held_file.exists():  # A run predating the separate follow-up ledger.
        c.write_mask(held_file, c.read_mask(root / 'held.png', lot.shape))
    object_holds = c.read_mask(held_file, lot.shape)
    held = object_holds | c.read_mask(root / 'exact.png', lot.shape)
    kept = np.isin(cm, (*c.KEPT, *c.CONDITION, c.CODE['ground_fixture']))
    approved = lot | c.read_mask(root / 'approved.png', lot.shape)
    no_touch = held | kept | ~approved
    left = a.max_generations - clear.count_generations(a.out / 'work/tiles') - generation_count(a.out)
    current = fixed.copy()
    changed = np.zeros(lot.shape, bool)
    log = []
    if a.pass_c_spot_generations > 0:
        findings = [r for r in rows if r['outcome'] == 'remove']
        first = c.load(a.out / 'scene_spots.json')['groups']
        named = {i for r in findings for i in r['previous_ids']}
        groups = [g['items'] for g in first if not g['selected'] and g.get('reason', '').startswith('generation budget') and
                  any(j['id'] in named or any(affinity(j['box'], r['box']) >= .18 for r in findings) for j in g['items'])]
        if groups:
            plate = c.read(a.out / 'work/plate.png')
            covered = c.read_mask(a.out / 'work/plate_covered.png', lot.shape)
            spots, spot_edit, _, _ = repair(a, daylight, current, plate, covered, lot, units, progress,
                                               followup=groups, extra=a.pass_c_spot_generations)
            current[spot_edit] = spots[spot_edit]
            changed |= spot_edit
            held &= ~spot_edit
            object_holds &= ~spot_edit
            c.write_mask(root / 'held.png', object_holds)
            overhang = c.read_mask(a.out / 'work/overhang_region.png', lot.shape)
            c.write_mask(a.out / 'work/overhang_region.png', overhang | (spot_edit & ~lot))
            no_touch = held | kept | ~approved
            left = a.max_generations - clear.count_generations(a.out / 'work/tiles') - generation_count(a.out)
    for row in sorted(rows, key=lambda r: (('high','medium','low').index(r['priority']), r['id'])):
        if row['outcome'] not in ('remove', 'our mistake'):
            continue
        box = row['box']
        view = c.sl(box)
        target = edit[view] & ~no_touch[view] & ~changed[view]
        entry = dict(id=row['id'], box=box, status='recorded', what=row['what'])
        log.append(entry)
        description = f'{row["kind"]} {row["what"]}'.lower()
        if (row['outcome'] == 'our mistake' and row['where'] == 'lot' and
                re.search(r'\b(markings?|stripes?|stall lines?|hatch(?:ing)?|parking paint)\b', description) and
                re.search(r'\b(missing|erased|gone|removed|disappeared|no longer)\b', description)):
            entry['reason'] = 'intentional old lot paint removal; do not redraw'
            continue
        if (row['level'] == 'whole photo' or min(target.shape) < 4 or max(target.shape) > units.pm(140)
                or target.sum() < 10 or target.mean() < .28 or (held[view].mean() > .08)):
            entry['reason'] = 'broad, unedited, protected or held whole'
            continue
        if row['outcome'] == 'remove' and row['shape'] in ('vehicle', 'person'):
            entry['reason'] = 'whole instances are handled only by their original spot'
            continue
        if not lot[view].any() and row['outcome'] == 'remove' and not (target | no_touch[view]).all():
            entry['reason'] = 'off-lot fix does not cover the complete finding'
            continue
        x, y, r, b = box
        p = max(40, units.pm(22))
        frame = clear.frame_43((x-p, y-p, r+p, b+p))
        guide = clear.crop(current, frame, clear.GRAY)
        digest = hashlib.sha256(guide.tobytes() + target.tobytes()).hexdigest()[:16]
        job = root / 'pass-c' / f'{row["id"]}-{digest}'
        attempt = job / 'attempt1'
        local = c.sl((x-frame[0], y-frame[1], r-frame[0], b-frame[1]))
        if not attempt.exists() and left <= 0:
            entry['reason'] = 'generation budget exhausted'
            continue
        action = ('remove the single transient remnant' if row['outcome'] == 'remove' else
                  'repair the indicated retouch artifact while keeping real structures and photographed condition')
        prompt = (f'Edit only [{x-frame[0]},{y-frame[1]},{r-frame[0]},{b-frame[1]}] in this fixed 4:3 image: {action}. '
                  f'The visual defect is described as: {row["what"][:320]}. Correct this one isolated defect only. '
                  'Continue observed surfaces and edges, with no added lines, features, letters, blur or color shift.')
        try:
            if not attempt.exists():
                c.write(job / 'input.png', guide)
                progress.note('sweep', f'{row["id"]}: generating scoped Pass C donor')
                left -= 1
                clear.generate(job, 'attempt1', prompt)
            receipt = c.load(attempt / 'receipt.json')
            if not receipt['accepted'] or receipt['output_sha256'] != c.sha(attempt / 'raw.png'):
                raise ValueError(f'no audited generation (Codex exit {receipt.get("exit")})')
            fixed_landmarks = clear.crop(np.ones(lot.shape, bool), frame)
            fixed_landmarks[local] &= ~target
            candidate, valid, fit = concrete.align(guide, fixed_landmarks, c.read(attempt / 'raw.png'))
            if fit['p90'] > 4 or not valid[local][target].all():
                raise ValueError('Pass C donor failed landmark alignment or coverage')
            # Never reintroduce old paint or former occluders when repairing the slab.
            unstable = np.isin(cm[view], (c.CODE['paint'], *c.TEMPORARY))
            difference = lambda u,v: np.max(np.abs(u.astype(np.int16) - v), axis=2)
            old = current[view]
            src = daylight[view]
            tile = candidate[local]
            replay = target & unstable & (difference(old, src) > 18) & (difference(tile, src) < 12)
            if replay.sum() > max(6, .025*(target & unstable).sum()):
                raise ValueError('Pass C donor brings back old paint or an occluder')
            if row['outcome'] == 'remove':
                verdict = spotfix.check(old, tile, target, target, ~target, [(row['id'], target.copy())])
                if not verdict['accepted']:
                    raise ValueError('; '.join(verdict['rejected']))
            else:
                # An artifact repair needs source or boundary evidence. For a visible
                # real edge, reject candidates that do not move closer to that detail.
                witness = target & ~unstable & (difference(old, src) >= 12)
                if witness.sum() < 8 or np.mean(difference(tile, src)[witness]) >= np.mean(difference(old, src)[witness]):
                    raise ValueError('Pass C donor did not recover source-supported detail')
            alpha = c.inward(target, units.pm(1.3))
            current[view] = c.blend(old, tile, alpha)
            changed[view] |= alpha > 0
            entry.update(status='accepted', changed=int((alpha > 0).sum()), p90=fit['p90'])
        except (OSError, ValueError, KeyError, cv.error) as exc:
            entry.update(status='rejected', reason=str(exc))
        c.dump(a.out / 'pass_c_fixes.json', log)
    c.dump(a.out / 'pass_c_fixes.json', log)
    return current, changed
