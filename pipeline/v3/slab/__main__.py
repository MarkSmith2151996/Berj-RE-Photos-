"""Clean slab: one command from a dusk original, its daylight version and a lot outline to a cleared,
condition-restored pavement slab with every stage on its own layer.

    PYTHONPATH=. run-capped 6G .venv/bin/python -m pipeline.v3.slab \\
        --original original.jpg --daylight daylight.png --lot lot.png --out OUT

Stages, in order: map, clear, condition, sweep, check. Each stage runs in its
own subprocess, records itself in OUT/progress.json and is skipped on a rerun
once done (use --redo STAGE to force one). All outputs go under OUT.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from . import common as c
from .common import CODE

STAGES = ('detect', 'map', 'tiles', 'plate', 'condition', 'sweep', 'compose', 'check')


def frame(a):
    original, daylight, lot = c.read(a.original), c.read(a.daylight), c.read_mask(a.lot)
    if original.shape != daylight.shape or lot.shape != daylight.shape[:2]:
        raise SystemExit('original, daylight and lot must share one pixel frame')
    return original, daylight, lot, c.Units(lot.shape[1], a.scale)


def save_items(work: Path, name: str, items, shape) -> None:
    """Item masks as one 16-bit label image plus a JSON table."""
    labels = np.zeros(shape, np.uint16)
    table = []
    for i, row in enumerate(items, 1):
        x, y, r, b = row['box']
        labels[y:b, x:r][row['mask']] = i
        table.append({k: v for k, v in row.items() if k != 'mask'} | {'label': i})
    cv.imwrite(str(work / f'{name}.png'), labels)
    c.dump(work / f'{name}.json', table)


def load_items(work: Path, name: str):
    labels = cv.imread(str(work / f'{name}.png'), cv.IMREAD_UNCHANGED)
    rows = c.load(work / f'{name}.json')
    for row in rows:
        x, y, r, b = row['box']
        row['mask'] = labels[y:b, x:r] == row['label']
    return rows


def references(a, shape):
    refs = {}
    for key in ('objects', 'keep', 'paint'):
        path = getattr(a, f'ref_{key}' if key == 'paint' else key)
        refs[key] = c.read_mask(path, shape) if path else None
    refs['features'] = c.load(a.ref_features) if a.ref_features else None
    return refs


def stage_detect(a, progress):
    from . import detect
    out = a.out / 'work/detect'
    if a.vehicle_weights is None or not Path(a.vehicle_weights).exists():
        raise SystemExit('vehicle detector weights not found; pass --vehicle-weights')
    images = [('original', a.original), ('daylight', a.daylight)]
    lot = c.read_mask(a.lot)
    if a.plan:
        from . import plan
        scene_plan = plan.read(a.plan, a.original, a.daylight, lot.shape)
        lot |= plan.boxes(lot.shape, plan.removals(scene_plan))
    done = out / 'instances.json'
    if done.exists() and (out / 'instances.png').exists() and 'detect' not in a.redo:
        old = c.load(done)
        if old.get('weights_sha256') == c.sha(a.vehicle_weights) and old.get('images') == [n for n, _ in images]:
            return dict(instances=len(old['instances']), accepted=sum(t['accepted'] for t in old['instances']), reused=True)
    return detect.run(images, lot, a.vehicle_weights, out, threads=a.threads,
                      progress=lambda m: progress.note('detect', m))


def stage_map(a, progress):
    from . import detect, mapping
    original, daylight, lot, units = frame(a)
    labels, instances = detect.load_instances(a.out / 'work/detect')
    work = a.out / 'work/map'
    cm, masks, rows, ground, ledger = mapping.build(original, daylight, lot, labels, instances, units, work)
    if a.plan:
        from . import plan
        plan.prepare(a, daylight, lot, units, labels, instances, masks, cm)
    save_items(work, 'conditions', rows, lot.shape)
    save_items(work, 'ground', ground, lot.shape)
    c.write_class_map(work / 'class_stage1.png', cm)
    c.write_class_map(a.out / 'map_stage1.png', cm)
    c.write_class_map(a.out / 'map.png', cm)
    ledger['pixels'] = c.legend(a.out / 'map_legend.json', a.out / 'map_legend.png', cm)
    ledger['reference_agreement'] = mapping.score(cm, lot, references(a, lot.shape))
    c.dump(work / 'ledger_stage1.json', ledger)
    return dict(conditions=len(rows), ground_fixtures=len(ground))


def stage_tiles(a, progress):
    from . import clear
    _, daylight, lot, units = frame(a)
    dest = a.out / 'work/tiles'
    dest.mkdir(parents=True, exist_ok=True)
    overhang = c.read_mask(a.out / 'work/map/overhang.png')
    lay = clear.layout(lot, units, max_scale=a.tile_scale, max_tiles=a.max_tiles)
    c.dump(dest / 'layout.json', lay)
    context = clear.context_mask(lot, overhang, units)
    c.write_mask(dest / 'context.png', context)
    jobs = clear.prepare(daylight, context, lay['tiles'], dest)
    from . import review
    for i, spot in enumerate(review.load_adjustments(a.out)['spots']):       # places a review said the clear got wrong
        jobs.append(clear.spot_job(daylight, context, spot['box'], dest, i, units, spot.get('keep') or 'the fixtures the photo shows'))
    from . import plan
    results = clear.generate_all(jobs, max(0, a.max_generations - plan.generation_count(a.out)), dest, workers=a.workers,
                                 progress=lambda m: progress.note('tiles', m))
    missing = [j.name for j in jobs if clear.accepted_attempt(j) is None]
    return dict(tiles=len(jobs), generated_now=results, generations_used=clear.count_generations(dest),
                tiles_without_plate=missing)


def stage_plate(a, progress):
    from . import clear, compose, condition, mapping
    _, daylight, lot, units = frame(a)
    dest = a.out / 'work/tiles'
    cm1 = c.read_class_map(a.out / 'work/map/class_stage1.png')
    masks = {k: c.read_mask(a.out / f'work/map/{k}.png') for k in mapping.EVIDENCE}
    context = c.read_mask(dest / 'context.png')
    temp = np.isin(cm1, c.TEMPORARY)
    paint = cm1 == CODE['paint']
    unstable = c.dilate(temp | paint | masks['overhang'], units.pm(1.6))
    fixed_full = ((context & ~lot) | masks['pole']) & ~unstable
    stable_full = context & ~unstable
    open_full = (cm1 == CODE['pavement']) & ~c.dilate(temp | paint | np.isin(cm1, c.KEPT), units.pm(2.2))
    clean_zone = c.dilate(temp | paint, units.pm(1.0)) & lot
    tiles, stats = [], {}
    jobs = sorted(dest.glob('tile*')) + sorted(dest.glob('spot*'))
    for job in jobs:
        attempt = clear.accepted_attempt(job)
        if attempt is None:
            stats[job.name] = dict(blocked='no accepted generation')
            continue
        record = c.load(job / 'crop.json')
        box = tuple(record['xyxy'])
        reference = clear.crop(daylight, box, clear.GRAY)
        generated = c.read(attempt / 'raw.png')
        fixed, stable = clear.crop(fixed_full, box), clear.crop(stable_full, box)
        pixels, valid, st = clear.align(reference, generated, fixed, stable, units)
        pixels, st['refine'] = clear.refine(reference, pixels, stable & valid, units)
        pixels, st['tone'] = clear.tone_match(pixels, reference, clear.crop(open_full, box) & valid, units)
        P = c.Pavement(pixels, clear.crop(lot, box), units)
        dirty = (np.abs(P.z) > mapping.Z_DARK) | (P.chroma > mapping.CHROMA)
        st['attempt'] = attempt.name
        stats[job.name] = st
        spot = job.name.startswith('spot')        # a spot tile was asked to keep something: it never gives way
        if spot and record.get('request'):        # ...and it only speaks for the place it was asked about
            x0, y0, x1, y1 = record['request']['box']
            near = np.zeros(valid.shape, bool)
            g = units.pm(12)
            near[max(0, y0 - g - box[1]):max(0, y1 + g - box[1]), max(0, x0 - g - box[0]):max(0, x1 + g - box[0])] = True
            valid = valid & near
        tiles.append(dict(name=job.name, box=box, pixels=pixels, valid=valid, dirty=None if spot else dirty,
                          priority=24 if spot else 1))
        progress.note('plate', f'{job.name}: {st["basis"]}, p90 {st.get("p90")}')
    if not tiles:
        raise SystemExit('no cleared tile is available')
    # Base tiles first; a spot tile joins only if it does not bring back what the base plate removed.
    base = [t for t in tiles if t['priority'] == 1]
    spots = [t for t in tiles if t['priority'] != 1]
    plate, covered, tone = clear.merge(daylight.shape, base or tiles, lot, units, clean_zone=clean_zone)
    spot_state = {}
    if base and spots:
        fixtures = np.zeros(lot.shape, bool)
        for k in ('loose_fixture', 'colour_blob', 'pole', 'light_pole', 'wire', 'edge'):
            fixtures |= masks[k]
        zone = lot & covered & ~c.dilate(fixtures, units.pm(2)) & ~c.dilate(masks['vehicle'] | masks['shadow'], units.pm(1))
        for t in spots:
            spot_state[t['name']] = clear.spot_check(daylight, plate, t, zone, units)
            progress.note('plate', f'{t["name"]}: {"used" if spot_state[t["name"]]["accepted"] else "refused"}, shows again '
                                   f'{spot_state[t["name"]]["shown_again_pixels"]} px of what the base plate removed')
        used = [t for t in spots if spot_state[t['name']]['accepted']]
        if used:
            plate, covered, tone = clear.merge(daylight.shape, base + used, lot, units, clean_zone=clean_zone)
    gaps = lot & ~covered
    plate[~covered] = daylight[~covered]
    c.write(a.out / 'work/plate.png', plate)
    c.write_mask(a.out / 'work/plate_covered.png', covered)
    # Settle the provisional map against what the plate kept, then freeze the map.
    rows = load_items(a.out / 'work/map', 'conditions')
    ground = load_items(a.out / 'work/map', 'ground')
    from . import review
    adj = review.load_adjustments(a.out)
    cm, rows, ground, refine = mapping.refine_with_plate(lot, masks, rows, ground, daylight, plate, units,
                                                         drop=review.box_mask(lot.shape, adj['drop']),
                                                         keep=review.box_mask(lot.shape, adj['keep']),
                                                         drop_sure=review.box_mask(lot.shape, [r for r in adj['drop'] if r.get('source') == 'operator']),
                                                         keep_sure=review.box_mask(lot.shape, [r for r in adj['keep'] if r.get('source') == 'operator']),
                                                         fixture_sure=review.box_mask(lot.shape, review.fixtures_in_front(adj)))
    paint_beyond = refine.pop('_paint_beyond')
    save_items(a.out / 'work', 'conditions', rows, lot.shape)
    save_items(a.out / 'work', 'ground', ground, lot.shape)
    c.write_class_map(a.out / 'map.png', cm)
    ledger = c.load(a.out / 'work/map/ledger_stage1.json')
    ledger['plate_check'] = refine
    ledger['condition_final'] = {k: sum(1 for row in rows if row['type'] == k) for k in ('crack', 'joint', 'patch', 'stain')}
    ledger['ground_fixtures_final'] = [{k: v for k, v in g.items() if k != 'mask'} for g in ground]
    ledger['pixels'] = c.legend(a.out / 'map_legend.json', a.out / 'map_legend.png', cm)
    ledger['reference_agreement'] = mapping.score(cm, lot, references(a, lot.shape))
    c.dump(a.out / 'map_report.json', ledger)
    # Layer the plate on the daylight photo inside the outline, then kept fixtures on top.
    stack = compose.Stack(daylight, a.out, start=0, stage='clear')
    # The plate fades in from the outline, except where something was removed: there it is full strength
    # right up to (and, under an object that hangs over the outline, across) the outline.
    removed = np.isin(cm, (CODE['paint'], *c.TEMPORARY))
    over = (c.dilate(masks['overhang'], units.pm(4.5)) | c.dilate(paint_beyond, units.pm(.8))) & covered & ~lot
    if a.plan:
        over[:] = False  # The plan is the only authority to edit outside the lot.
    region = lot | over
    alpha = c.inward(region, units.pm(2.7)).astype(np.float32)
    force = cv.GaussianBlur((c.dilate(removed, units.pm(2)) & lot).astype(np.float32), (0, 0), max(1.0, units.pm(.6)))
    alpha = np.maximum(alpha, np.minimum(255, 510 * force))
    # Outside the outline the replaced places are often thin (a line, a mirror): full strength with a soft edge.
    soft = cv.GaussianBlur(c.dilate(over, units.pm(.8)).astype(np.float32), (0, 0), max(1.0, units.pm(.5)))
    alpha = np.where(lot, alpha, np.minimum(255, 510 * soft))
    alpha[~covered] = 0
    alpha = c.u8(alpha)
    if a.plan:
        reserved = c.read_mask(a.out / 'work/plan/reserved.png', lot.shape)
        alpha[reserved] = 0
    c.write_mask(a.out / 'work/overhang_region.png', (alpha > 0) & ~lot)
    stack.add('Cleared plate', plate, np.where(lot, alpha, 0).astype(np.uint8))
    stack.add('Cleared overhang', plate, np.where(lot, 0, alpha).astype(np.uint8))
    if a.plan:
        from . import plan
        edited, edit, held, exact = plan.repair(a, daylight, stack.frame, plate, covered, lot, units, progress)
        stack.add('Scene plan spots', edited, edit.astype(np.uint8) * 255)
        cm[held & lot] = CODE['vehicle']  # Keeps condition replay from painting over a held object.
        cm[exact & lot] = CODE['fixture']
        c.write_mask(a.out / 'work/overhang_region.png', edit & ~lot)
        c.write_class_map(a.out / 'map.png', cm)
        ledger['pixels'] = c.legend(a.out / 'map_legend.json', a.out / 'map_legend.png', cm)
        ledger['reference_agreement'] = mapping.score(cm, lot, references(a, lot.shape))
        c.dump(a.out / 'map_report.json', ledger)
    c.write(a.out / 'work/cleared_only.png', stack.frame)
    stack.add('Kept fixtures', *condition.fixture_layer(daylight, cm, units, review.box_mask(lot.shape, review.fixtures_in_front(adj))))
    if a.plan:
        # A mapped fixture silhouette may be valid over an occlusion; ordinary map specks may not.
        stack.add('Scene plan holds and fixtures', daylight, (held | exact).astype(np.uint8) * 255)
    stack.save('clear')
    c.write(a.out / 'cleared.png', stack.frame)
    c.dump(a.out / 'work/alignment.json', dict(tiles=stats, tone=tone, uncovered_lot_pixels=int(gaps.sum()), spots=spot_state))
    return dict(tiles=len(tiles), spot_tiles=spot_state, uncovered_lot_pixels=int(gaps.sum()), plate_check=refine)


def stage_condition(a, progress):
    from . import compose, condition
    _, daylight, lot, units = frame(a)
    cm = c.read_class_map(a.out / 'map.png')
    rows = load_items(a.out / 'work', 'conditions')
    ground = load_items(a.out / 'work', 'ground')
    cleared = c.read(a.out / 'cleared.png')
    start = len(c.load(a.out / 'work/layers_clear.json'))
    stack = compose.Stack(cleared, a.out, start=start, stage='condition')
    (g_rgb, g_alpha), g_ledger = condition.ground_layers(daylight, cleared, cm, ground, units)
    if a.plan:
        exact = c.read_mask(a.out / 'work/plan/exact.png', lot.shape)
        g_alpha[exact] = 0
    stack.add('Ground fixtures', g_rgb, g_alpha)
    out, ledger = condition.layers(daylight, cleared, cm, rows, units)
    names = dict(crack='Cracks', joint='Joints', patch='Patches', stain='Stains')
    for k in condition.TYPES:
        stack.add(names[k], *out[k])
    from . import review
    adj = review.load_adjustments(a.out)
    box_ledger = []
    if adj['keep']:                                   # real condition a review found missing
        holes = review.box_mask(lot.shape, adj['drop'] + adj['force'])
        (b_rgb, b_alpha), box_ledger = condition.box_layer(daylight, stack.frame, cm, adj['keep'], units, holes)
        stack.add('Restored by review', b_rgb, b_alpha)
    stack.save('condition')
    c.write(a.out / 'work/with_condition.png', stack.frame)
    c.write(a.out / 'condition_rgba.png', compose.flatten(stack.layers, a.out, daylight.shape,
                                                         set(names.values()) | {'Ground fixtures', 'Restored by review'}))
    before, _ = condition.count_present(daylight, daylight, cm, rows, ground, units)
    plate_only, _ = condition.count_present(daylight, cleared, cm, rows, ground, units)
    after, missing = condition.count_present(daylight, stack.frame, cm, rows, ground, units)
    report = dict(found_in_daylight={k: v['found'] for k, v in before.items()},
                  present_in_cleared_plate={k: v['present'] for k, v in plate_only.items()},
                  present_after_condition={k: v['present'] for k, v in after.items()},
                  dropped_on_purpose=[r for r in ledger if r['state'] != 'restored'] +
                                     [r for r in g_ledger if r['state'].startswith('not restored')],
                  not_visible_after=missing, ground_fixtures=g_ledger, restored_by_review=box_ledger)
    c.dump(a.out / 'condition_report.json', report)
    c.dump(a.out / 'work/condition_ledger.json', ledger)
    return dict(found=report['found_in_daylight'], present=report['present_after_condition'])


def stage_sweep(a, progress):
    from . import compose, sweep
    _, daylight, lot, units = frame(a)
    cm = c.read_class_map(a.out / 'map.png')
    current = c.read(a.out / 'work/with_condition.png')
    from . import review
    adj = review.load_adjustments(a.out)
    # A spot tile was made to put a fixture back where an object hid it: what it drew inside its request
    # box has no witness in the daylight photo and is not a leftover, so the sweep stays out of that box
    # too (a later review pointing at a leftover there still lets it in).
    spot_state = c.load(a.out / 'work/alignment.json').get('spots', {})
    used_spots = [row for i, row in enumerate(adj['spots']) if spot_state.get(f'spot{i:02d}', {}).get('accepted')]
    keep_out = review.box_mask(lot.shape, adj['protect'])
    held_path = a.out / 'work/plan/held_initial.png'
    if not held_path.exists():
        held_path = a.out / 'work/plan/held.png'
    held = c.read_mask(held_path, lot.shape) if a.plan else np.zeros(lot.shape, bool)
    keep_out |= held
    exact = c.read_mask(a.out / 'work/plan/exact.png', lot.shape) if a.plan else np.zeros(lot.shape, bool)
    keep_out |= exact
    force = review.box_mask(lot.shape, adj['force']) & ~(held | exact) if adj['force'] else None
    if used_spots:                                # ...but paint the photo shows there is still a leftover
        keep_out |= review.box_mask(lot.shape, used_spots) & ~c.dilate(cm == CODE['paint'], units.pm(1.2))
    fixed, changed, kinds, report = sweep.run(current, daylight, cm, units, passes=a.sweep_passes,
                                               force=force,
                                              protect=keep_out if keep_out.any() else None,
                                              progress=lambda m: progress.note('sweep', m))
    report['review_boxes'] = dict(forced=len(adj['force']), kept_out=len(adj['protect']), spot_tiles_kept_out=len(used_spots))
    start = len(c.load(a.out / 'work/layers_clear.json')) + len(c.load(a.out / 'work/layers_condition.json'))
    stack = compose.Stack(current, a.out, start=start, stage='sweep')
    stack.add('Sweep repairs', fixed, changed.astype(np.uint8) * 255)
    assert np.array_equal(stack.frame, fixed)
    if a.pass_c:
        from . import plan
        pixels, fixes = plan.pass_c_fixes(a, fixed, daylight, lot, cm, units, progress)
        stack.add('Scoped Pass C fixes', pixels, fixes.astype(np.uint8) * 255)
    stack.save('sweep')
    c.write(a.out / 'slab.png', stack.frame)
    c.write(a.out / 'sweep_rgba.png', np.dstack((np.where(changed[..., None], fixed, 0), changed.astype(np.uint8) * 255)))
    left = np.zeros(lot.shape, np.uint8)
    for i, k in enumerate(sweep.KINDS, 1):
        left[kinds[k]] = i
    cv.imwrite(str(a.out / 'work/sweep_leftover_kinds.png'), left)
    report['changed_pixels'] = int(changed.sum())
    c.dump(a.out / 'sweep_report.json', report)
    return dict(before=report['before']['actionable_pixels'], after=report['after_pixels'],
                passes=len(report['passes']))


def stage_compose(a, progress):
    from . import compose, condition
    _, daylight, lot, units = frame(a)
    slab = c.read(a.out / 'slab.png')
    assert np.array_equal(compose.restack(daylight, a.out), slab), 'layers do not recompose to slab.png'
    outside = int((np.any(slab != daylight, axis=2) & ~lot & ~c.read_mask(a.out / 'work/overhang_region.png')).sum())
    if a.plan:
        allowed = lot | c.read_mask(a.out / 'work/plan/approved.png', lot.shape)
        holds = c.read_mask(a.out / 'work/plan/held.png', lot.shape)
        exact = c.read_mask(a.out / 'work/plan/exact.png', lot.shape)
        changes = np.any(slab != daylight, axis=2)
        assert not (changes & ~allowed).any(), 'slab changed pixels outside the lot and approved regions'
        assert not (changes & (holds | exact)).any(), 'held object or judge fixture was altered'
    proof = compose.write_psd(a.daylight, a.out, a.out / 'slab.png')
    cm = c.read_class_map(a.out / 'map.png')
    rows = load_items(a.out / 'work', 'conditions')
    ground = load_items(a.out / 'work', 'ground')
    after, missing = condition.count_present(daylight, slab, cm, rows, ground, units)
    report = c.load(a.out / 'condition_report.json')
    report['present_in_final_slab'] = {k: v['present'] for k, v in after.items()}
    report['not_visible_in_final_slab'] = missing
    c.dump(a.out / 'condition_report.json', report)
    c.write_jpeg(a.out / 'slab.jpg', slab, 93)
    proof['changed_pixels_outside_lot_and_overhang_region'] = outside
    c.dump(a.out / 'psd_verify.json', proof)
    return proof


def stage_check(a, progress):
    from . import review
    if a.review_calls <= 0:
        return dict(skipped='--review-calls 0')

    def rerun(stages):
        for stage in stages:
            code = subprocess.run(child_command(stage), env=os.environ.copy()).returncode
            if code:
                raise SystemExit(f'[slab] {stage} failed (exit {code}) while fixing reported defects')

    return review.run(a, progress, rerun)


def child_command(stage: str):
    """This same command line, for one stage, in its own process."""
    args, skip = [], 0
    for word in sys.argv[1:]:
        if skip:
            skip -= 1
        elif word in ('--stage', '--redo'):
            skip = 1
        elif not word.startswith(('--stage=', '--redo=')):
            args.append(word)
    return [sys.executable, '-m', 'pipeline.v3.slab', *args, '--stage', stage]


RUN = dict(detect=stage_detect, map=stage_map, tiles=stage_tiles, plate=stage_plate, condition=stage_condition,
           sweep=stage_sweep, compose=stage_compose, check=stage_check)


def parser():
    p = argparse.ArgumentParser(prog='python -m pipeline.v3.slab', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--original', type=Path, required=True, help='source photo (dusk or as shot)')
    p.add_argument('--daylight', type=Path, required=True, help='registered daylight version; condition pixels come from here')
    p.add_argument('--lot', type=Path, required=True, help='lot outline mask, same frame')
    p.add_argument('--out', type=Path, required=True, help='output folder (keep client photos outside the repo)')
    p.add_argument('--plan', type=Path, help='photo-bound scene judge Pass B plan')
    p.add_argument('--road-donor', type=Path, help='optional registered prior clean frame, used only for approved road edits')
    p.add_argument('--spot-generations', type=int, help='initial spot generation limit within --max-generations')
    p.add_argument('--pass-c', type=Path, help='finished scene judge ledger for --reviewed-slab; rerun from sweep')
    p.add_argument('--reviewed-slab', type=Path, help='immutable lossless slab file actually reviewed by Pass C')
    p.add_argument('--pass-c-spot-generations', type=int, default=0, help='reserve follow-up calls for unfinished original spots identified by Pass C')
    p.add_argument('--objects', type=Path, help='optional reference mask of removable objects: scoring only')
    p.add_argument('--keep', type=Path, help='optional reference mask of kept fixtures: scoring only')
    p.add_argument('--ref-paint', type=Path, help='optional reference mask of paint: scoring only')
    p.add_argument('--ref-features', type=Path, help='optional ground-feature list (JSON with id/type/box): scoring only')
    p.add_argument('--vehicle-weights', type=Path, default=Path(__file__).resolve().parents[3] / '.deps/yolo11m-seg.pt')
    p.add_argument('--scale', type=float, default=1.0, help='multiplier on every width-relative length (closer or farther photos)')
    p.add_argument('--tile-scale', type=float, default=1.5, help='most native px per generated px in a tile')
    p.add_argument('--max-tiles', type=int, default=6)
    p.add_argument('--max-generations', type=int, default=12, help='image-generation budget for this output folder')
    p.add_argument('--review-calls', type=int, default=40, help='independent-check budget; 0 skips the check')
    p.add_argument('--review-rounds', type=int, default=3, help='most reviews of one region (review, fix, review again)')
    p.add_argument('--focus', action='append', default=[], metavar='NAME:X0,Y0,X1,Y1',
                   help='a place the check must always look at (repeatable)')
    p.add_argument('--finding', action='append', default=[], metavar='KIND:X0,Y0,X1,Y1[:NOTE]',
                   help='a defect the operator saw; it goes through the same stage fixes as a reviewer finding (repeatable)')
    p.add_argument('--sweep-passes', type=int, default=3)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--memory', default='6G', help='run-capped limit per stage subprocess')
    p.add_argument('--stage', choices=STAGES, help='run only this stage, in this process')
    p.add_argument('--redo', action='append', default=[], choices=STAGES, help='force a stage (and the ones after it)')
    return p


def main():
    if sys.argv[1:2] == ['spotfix']:
        from .spotfix import cli
        return cli(sys.argv[2:])
    a = parser().parse_args()
    if a.plan and (a.finding or a.focus):
        raise SystemExit('--plan replaces hand --finding and --focus coordinates')
    if a.road_donor and not a.plan:
        raise SystemExit('--road-donor requires --plan')
    if bool(a.pass_c) != bool(a.reviewed_slab) or a.pass_c and not a.plan:
        raise SystemExit('--pass-c and --reviewed-slab require each other and --plan')
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.plan:
        from . import plan
        plan.bind_run(a)
    cv.setNumThreads(a.threads)
    progress = c.Progress(a.out / 'progress.json')
    if a.stage:
        progress.mark(a.stage, 'running')
        started = time.monotonic()
        try:
            result = RUN[a.stage](a, progress)
        except BaseException as exc:
            progress.mark(a.stage, 'failed', error=repr(exc)[:400])
            raise
        progress.mark(a.stage, 'done', seconds=round(time.monotonic() - started, 1), result=result)
        return
    # Orchestrator: one bounded subprocess per stage, resumable from the progress file.
    capped = ['run-capped', a.memory] if subprocess.run(['which', 'run-capped'], capture_output=True).returncode == 0 else []
    forced = False
    for stage in STAGES:
        forced = forced or stage in a.redo
        if progress.done(stage) and not forced:
            print(f'[slab] {stage}: done earlier, skipped')
            continue
        cmd = [*capped, *child_command(stage)]
        print(f'[slab] {stage}: running', flush=True)
        code = subprocess.run(cmd, env=os.environ.copy()).returncode
        progress = c.Progress(a.out / 'progress.json')
        if code or not progress.done(stage):
            raise SystemExit(f'[slab] {stage} failed (exit {code}); see {a.out / "progress.json"}')
        print(f'[slab] {stage}: {progress.state["stages"][stage].get("result")}', flush=True)


if __name__ == '__main__':
    main()
