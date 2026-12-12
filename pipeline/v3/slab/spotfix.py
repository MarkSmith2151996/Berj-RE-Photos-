"""Photo-bound whole-object spot repair shared by slab and front."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from ..cleanslate import concrete as c
from ..front.common import Run, StageError, dump, image, inside_repo, load, mask, sha, write, write_mask
from ..inspect.repair import fixture_matte, spot_alpha
from . import clear
from .common import Units

MARGIN = 21


def at(box):
    x, y, r, b = box
    return np.s_[y:b, x:r]


def shape_box(region):
    x, y, w, h = cv.boundingRect(region.astype(np.uint8))
    return x, y, x + w, y + h


def traces(rows, shape):
    out = np.zeros(shape, np.uint8)
    for row in rows:
        cv.fillPoly(out, [np.asarray(row, np.int32)], 1)
    return out > 0


def prepare(photo, folder, dest, evidence=None):
    """Bind the plan to the daylight and group intersecting 21 px envelopes.

    Body IDs (including disjoint visible parts) and shadow IDs come from front
    masks. Optional native traces are source-visible evidence, not donor pixels.
    """
    base = image(photo)
    shape = base.shape[:2]
    plan = load(folder / 'scene_plan.json')
    digest = sha(photo)
    if plan['target_sha256'] != digest:
        raise StageError('spot plan and daylight checksum differ')
    extra = load(evidence) if evidence else {}
    if evidence and extra.get('photo_sha256') != digest:
        raise StageError('spot evidence is not bound to this daylight')
    rows = {r['id']: r for r in plan['findings']}
    promoted = set(extra.get('promote', []))
    if any(k not in rows or rows[k]['outcome'] != 'remove' for k in promoted):
        raise StageError('spot promotions must be existing approved removals')
    body = image(folder / 'body_owner.png', cv.IMREAD_UNCHANGED)
    shadow = image(folder / 'shadow_owner.png', cv.IMREAD_UNCHANGED)
    if body.shape != shape or shadow.shape != shape:
        raise StageError('instance owner maps are not in the daylight frame')
    fixture = traces(extra.get('fixtures', []), shape)
    exact = traces(extra.get('preserve', []), shape) | mask(folder / 'scene_protect.png')
    held = {r['finding'] for r in plan['held']}
    items = [i for i in load(folder / 'items.json') if i['decision'] == 'remove']
    placements = {}
    for item in items:
        ident = item['id']
        core = (body == ident) | (shadow == ident)
        if core.any():
            placements[ident] = (item, c.dilate(core, MARGIN))
    # A hard public-road trace uses the independently authorized street mask.
    surface = None
    for row in rows.values():
        if row['shape'] == 'surface' and row['outcome'] == 'remove' and row['id'] not in held:
            if surface is None:
                surface = mask(folder / 'scene_surface.png')
            core = np.zeros(shape, bool)
            core[at(row['box'])] = surface[at(row['box'])]
            if core.any():
                placements[row['id']] = (dict(id=row['id'], judge_id=row['id'], kind='surface', box=row['box'],
                                              route=row.get('route')), c.dilate(core, MARGIN))
    selected = {ident for ident, (i, _) in placements.items() if i.get('route') == 'spot' or i['judge_id'] in promoted}
    groups = []
    while selected:
        first = next(ident for ident in placements if ident in selected)
        group = [first]
        region = placements[first][1].copy()
        while True:
            touching = [ident for ident, (_, envelope) in placements.items() if ident not in group and (envelope & region).any()]
            if not touching:
                break
            for ident in touching:
                group.append(ident)
                region |= placements[ident][1]
        selected.difference_update(group)
        for ident in group:
            del placements[ident]
        groups.append((group, region))
    by_id = {i['id']: i for i in items}
    kept = mask(folder / 'kept_objects.png')
    dest.mkdir(parents=True, exist_ok=True)
    result, reserved = [], np.zeros(shape, bool)
    for index, (group, region) in enumerate(groups, 1):
        key = f'G{index:02d}'
        box = shape_box(region)
        core, members, bodies = np.zeros(shape, bool), [], np.zeros(shape, bool)
        for ident in group:
            item = by_id.get(ident)
            if item:
                bodies |= body == ident
                core |= (body == ident) | (shadow == ident)
            else:
                row = rows[ident]
                core[at(row['box'])] |= surface[at(row['box'])]
                item = dict(id=ident, judge_id=ident, kind='surface', box=row['box'])
            members.append(item)
        # Do not cut a kept vehicle, even if its bounding box shares this area.
        # Source traces are trusted only at the *actual* fixture silhouette.
        envelope = region & ~kept
        core &= ~fixture
        # Preserve actual visible scene context; the 21px envelope still gives
        # registration/composite room across curb/wall boundaries when needed.
        safe = ~c.dilate(core, 4) | exact
        conflict = int((core & exact).sum())
        # Broad scene flag boxes are not authoritative where they cover the
        # approved visible body. Report the overlap, and keep their visible pixels.
        safe &= ~core
        local = at(box)
        for label, pixels in [('region', envelope), ('core', core), ('body', bodies & ~fixture), ('keep', safe), ('fixture', fixture)]:
            write_mask(dest / key / f'{label}.png', pixels[local])
        reserved |= region
        result.append(dict(id=key, box=box, items=members, protected_box_core_overlap=conflict))
    spec = dict(photo_sha256=digest, evidence_sha256=sha(evidence) if evidence else None, groups=result,
                reserved_sha256=None)
    write_mask(dest / 'reserved.png', reserved)
    spec['reserved_sha256'] = sha(dest / 'reserved.png')
    dump(dest / 'plan.json', spec)
    return spec


def instruction(group, frame, retry=False):
    x, y, _, _ = frame
    pieces = []
    for i in group['items']:
        l, t, r, b = i['box']
        # Generic class plus crop-local position: no tenant or site names.
        kind = {'vehicle': 'vehicle', 'person': 'person', 'surface': 'transient road trace'}.get(i['kind'], 'temporary object')
        pieces.append(f"{kind} [{l-x},{t-y},{r-x},{b-y}]")
    return c.spot_prompt('remove ONLY ' + '; '.join(pieces) + ' and their own shadows') + (
        '\nThe coordinates are relative to this crop. Continue the existing wall, joints, curb, sidewalk and grass edge '
        'where hidden, matching both sides; no vehicle remnants or dark fill bands. Keep existing lines aimed exactly at '
        'their visible ends. Keep real wheel stops and paint exactly where photographed; do not duplicate or add any. '
        'Retain wear, stains, cracks, brick courses, signs, poles and their shadows. No changes to other vehicles or '
        'fixtures, and no invented text, artwork or storefront details. Keep the framing and gray padding exactly fixed.'
        + (' The flat gray islands inside the scene mark occlusions to fill, not permanent objects. Continue the'
           ' adjacent real surfaces through each marked island; do not move, stretch or multiply the wheel stops.' if retry else ''))


def check(ref, candidate, body, core, guards, parts):
    """Reject source-like body structure/colors and breaks along known edges.

    This is a rejection screen; an independent visual review can veto a donor.
    """
    from ..front.clear import structure_kept

    rows, reasons = [], []
    a, b = cv.cvtColor(ref, cv.COLOR_BGR2LAB).astype(np.float32), cv.cvtColor(candidate, cv.COLOR_BGR2LAB).astype(np.float32)
    delta = np.linalg.norm(a - b, axis=2)
    for key, part in parts:
        part &= body
        if not part.any():
            continue
        x, y, r, z = shape_box(part)
        keep = structure_kept(ref, candidate, part, [np.array([(x, y), (r-1, y), (r-1, z-1), (x, z-1)], np.int32)])
        ring = c.dilate(part, 9) & ~core & ~guards
        chroma = np.median(a[ring, 1:], axis=0) if ring.any() else np.array([128., 128.])
        colored = part & (np.linalg.norm(a[:, :, 1:] - chroma, axis=2) > 18)
        same_color = colored & (np.linalg.norm(a[:, :, 1:] - b[:, :, 1:], axis=2) < 8) & (abs(a[:, :, 0] - b[:, :, 0]) < 22)
        color_share = float(same_color.sum() / max(1, colored.sum()))
        unchanged = float((delta[part] < 10).mean())
        # Correlation alone can be large for a near-flat donor with a faint halo.
        if (keep is not None and keep > .48 and unchanged > .18) or unchanged > .66 or (colored.sum() >= 15 and color_share > .43):
            reasons.append(f'{key}: retained body or color')
        rows.append(dict(id=key, structure=keep, unchanged=unchanged, color_share=color_share))
    # Compare sharp source edges at the visible anchors beside the core. This
    # is a local curb/joint alignment screen, not a claim about hidden geometry.
    edge = lambda v: cv.Canny(v[:, :, 0].astype(np.uint8), 28, 64) > 0
    anchor = c.dilate(core, 9) & ~c.dilate(core, 3) & ~guards & edge(a)
    aligned_share = float((anchor & c.dilate(edge(b), 3)).sum() / max(1, anchor.sum()))
    if anchor.sum() >= 18 and aligned_share < .65:
        reasons.append('visible curb, joint, paint or wall edge did not align')
    return dict(accepted=not reasons, rejected=reasons, objects=rows, anchor_pixels=int(anchor.sum()), anchor_share=aligned_share)


def execute(photo, plan_path, out, current_path, left, progress, *, workers=2, attempts=2, review=None):
    started = time.monotonic()
    plan = load(plan_path)
    if plan['photo_sha256'] != sha(photo) or plan['reserved_sha256'] != sha(out / 'reserved.png'):
        raise StageError('spot plan or reserved mask checksum mismatch')
    base, current = image(photo), image(current_path)
    if base.shape != current.shape or (np.any(base != current, axis=2) & mask(out / 'reserved.png')).any():
        raise StageError('clear edited inside the reserved whole-object region; rerun clear')
    veto = load(review) if review else {}
    ranked = list(plan['groups'])
    proposed = {}
    context = np.ones(base.shape[:2], bool)
    units = Units(base.shape[1])

    def one(group, number, launch):
        key = group['id']
        box = group['box']
        pad = max(36, round(.36 * max(box[2] - box[0], box[3] - box[1])))
        job = clear.spot_job(base, context, box, out / key, 0, units, min_width=260, pad=pad)
        frame = load(job / 'crop.json')['xyxy']
        ref = image(job / 'input.png')
        offset = [box[0] - frame[0], box[1] - frame[1]]
        view = np.s_[offset[1]:offset[1] + box[3] - box[1], offset[0]:offset[0] + box[2] - box[0]]
        region, core, body, keep, fixture = [mask(out / key / f'{k}.png') for k in ('region', 'core', 'body', 'keep', 'fixture')]
        label = f'attempt{number}'
        dest = job / label
        try:
            if not dest.exists() and launch:
                progress(f'spotfix: generating {key} {label}')
                prompt = instruction(group, frame, retry=number > 1)
                if number == 1:
                    clear.generate(job, label, prompt)
                else:
                    guide = ref.copy()
                    guide[view][core] = np.array([127, 127, 127], np.uint8)
                    write(job / 'retry_input.png', guide)
                    c.generate(job, label, prompt=prompt, alternate=job / 'retry_input.png')
            if not dest.exists():
                return dict(accepted=False, unavailable=True, rejected=['generation budget exhausted'])
            receipt = load(dest / 'receipt.json')
            if not receipt['accepted'] or receipt['output_sha256'] != sha(dest / 'raw.png'):
                raise ValueError(f"generation failed receipt audit (Codex exit {receipt.get('exit')}; {dest.name}/receipt.json)")
            fixed = c.crop(context, frame)
            fixed[view] &= ~c.dilate(region, 4)
            pixels, valid, fit = c.align(ref, fixed, image(dest / 'raw.png'))
            if not math.isfinite(fit['p90']) or fit['p90'] > 4:
                raise ValueError(f"landmark p90 {fit['p90']:.2f} px over 4 px")
            alpha = spot_alpha(region, core, valid[view])
            if alpha is None:
                raise ValueError('incomplete registered envelope coverage')
            src = base[at(box)]
            tile = pixels[view].copy()
            # Photographed condition, paint and brick beside the occluder stay
            # exact. Feather only in the inner donor ring; the whole core is opaque.
            alpha = np.minimum(alpha, c.inward(~keep, 4))
            alpha[core] = 255
            pasteback = fixture_matte(src, fixture & region, np.zeros_like(core))
            # The tight interior trace is source evidence, even across the car.
            pasteback[fixture & region & core] = 255
            pasteback[fixture & region & c.dilate(core, 2)] = 255
            # A few dark contact-shadow pixels can sit just beyond the detector
            # support. If the operator traced them in the source, they may join
            # the opaque core, but only within this group's existing envelope.
            if isinstance(veto.get('shadow_extension'), dict):
                extension = traces(veto['shadow_extension'].get(key, []), base.shape[:2])[at(box)]
                alpha[extension & region & ~fixture] = 255
            candidate = c.blend(c.blend(src, tile, alpha), src, pasteback)
            # Source color/shape screen per instance, not just the aggregate.
            parts = []
            for item in group['items']:
                if item['kind'] == 'surface':
                    continue
                own = np.zeros_like(core)
                x, y, r, b = item['box']
                own[max(0, y-box[1]):b-box[1], max(0, x-box[0]):r-box[0]] = True
                parts.append((item['judge_id'] or item['id'], own))
            report = check(src, candidate, body, core, fixture, parts)
            # Reuse the clear tool's reintroduction check for previously removed
            # pixels outside the spot reservation (these must never re-enter).
            already_clear = np.any(base != current, axis=2) & ~mask(out / 'reserved.png')
            replay_check = clear.spot_check(base, current, dict(box=frame, valid=valid, pixels=pixels), already_clear, units)
            report['outside_donor_reintroduction'] = replay_check
            if f'{key}/{label}' in veto:
                report['accepted'] = False
                report['rejected'].append(veto[f'{key}/{label}'])
            write(dest / 'candidate.png', candidate)
            write_mask(dest / 'alpha.png', alpha > 0)
            return dict(report, p90=fit['p90'], fit=fit, fixture_pixels=int((pasteback > 0).sum()))
        except (ValueError, OSError, KeyError, cv.error) as exc:
            return dict(accepted=False, rejected=[f'{type(exc).__name__}: {exc}'])

    result = {g['id']: dict(g, attempts={}, selected=None) for g in ranked}
    for number in range(1, attempts + 1):
        active = [g for g in ranked if not result[g['id']]['selected']]
        room = left()
        work = []
        for g in active:
            existing = (out / g['id'] / 'spot00' / f'attempt{number}').exists()
            launch = not existing and room > 0
            room -= int(launch)
            work.append((g, number, launch))
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for (g, _, _), row in zip(work, pool.map(lambda args: one(*args), work)):
                key = g['id']
                result[key]['attempts'][f'attempt{number}'] = row
                if row['accepted']:
                    result[key]['selected'] = f'attempt{number}'
                progress(f"spotfix: {key} attempt{number} {'passed numeric checks' if row['accepted'] else row['rejected']}")
                dump(out / 'progress.json', result)
    edited = current.copy()
    for key, row in result.items():
        if row['selected']:
            area = mask(out / key / 'region.png')
            edited[at(row['box'])][area] = image(out / key / 'spot00' / row['selected'] / 'candidate.png')[area]
    changed = np.any(edited != current, axis=2)
    if (changed & ~mask(out / 'reserved.png')).any():
        raise StageError('spot composite escapes its authorized envelopes')
    write(out / 'spotfixed.png', edited)
    write_mask(out / 'changed.png', changed)
    info = dict(groups=list(result.values()), changed_pixels=int(changed.sum()), changed_outside_envelopes=0,
                current_sha256=sha(current_path), photo_sha256=sha(photo), seconds=round(time.monotonic() - started, 2))
    dump(out / 'spotfix.json', info)
    return info


def stage(run: Run):
    if str(run.options.get('judge', '1')) == '0':
        return dict(skipped='judge=0')
    out = run.dir('spotfix')
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = load(out / 'plan.json')
        evidence = run.reuse.get('spot_evidence')
        if plan['evidence_sha256'] != (sha(evidence) if evidence else None):
            raise StageError('spot evidence changed after clear; rerun clear with the same evidence')
        info = execute(run.base, out / 'plan.json', out, run.dir('clear') / 'cleared.png',
                       lambda: run.left('generation'), run.log, workers=int(run.options.get('spot_workers', 2)),
                       attempts=1 if run.flag('spot_first_only') else 2, review=run.reuse.get('spot_review'))
    return dict(groups=len(info['groups']), passed=sum(bool(r['selected']) for r in info['groups']), changed_pixels=info['changed_pixels'])


def cli(args):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('photo', 'plan', 'out'):
        p.add_argument(f'--{name}', type=Path, required=True)
    p.add_argument('--current', type=Path, help='Aligned, reserved-region-safe clear PNG (defaults to the daylight photo)')
    p.add_argument('--review', type=Path, help='JSON mapping of group/attempt keys to visual rejection reasons')
    p.add_argument('--max-generations', type=int, default=10)
    p.add_argument('--workers', type=int, default=2)
    a = p.parse_args(args)
    if inside_repo(a.out) or a.plan.resolve().parent != a.out.resolve():
        p.error('--plan must be the prepared plan.json in the private --out directory')
    with (a.out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(a.photo, a.plan, a.out, a.current or a.photo,
                lambda: a.max_generations - len(list(a.out.glob('G*/spot*/attempt*'))),
                lambda msg: print(msg, flush=True), workers=a.workers, review=a.review)
