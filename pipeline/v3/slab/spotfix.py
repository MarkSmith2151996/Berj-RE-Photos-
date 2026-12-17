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


LEFT_SHARE = .10     # share of a removed object's footprint the cleared lot still shows as something other than pavement
LEFT_GAP = .02       # share of its footprint no accepted clear tile covered (the daylight base, object and all)


def leftover_measures(base, cleared, body, shadow, gaps, clean, ident, s, surface=None, skip=None, protected=None):
    """What the lot clear left of one removed object, read inside its own footprint (body and shadow).

    ``clean`` is cleared pavement nothing was removed from. A footprint pixel is left over when the
    cleared lot there holds a dark or light blob narrower than the object itself: a black-hat or
    top-hat at the object's short side, above 3.5 times that measure's robust spread on the clean
    pavement around it (wheels, a dark smear, a ghost of the body, a shadow kept). A step between two
    surfaces (asphalt meeting a walk or an older slab) is not a blob and does not count. Pieces
    smaller than a wheel would be are left out. Also measured: the share of the footprint no clear
    tile covered, and how much of the object's own fine structure the cleared lot still shows.
    ``protected`` (RE-089) are permanent things standing in or over the footprint (a pole in front of the
    object, lamp heads above it): they are not pavement, never part of a leftover, and the structure
    test leaves them out.
    Only the footprint on the lot ``surface`` is read for blobs (what stood against a wall or on
    grass is not pavement), and before reading, everything around that is not clean pavement (paint,
    kept things, other ground) is filled with the clean pavement's own smoothed level, so a stripe
    or a walk beside the object does not make the pavement between look like a blob.
    A shadow the masks stage did not trace (it lies past the traced shadow) stays behind as a dark
    blob beside the body: dark blobs are also read in a ring half the body's short side wide, and
    count when they touch the footprint; the footprint returned grows to take them in.
    """
    from ..front.clear import structure_kept

    core = (body == ident) | (shadow == ident)
    ys, xs = np.nonzero(core)
    if not ys.size:
        return None
    if surface is None:
        surface = np.ones(core.shape, bool)
    if skip is not None:        # paint and kept fixtures inside the footprint are not pavement either
        surface = surface & ~skip
    if protected is not None:   # nor are permanent things standing in or over it
        surface = surface & ~protected
    h, w = core.shape
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    size = max(x1 - x0, y1 - y0)
    own = body == ident
    bys, bxs = np.nonzero(own)
    reach = max(3, round(.5 * min(np.ptp(bxs) + 1, np.ptp(bys) + 1))) if bys.size else 0
    pad = max(8, size, reach + 4)
    l, t, r, b = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    window = np.s_[t:b, l:r]
    part, open_ground = core[window] & surface[window], clean[window] & ~core[window]
    ring = (c.dilate(own[window], reach) & ~core[window] & surface[window]) if reach else np.zeros_like(part)
    read = part | ring
    if open_ground.sum() < 50:
        open_ground = clean[window]
    level = cv.medianBlur(cv.cvtColor(cleared[window], cv.COLOR_BGR2LAB)[..., 0], 3).astype(np.float32)
    ok = open_ground.astype(np.float32)
    sigma = max(4.0, size / 2)
    fill = cv.GaussianBlur(level * ok, (0, 0), sigma) / np.maximum(cv.GaussianBlur(ok, (0, 0), sigma), 1e-3)
    fill[cv.GaussianBlur(ok, (0, 0), sigma) < 1e-3] = float(np.median(level[open_ground])) if open_ground.any() else 128.0
    level = np.where(open_ground | read, level, fill)
    near = np.abs(level - fill)[open_ground]
    k = max(4.0, 2 * 1.4826 * float(np.median(near))) if near.size else 8.0
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (max(5, min(x1 - x0, y1 - y0)) | 1,) * 2)
    odd = np.zeros(part.shape, bool)
    cuts = []
    # Dark blobs are read with everything brighter than the pavement held at the pavement (a kept pole
    # or a stripe does not make the pavement beside it a dark blob), bright blobs the other way round.
    for op, held, where in ((cv.MORPH_BLACKHAT, np.minimum(level, fill + k), read),
                            (cv.MORPH_TOPHAT, np.maximum(level, fill - k), part)):
        hat = cv.morphologyEx(np.uint8(np.clip(held, 0, 255)), op, kernel).astype(np.float32)
        values = hat[open_ground] if open_ground.any() else hat[part]
        centre = float(np.median(values)) if values.size else 0.0
        spread = 1.4826 * float(np.median(np.abs(values - centre))) if values.size else 0.0
        cut = max(7.0, centre + 3.5 * spread)
        cuts.append(cut)
        odd |= where & (hat > cut)
    cut = max(cuts)
    smallest = max(6, round((.08 * min(x1 - x0, y1 - y0)) ** 2))
    count, labels, stats, _ = cv.connectedComponentsWithStats(odd.astype(np.uint8), 8)
    big = np.zeros(count, bool)
    big[1:] = stats[1:, cv.CC_STAT_AREA] >= smallest
    touching = np.zeros(count, bool)
    touching[np.unique(labels[c.dilate(part, 2) & odd])] = True
    big &= touching                     # a blob in the ring counts only when it reaches the footprint
    remnant = np.zeros(core.shape, bool)
    remnant[window] = big[labels]
    if remnant.sum() < 4 * smallest:        # less than a few wheels' worth is grain, not a leftover
        remnant[:] = False
    beside = remnant & ~core
    core = core | (c.dilate(beside, 3) & surface)
    contours, _ = cv.findContours((body == ident).astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    pieces = [q.reshape(-1, 2) for q in contours if len(q) >= 3]
    kept = structure_kept(base, cleared, np.ones(core.shape, bool) if protected is None else ~protected, pieces) if pieces else None
    return dict(core_px=int(core.sum()), lot_px=int(part.sum()), left_px=int(remnant.sum()), beside_px=int(beside.sum()),
                left_share=round(float(remnant.sum() / max(part.sum(), 1)), 4),
                gap_share=round(float((core & gaps).sum() / core.sum()), 4), structure_kept=None if kept is None else round(kept, 3),
                cut=round(cut, 2)), core, remnant


def leftover_context(run: Run) -> dict:
    """Everything the leftover reading needs besides the image it reads (the same for the plan and the gate)."""
    from ..front import protect

    folder, source = run.dir('masks'), run.dir('clear')
    base = image(run.base)
    shape = base.shape[:2]
    body = image(folder / 'body_owner.png', cv.IMREAD_UNCHANGED)
    shadow = image(folder / 'shadow_owner.png', cv.IMREAD_UNCHANGED)
    gaps = mask(source / 'gaps.png')
    edit = mask(source / 'edit.png')
    kept = mask(folder / 'kept_objects.png')
    # Blobs are read on the lot's own pavement only: a walk or a pad the envelope reaches is another surface.
    lot = c.inward(mask(folder / 'lot.png'), 3) == 255
    items = [i for i in load(folder / 'items.json') if i['decision'] == 'remove' and i.get('route') != 'road']
    removed = np.isin(body, [i['id'] for i in items]) | np.isin(shadow, [i['id'] for i in items])
    # Paint, kept things and the fixtures the clear itself put back (poles, posts) are not pavement.
    restored = mask(source / 'keep.png') if (source / 'keep.png').exists() else np.zeros(shape, bool)
    skip = c.dilate(mask(folder / 'paint.png') | kept | restored, 2)
    clean = edit & ~gaps & ~c.dilate(removed, 4) & ~skip
    protected_map = guarded = None
    if protect.on(run, protect.PROTECT):
        protected_map, _ = protect.load_map(run)
        if protected_map is None:
            raise StageError('the protected-things map is missing: rerun clear with protect_fixtures on')
        guarded = c.dilate(protected_map, 1)        # a hat reads a thin pole's edge pixels as well
    return dict(base=base, body=body, shadow=shadow, gaps=gaps, kept=kept, lot=lot, items=items, skip=skip, clean=clean,
                protected_map=protected_map, protected=guarded)


def leftovers(run: Run, dest: Path) -> dict:
    """judge=0 route: whole-object repair plan for what the lot clear left of removed objects.

    The plan comes from the masks stage's own removed items (``03-masks/items.json``, not a scene
    judge): an item is a leftover when the cleared lot still shows part of it (``leftover_measures``:
    ``LEFT_SHARE`` of its footprint, or ``LEFT_GAP`` of it uncovered, or the clear's own
    ``STILL_THERE`` structure test). Leftovers whose 21 px envelopes touch are one group; groups are
    ranked by how much is left, so the generation budget goes to the worst first. The repair works on
    the cleared image (what the generation sees and what it is pasted into), so the pavement it
    continues is the cleared lot's own.
    """
    from ..front.clear import STILL_THERE

    folder, source = run.dir('masks'), run.dir('clear')
    current = source / 'cleared.png'
    cleared = image(current)
    x = leftover_context(run)
    base, body, shadow, gaps, kept, items, guarded = x['base'], x['body'], x['shadow'], x['gaps'], x['kept'], x['items'], x['protected']
    shape = base.shape[:2]
    placements, measured = {}, []
    for item in items:
        found = leftover_measures(base, cleared, body, shadow, gaps, x['clean'], item['id'], run.s, surface=x['lot'],
                                  skip=x['skip'], protected=guarded)
        if found is None:
            continue
        row, core, remnant = found
        left = (row['left_share'] >= LEFT_SHARE or row['gap_share'] >= LEFT_GAP
                or (row['structure_kept'] or 0) >= STILL_THERE)
        measured.append(dict(id=item['id'], cls=item['cls'], box=item['box'], leftover=bool(left), **row))
        if left:
            severity = row['left_px'] + (core & gaps).sum()
            placements[item['id']] = (dict(item, leftover=True, judge_id=None), c.dilate(core, MARGIN), core,
                                      remnant | (core & gaps), severity)
    groups = []
    pending = set(placements)
    while pending:
        first = max(pending, key=lambda k: placements[k][4])
        group, region = [first], placements[first][1].copy()
        while True:
            touching = [k for k in pending if k not in group and (placements[k][1] & region).any()]
            if not touching:
                break
            group += touching
            for k in touching:
                region |= placements[k][1]
        pending.difference_update(group)
        groups.append((group, region))
    groups.sort(key=lambda g: -sum(placements[k][4] for k in g[0]))
    dest.mkdir(parents=True, exist_ok=True)
    result, reserved = [], np.zeros(shape, bool)
    for index, (group, region) in enumerate(groups, 1):
        key = f'G{index:02d}'
        box = shape_box(region)
        core, left = np.zeros(shape, bool), np.zeros(shape, bool)
        for ident in group:
            core |= placements[ident][2]
            left |= placements[ident][3]
        envelope = region & ~kept
        local = at(box)
        # RE-089 rule 1: permanent things are the group's fixtures (pasted back from their source) and
        # never a leftover of the object.
        fixture = (x['protected_map'] & region) if guarded is not None else np.zeros(shape, bool)
        if guarded is not None:
            left &= ~guarded
        for label, pixels in [('region', envelope), ('core', core), ('body', left), ('keep', ~c.dilate(core, 4)),
                              ('fixture', fixture)]:
            write_mask(dest / key / f'{label}.png', pixels[local])
        reserved |= region
        result.append(dict(id=key, box=box, items=[placements[k][0] for k in group], protected_box_core_overlap=0,
                           left_px=int(sum(placements[k][4] for k in group))))
    spec = dict(route='leftovers', photo_sha256=sha(current), evidence_sha256=None, groups=result, reserved_sha256=None,
                measured=measured, thresholds=dict(left_share=LEFT_SHARE, gap_share=LEFT_GAP, structure_kept=STILL_THERE))
    if guarded is not None:
        spec['protected'] = dict(pixels=int(x['protected_map'].sum()), rule='protect_fixtures')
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
        if i.get('leftover'):
            kind = f'what is left of a removed {kind} (wheels, a dark smear, a partial body or its shadow)'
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


def replay_groups(plan: dict, out: Path, earlier: Path) -> dict:
    """Reuse an earlier run's spot generations (RE-089 variants): no new generation is made.

    A group gets the generation of the earlier group with the same box, else of the earlier group whose
    generation frame holds this group's whole box (the smallest such frame). The earlier job folder is
    copied whole (its crop, input and attempts), so the generation is registered against the input it
    was made from. Groups no earlier frame holds get none.
    """
    import shutil
    earlier_plan = load(earlier / 'plan.json') if (earlier / 'plan.json').exists() else dict(groups=[])
    frames = []
    for g in earlier_plan['groups']:
        job = earlier / g['id'] / 'spot00'
        if (job / 'crop.json').exists():
            frames.append((g, job, load(job / 'crop.json')['xyxy']))
    mapping = {}
    for g in plan['groups']:
        job = out / g['id'] / 'spot00'
        if job.exists():
            continue
        x, y, r, b = g['box']
        same = [f for f in frames if list(f[0]['box']) == [x, y, r, b]]
        holds = sorted((f for f in frames if f[2][0] <= x and f[2][1] <= y and f[2][2] >= r and f[2][3] >= b),
                       key=lambda f: (f[2][2] - f[2][0]) * (f[2][3] - f[2][1]))
        chosen = (same or holds or [None])[0]
        if chosen is None:
            mapping[g['id']] = None
            continue
        shutil.copytree(chosen[1], job)
        for stale in job.glob('attempt*/candidate.png'):
            stale.unlink()
        dump(job / 'replayed.json', dict(source=str(chosen[1]), source_group=chosen[0]['id'], same_box=bool(same)))
        mapping[g['id']] = dict(source_group=chosen[0]['id'], same_box=bool(same))
    return mapping


def execute(photo, plan_path, out, current_path, left, progress, *, workers=2, attempts=2, review=None,
            reference=None, came_back=None, replay=None):
    """Generate (or reuse), register, screen and paste each group's whole-object repair.

    RE-089: ``reference`` is the image fixtures are pasted back from (the protected things' own source;
    default the current image), ``came_back(group, box, candidate) -> reason | None`` rejects an attempt
    that shows a removed object more than the current image does (read against the daylight photo), and
    ``replay`` is an earlier spotfix folder whose generations are reused (``replay_groups``).
    """
    started = time.monotonic()
    plan = load(plan_path)
    if plan['photo_sha256'] != sha(photo) or plan['reserved_sha256'] != sha(out / 'reserved.png'):
        raise StageError('spot plan or reserved mask checksum mismatch')
    base, current = image(photo), image(current_path)
    if base.shape != current.shape or (np.any(base != current, axis=2) & mask(out / 'reserved.png')).any():
        raise StageError('clear edited inside the reserved whole-object region; rerun clear')
    veto = load(review) if review else {}
    ranked = list(plan['groups'])
    replayed = replay_groups(plan, out, Path(replay)) if replay else None
    proposed = {}
    context = np.ones(base.shape[:2], bool)
    units = Units(base.shape[1])

    def one(group, number, launch):
        key = group['id']
        box = group['box']
        pad = max(36, round(.36 * max(box[2] - box[0], box[3] - box[1])))
        job = out / key / 'spot00'
        if not (job / 'replayed.json').exists():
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
                    guide[view][core & ~fixture] = np.array([127, 127, 127], np.uint8)   # fixtures are never greyed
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
            donor = src if reference is None else reference[at(box)]
            candidate = c.blend(c.blend(src, tile, alpha), donor, pasteback)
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
            if came_back is not None:
                worse = came_back(group, box, candidate)
                if worse:
                    report['accepted'] = False
                    report['rejected'].append(worse)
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
    if replayed is not None:
        info['replayed'] = replayed
    dump(out / 'spotfix.json', info)
    return info


def group_targets(run: Run, plan: dict) -> list[dict]:
    """Each spot group as one gate target: the masks stage's own pixels (body and shadow) of its objects."""
    from ..front import protect

    own = {row['id']: row for row in protect.item_targets(run) + protect.item_targets(run, road=True)}
    rows = []
    for g in plan['groups']:
        x, y, r, b = g['box']
        foot = np.zeros((b - y, r - x), bool)
        for item in g['items']:
            row = own.get(item['id'])
            if row is None:
                continue
            l, t, rr, bb = row['box']
            L, T, R, B = max(l, x), max(t, y), min(rr, r), min(bb, b)
            if L < R and T < B:
                foot[T - y:B - y, L - x:R - x] |= row['mask'][T - t:B - t, L - l:R - l]
        if foot.any():
            rows.append(dict(id=g['id'], box=(x, y, r, b), mask=foot, items=[i['id'] for i in g['items']]))
    return rows


def gate_stage(run: Run, out: Path, plan: dict, current_path: Path, info: dict) -> dict:
    """RE-089 rule 2 on spotfix: a group's repair stays only if it reduced what it was aimed at.

    The target is the group's objects' own mask pixels from the masks stage, read where they visibly show
    (Targets: owned pixels that differ from the pavement around them and still look like the photo),
    with protected pixels left out of both readings. A repair that damages protected pixels gives back
    only their own pixels.
    """
    from ..front import protect

    current = image(current_path)
    edited = image(out / 'spotfixed.png')
    protected, ref = protect.load_map(run)
    base = image(run.base)
    rows = group_targets(run, plan)
    targets = protect.Targets(base, rows, protected, run.s)
    aim = None
    gated, reverted, ledger = protect.gate('spotfix', current, edited, targets=targets, protected=protected, ref=ref,
                                           s=run.s, aimed=True, aim=aim, per_target=False)
    if reverted.any():
        write(out / 'spotfixed.png', gated)
        changed = np.any(gated != current, axis=2)
        write_mask(out / 'changed.png', changed)
        info['changed_pixels'] = int(changed.sum())
    info['gate'] = {k: v for k, v in protect.write_ledger(out, 'spotfix', ledger, reverted).items() if k != 'rows'}
    dump(out / 'spotfix.json', info)
    return info


def stage(run: Run):
    from ..front import protect

    out = run.dir('spotfix')
    gate_on, protect_on = protect.on(run, protect.GATE), protect.on(run, protect.PROTECT)
    for stale in ('gate.json', 'gate_rejected.png'):
        (out / stale).unlink(missing_ok=True)
    replay = run.options.get('spot_replay')
    if str(run.options.get('judge', '1')) == '0':
        if run.flag('skip_spotfix'):
            return dict(skipped='skip_spotfix=1')
        # The judge=0 route clears the whole lot first; spotfix then repairs what it left of removed
        # objects, from the masks stage's own items, on the cleared image.
        with (out / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            current = run.dir('clear') / 'cleared.png'
            if replay:          # an earlier run's generations are mapped onto this run's groups afresh
                import shutil
                for old in out.glob('G[0-9]*'):
                    shutil.rmtree(old)
            plan = leftovers(run, out)
            extra = {}
            if protect_on:
                # RE-089 rule 1: protected things are pasted back from their own source (the daylight photo
                # where nothing was removed, the cleared plate inside a removal), and an attempt that shows a
                # removed object more than the cleared lot does, read against the daylight photo, is rejected.
                protected, ref = protect.load_map(run)
                daylight, cleared = image(run.base), image(current)
                watch = protect.Targets(daylight, protect.item_targets(run), protected, run.s)
                least = protect.area_px(protect.VIS_MIN, run.s)

                def came_back(group, box, candidate):
                    ids = {i['id'] for i in group['items']}
                    trial = cleared.copy()
                    area = mask(out / group['id'] / 'region.png')
                    trial[at(box)][area] = candidate[area]
                    for row in watch.rows:
                        if row['id'] in ids:
                            was, now = watch.showing(row, cleared), watch.showing(row, trial)
                            if now - was > max(least, protect.WORSE * int(row['shows'].sum())):
                                return f"{row['id']}: shows more of the removed object than the cleared lot ({was} -> {now} px)"
                    return None
                extra = dict(reference=ref, came_back=came_back)
            info = execute(current, out / 'plan.json', out, current, lambda: run.left('generation'), run.log,
                           workers=int(run.options.get('spot_workers', 2)),
                           attempts=1 if run.flag('spot_first_only') else 2, review=run.reuse.get('spot_review'),
                           replay=replay, **extra)
            if gate_on:
                info = gate_stage(run, out, plan, current, info)
        return dict(route='leftovers', measured=len(plan['measured']), leftovers=sum(r['leftover'] for r in plan['measured']),
                    groups=len(info['groups']), passed=sum(bool(r['selected']) for r in info['groups']),
                    changed_pixels=info['changed_pixels'], **({'gate_put_back': info['gate']['pixels_put_back']} if gate_on else {}))
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = load(out / 'plan.json')
        evidence = run.reuse.get('spot_evidence')
        if plan['evidence_sha256'] != (sha(evidence) if evidence else None):
            raise StageError('spot evidence changed after clear; rerun clear with the same evidence')
        current = run.dir('clear') / 'cleared.png'
        extra = {}
        if protect_on:
            # RE-089 rule 1 on the scene-plan route: the protected map joins each group's fixtures and is
            # pasted back from its own source; the photo here is already the daylight photo.
            protected, ref = protect.load_map(run)
            if protected is None:
                raise StageError('the protected-things map is missing: rerun clear with protect_fixtures on')
            for g in plan['groups']:
                x0, y0, x1, y1 = g['box']
                region = mask(out / g['id'] / 'region.png')
                fixture = mask(out / g['id'] / 'fixture.png') | (protected[y0:y1, x0:x1] & region)
                write_mask(out / g['id'] / 'fixture.png', fixture)
            extra = dict(reference=ref)
        info = execute(run.base, out / 'plan.json', out, current,
                       lambda: run.left('generation'), run.log, workers=int(run.options.get('spot_workers', 2)),
                       attempts=1 if run.flag('spot_first_only') else 2, review=run.reuse.get('spot_review'), **extra)
        if gate_on:
            info = gate_stage(run, out, plan, current, info)
    return dict(groups=len(info['groups']), passed=sum(bool(r['selected']) for r in info['groups']), changed_pixels=info['changed_pixels'],
                **({'gate_put_back': info['gate']['pixels_put_back']} if gate_on else {}))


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
