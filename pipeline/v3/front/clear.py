"""Stages 5-6a: concrete-only clear, then real condition and ground features back.

Every image operation is an existing ``cleanslate`` tool (``prepare``, ``generate``,
``align``, ``merge_tiles``, ``Stack``, ``inward``, ``conditions``, ``condition_layers``,
``ground_features.component/presence/paste``). This module only supplies what Fraser's
recipe took from hand-made files: the edit region, the context shown to the model, a
tile layout chosen from the lot's shape and the photo's size, and a keep mask.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
from subprocess import TimeoutExpired

import cv2 as cv
import numpy as np

from pipeline.v3.cleanslate import concrete as c
from pipeline.v3.cleanslate.concrete import Stack, dilate, inward
from pipeline.v3.cleanslate.ground_features import component, paste, presence

from . import protect
from .common import Run, StageError, dump, image, load, mask, mask_sha, px, sha, write, write_mask
from .masks import pavement_residual

GENERATED_WIDTH = 1449  # what the built-in image tool returns, whatever the input size
GENERATOR_WOBBLE = 2.25  # landmark p90, in generated pixels, of a sound tile (accepted Fraser tiles: up to 1.45)
STILL_THERE = .4         # share of an object's own fine structure a plate keeps when the model drew it again (cleared: under .35)
SHADOW_LEFT = .25        # share of a removed thing's shadow a plate still shows dark when the model kept it


def regions(run: Run, late: bool = True) -> dict:
    """Edit region, model context and alignment landmarks from the automatic masks.

    ``late`` adds what the clear stage found the model took away along with a removed person or
    object (``04-clear/went_along.png``); the clear stage itself starts without it.
    """
    folder = run.dir('masks')
    s = run.s
    m = {k: mask(folder / f'{k}.png') for k in ('lot', 'grass', 'envelope', 'body', 'shadow', 'paint', 'concrete', 'building', 'street',
                                                'water', 'kept_objects')}
    lot, envelope = m['lot'], m['envelope']
    # Objects are all-or-nothing: every removed item is cleared whole, where it crosses the
    # outline and where it stands beside the lot (a person on the storefront walk).
    # The plate fades in over one feather from the edit edge, so the edit region reaches one
    # feather past every removed object: its rim is replaced at full strength at a curb or wall too.
    # An object that stays (a pedestrian on the public sidewalk who overlaps the lot in the picture)
    # stays whole: its pixels are neither edited nor shown to the model.
    guard = dilate(m['kept_objects'], px(4, s, 3))
    road = folder / 'road.png'      # vehicles on the public road: zone 2 removes them whole, so the clear leaves them whole
    if road.exists():
        guard |= dilate(mask(road), px(4, s, 3))
    planned = str(run.options.get('judge', '1')) != '0'
    reserved_path = run.dir('spotfix') / 'reserved.png'
    reserved = mask(reserved_path) if planned and reserved_path.exists() else np.zeros_like(guard)
    edge = px(c.PRESET['edge'], s, 2)
    if planned:
        guard |= mask(folder / 'scene_protect.png') | reserved
        envelope = (envelope | mask(folder / 'scene_surface.png')) & ~guard
        m['envelope'] = envelope
    core = (dilate(envelope, edge) | (lot if not planned else False)) & ~guard
    ring = (m['grass'] | m['concrete']) & dilate(lot, px(170, s, 24)) & ~m['building']
    # What stands behind a removed object has to be rebuilt, so the model sees a band of everything
    # next to the edit region, walls included, about one vehicle high (a preset in pixels would be
    # a sliver of a car on a small photo and a whole storefront on a large one).
    items = [i for i in load(folder / 'items.json') if i['decision'] == 'remove']
    heights = [i['box'][3] - i['box'][1] for i in items if i['kind'] == 'vehicle'] or [i['box'][3] - i['box'][1] for i in items]
    reach = max(px(40, s, 12), round(float(np.median(heights)))) if heights else px(40, s, 12)
    context = (core | ring | dilate(core, reach)) & ~guard
    fixed = context & ~core & ~dilate(envelope, px(6, s, 2))
    # A painted line the outline cut through goes whole: the piece past the lot's edge is edited too,
    # one feather wide. What the model is shown does not change with it.
    edit = core if planned else core | (dilate(m['paint'] & ~lot, edge) & context & ~m['building'])
    # Second choice of alignment landmarks for a tile with no border in view: pavement the
    # model was told to leave alone (outside every removal and paint mark).
    fixed_open = context & ~dilate(envelope, px(8, s, 3)) & ~dilate(m['paint'], px(4, s, 2))
    short = [min(i['box'][2] - i['box'][0], i['box'][3] - i['box'][1]) for i in items if i['kind'] == 'vehicle']
    areas = [i['body_px'] for i in items if i['kind'] == 'vehicle' and i.get('body_px')]
    along = run.dir('clear') / 'went_along.png'
    if late and along.exists():
        extra = mask(along)
        m['envelope'] = envelope | extra
        edit = edit | (dilate(extra, edge) & context & ~m['building'] & ~guard)
    m.update(edit=edit, context=context, fixed=fixed, fixed_open=fixed_open, object_reach_px=reach,
             all_paint=not (run.flag('legacy_paint') or not run.relative),
             object_short_px=float(np.median(short)) if short else 0.0,
             object_area_px=float(np.median(areas)) if areas else 0.0)
    return m


def plan_tiles(edit: np.ndarray, s: float, *, zoom: float = 1.0, max_tiles: int = 6, overlap: float = .25,
               generated: int = GENERATED_WIDTH) -> list[tuple[int, int, int, int]]:
    """Fewest 4:3 tiles that give ``zoom`` generated pixels per photo pixel, within ``max_tiles``."""
    if not edit.any():
        raise StageError('the outline has no lot pixels to clear')
    x, y, w, h = cv.boundingRect(edit.astype(np.uint8))
    pad = px(60, s, 16)
    x, y, r, b = x - pad, y - pad, x + w + pad, y + h + pad
    width, height = r - x, b - y

    def layout(columns: int, rows: int):
        tile_w = width / (columns - (columns - 1) * overlap)
        tile_h = height / (rows - (rows - 1) * overlap)
        boxes = []
        for j in range(rows):
            for i in range(columns):
                left, top = x + i * tile_w * (1 - overlap), y + j * tile_h * (1 - overlap)
                box = c.frame_43((round(left), round(top), round(left + tile_w), round(top + tile_h)))
                l, t, rr, bb = box
                if edit[max(0, t):bb, max(0, l):rr].sum() >= .01 * (rr - l) * (bb - t):
                    boxes.append(box)
        native = max(bx[2] - bx[0] for bx in boxes) if boxes else 0
        return boxes, (generated / native if native else 0)

    options = [layout(columns, rows) for columns in range(1, max_tiles + 1) for rows in range(1, max_tiles + 1)
               if columns * rows <= max_tiles]
    options = [o for o in options if o[0]]
    good = [o for o in options if o[1] >= zoom]
    boxes, _ = min(good, key=lambda o: (len(o[0]), -o[1])) if good else max(options, key=lambda o: (o[1], -len(o[0])))
    return boxes


def consensus_keep(base: np.ndarray, plate: np.ndarray, m: dict, s: float) -> tuple[np.ndarray, dict]:
    """Structure the photo and the cleared plate both show, outside every removal and paint mark.

    Nothing the model removed can come back through this mask: it only swaps the
    model's re-rendering of a surviving pole, wire, sign or base for the photo's pixels.
    """
    gray = lambda im: cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype(np.float32)
    sigma, window = max(1.5, 4 * s), 2 * px(8, s, 3) + 1
    high = lambda im: im - cv.GaussianBlur(im, (0, 0), sigma)
    a, b = high(gray(base)), high(gray(plate))
    mean = lambda v: cv.blur(v, (window, window))
    va, vb = np.maximum(mean(a * a) - mean(a) ** 2, 0), np.maximum(mean(b * b) - mean(b) ** 2, 0)
    ncc = (mean(a * b) - mean(a) * mean(b)) / np.sqrt(np.maximum(va * vb, 1e-3))
    open_ground = m['lot'] & ~dilate(m['envelope'], px(8, s, 3)) & ~dilate(m['paint'], px(4, s, 2))
    if open_ground.sum() < 200:
        return np.zeros(m['lot'].shape, bool), dict(note='no open pavement')
    level = float(np.median(np.abs(a)[open_ground]))
    strong = np.abs(a) > max(6.0, 4 * level)          # relative to this photo's own pavement grain
    agreed = strong & (ncc > .6) & m['edit'] & ~dilate(m['envelope'], px(6, s, 3)) & ~dilate(m['paint'], px(3, s, 1))
    count, labels, stats, _ = cv.connectedComponentsWithStats(dilate(agreed, 1).astype(np.uint8), 8)
    big = np.zeros(count, bool)
    big[1:] = stats[1:, cv.CC_STAT_AREA] >= max(12, round(160 * s * s))
    keep = big[labels] & m['edit']
    # Coloured things the photo and the plate both show (wheel stops, painted curbs): the model kept
    # them, so they come from the photo whole. Its redrawn edges sit a few pixels off, which the
    # fine-structure test above reads as disagreement. A painted line the model removed has no
    # colour left in the plate, so it stays removed.
    def colour(im):
        lab = cv.cvtColor(im, cv.COLOR_BGR2LAB).astype(np.float32)[..., 1:]
        return lab, np.hypot(lab[..., 0] - 128, lab[..., 1] - 128)
    (ab_photo, c_photo), (ab_plate, c_plate) = colour(base), colour(plate)
    tone = c_photo[open_ground]
    coloured = max(18.0, float(np.median(tone)) + 6 * 1.4826 * float(np.median(np.abs(tone - np.median(tone)))))
    clear_of_objects = m['edit'] & ~dilate(m['envelope'], px(6, s, 3))
    same = ((c_photo > coloured) & (c_plate > coloured / 2) & clear_of_objects
            & (np.hypot(*np.moveaxis(ab_photo - ab_plate, 2, 0)) < .5 * c_photo))
    reach = px(8, s, 3)
    whole = dilate(same, reach) & (c_photo > coloured) & clear_of_objects
    copy = dilate(whole, reach) & (c_plate > coloured / 2) & ~(c_photo > coloured) & clear_of_objects   # the plate's shifted copy
    count, labels, stats, _ = cv.connectedComponentsWithStats((whole | copy).astype(np.uint8), 8)
    big = np.zeros(count, bool)
    big[1:] = stats[1:, cv.CC_STAT_AREA] >= max(12, round(160 * s * s))
    # Paint the model left a trace of is still paint: a coloured piece that lies mostly inside the
    # paint mask is a line, not a fixture, and does not come back.
    not_paint = ~dilate(m['paint'], px(3, s, 1))
    painted = np.bincount(labels[~not_paint], minlength=count) > .5 * stats[:, cv.CC_STAT_AREA]
    big &= ~painted
    flat_paint = 0
    if m.get('all_paint'):
        # Paint is all-or-nothing: a coloured piece lying flat on the open lot, clear of the lot's edge, is
        # paint the mask missed (faded hatching, a symbol), not a fixture. A wheel stop or a bollard base
        # stands up and casts its own shadow; a painted curb lies at the lot's edge. Only those come back.
        from .masks import raised
        d_l, _, t_l, _, _ = pavement_residual(base, open_ground, s)
        interior = m['lot'] & ~dilate(~m['lot'], px(6, s, 3))
        rim = px(8, s, 3)
        for index in np.flatnonzero(big):
            x, y, w, h = (int(v) for v in stats[index, :4])
            pad = rim + 2
            l, t, r, b = max(0, x - pad), max(0, y - pad), min(base.shape[1], x + w + pad), min(base.shape[0], y + h + pad)
            part = labels[t:b, l:r] == index
            if interior[t:b, l:r][part].mean() < .9:
                continue
            up, _ = raised(d_l[t:b, l:r], t_l, part, rim, open_ground[t:b, l:r])
            if not up:
                big[index] = False
                flat_paint += 1
    fixtures = big[labels] & not_paint          # a line that touches a kept fixture (grass, a wheel stop) is still paint
    keep |= fixtures
    # Things that stand out from the pavement, smaller than a vehicle, that the photo and the plate
    # both show in the same place (a sign, a post, a curb end the outline cut through): the model
    # kept them, so the photo's own pixels are used, lettering included. The comparison is coarse
    # because the model redraws lettering; a broad painted symbol the model removed is not in the
    # plate and stays removed; nothing within a removed body's rim can come back.
    blur = max(1.0, 6 * s)
    coarse = lambda im: cv.GaussianBlur(cv.cvtColor(im, cv.COLOR_BGR2LAB).astype(np.float32), (0, 0), blur)
    lab_photo, lab_plate = coarse(base), coarse(plate)
    ground, far = open_ground.astype(np.float32), max(6.0, 45 * s)
    support = cv.GaussianBlur(ground, (0, 0), far)
    pavement = np.dstack([cv.GaussianBlur(lab_photo[..., i] * ground, (0, 0), far) / np.maximum(support, 1e-3) for i in range(3)])
    apart = lambda x, y: np.sqrt(((x - y) ** 2).sum(2))
    d_photo, d_plate = apart(lab_photo, pavement), apart(lab_plate, pavement)
    tone = d_photo[open_ground]
    stands_out = max(18.0, float(np.median(tone)) + 6 * 1.4826 * float(np.median(np.abs(tone - np.median(tone)))))
    known = m['edit'] & (support > .05)
    core = known & ~dilate(m['envelope'], px(6, s, 3))
    # A sign in front of a parked vehicle reaches into that vehicle's rim: there it may follow the
    # part of itself that stands clear, up to the vehicle's own outline and shadow.
    rim = known & ~dilate(m['envelope'], 1)      # nothing inside a removal envelope comes back (its rim is the object's own margin)
    both = (d_photo > stands_out) & (d_plate > .6 * d_photo) & (apart(lab_photo, lab_plate) < .35 * d_photo) & not_paint
    count, labels = cv.connectedComponents((both & rim).astype(np.uint8), connectivity=8)
    seeded = np.zeros(count, bool)
    seeded[np.unique(labels[both & core])] = True
    seeded[0] = False
    same = seeded[labels] & not_paint
    whole = dilate(same, reach) & (d_photo > stands_out) & rim & not_paint
    round_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    whole = (cv.morphologyEx(whole.astype(np.uint8), cv.MORPH_CLOSE, round_kernel) > 0) & rim
    count, labels, stats, _ = cv.connectedComponentsWithStats(whole.astype(np.uint8), 8)
    big = np.zeros(count, bool)
    area = stats[1:, cv.CC_STAT_AREA]
    big[1:] = (area >= max(12, round(160 * s * s))) & (area <= (m.get('object_area_px') or np.inf))
    standing = big[labels]
    keep |= standing
    return keep, dict(grain_level=round(level, 2), window=window, sigma=round(sigma, 2), pixels=int(keep.sum()),
                      coloured_over=round(coloured, 1), coloured_fixture_pixels=int(fixtures.sum()), flat_paint_dropped=flat_paint,
                      stands_out_over=round(stands_out, 1), standing_fixture_pixels=int(standing.sum()),
                      standing_fixtures=int(big.sum()))


def structure_kept(base: np.ndarray, plate: np.ndarray, edit: np.ndarray, pieces: list) -> float | None:
    """How much of an object's own fine structure the plate still shows inside its outline."""
    points = np.concatenate(pieces)
    l, t = max(0, int(points[:, 0].min()) - 8), max(0, int(points[:, 1].min()) - 8)
    cut = np.s_[t:int(points[:, 1].max()) + 9, l:int(points[:, 0].max()) + 9]
    body = np.zeros(base[cut].shape[:2], np.uint8)
    cv.fillPoly(body, [q - (l, t) for q in pieces], 1)
    body = (body > 0) & edit[cut]
    if body.sum() < 30:
        return None
    level = lambda im: cv.cvtColor(im[cut], cv.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    fine = lambda v: (v - cv.GaussianBlur(v, (0, 0), 2))[body]
    a, b = fine(level(base)), fine(level(plate))
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), .01))


def still_there(base: np.ndarray, plate: np.ndarray, m: dict, folder: Path) -> list[tuple[dict, float, list]]:
    """Removed objects the cleared plate still shows.

    A cleared object leaves pavement or wall, whose fine structure has nothing in common with
    the object's; one the model drew again keeps its outline and folds.
    """
    decisions = {i['id']: i for i in load(folder / 'items.json')}
    found = []
    listed = folder / 'objects.json'        # temporary objects the vision model listed (same row shape)
    for row in load(folder / 'detections.json')['detections'] + (load(listed)['detections'] if listed.exists() else []):
        item = decisions.get(row['id'])
        if not item or item['decision'] != 'remove':
            continue
        pieces = [np.asarray(q, np.int32).reshape(-1, 2) for q in (row['polygon'], *row.get('parts', []))]
        kept = structure_kept(base, plate, m['edit'], pieces)
        if kept is not None and kept >= STILL_THERE:
            found.append((item, kept, pieces))
    return sorted(found, key=lambda f: -f[1])


def shadow_kept(base: np.ndarray, plate: np.ndarray, shadow: np.ndarray, size: int) -> float | None:
    """How much of a removed thing's cast shadow the plate still shows.

    The measure is the masks stage's streak measure: how much darker a pixel is than every broad
    surface it touches, at the thing's own width. A shadow pixel is still there when the plate keeps
    at least half of the darkness the photo had. None when the photo's shadow does not register.
    """
    ys, xs = np.nonzero(shadow)
    if not ys.size:
        return None
    size = max(5, int(size)) | 1
    t, b, l, r = max(0, ys.min() - size), ys.max() + size + 1, max(0, xs.min() - size), xs.max() + size + 1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    def dark(picture: np.ndarray) -> np.ndarray:
        level = cv.GaussianBlur(cv.cvtColor(picture[t:b, l:r], cv.COLOR_BGR2LAB)[..., 0], (3, 3), 0)
        return cv.morphologyEx(level, cv.MORPH_BLACKHAT, kernel).astype(np.float32)[shadow[t:b, l:r]]
    was, now = dark(base), dark(plate)
    plain = was >= 7.0
    if plain.sum() < max(12, .25 * was.size):
        return None
    return float((now[plain] >= .5 * was[plain]).mean())


def shadows_left(base: np.ndarray, plate: np.ndarray, m: dict, folder: Path, s: float) -> list[tuple[dict, float, list, np.ndarray]]:
    """Removed people who are gone themselves but whose shadow the cleared plate still shows.

    The model can read a person's long shadow as some pole's and keep it, or draw a line in its place.
    Only people: beside a fallen cone the darkness rule took a sidewalk joint for its shadow, and the
    plate rightly still shows that.
    """
    path = folder / 'shadow_owner.png'
    if not path.exists():
        return []
    owner = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    listed = folder / 'objects.json'
    rows = {row['id']: row for row in load(folder / 'detections.json')['detections'] + (load(listed)['detections'] if listed.exists() else [])}
    found = []
    for item in load(folder / 'items.json'):
        row = rows.get(item['id'])
        if item['decision'] != 'remove' or item['kind'] != 'person' or row is None:
            continue
        shadow = (owner == item['id']) & m['edit']
        if shadow.sum() < max(12, round(160 * s * s)):
            continue
        x0, y0, x1, y1 = item['box']
        kept = shadow_kept(base, plate, shadow, min(x1 - x0, y1 - y0))
        if kept is not None and kept >= SHADOW_LEFT:
            pieces = [np.asarray(q, np.int32).reshape(-1, 2) for q in (row['polygon'], *row.get('parts', []))]
            found.append((item, kept, pieces, shadow))
    return sorted(found, key=lambda f: -f[1])


def second_look(run: Run, folder: Path, base: np.ndarray, plate: np.ndarray, covered: np.ndarray, m: dict,
                first_width: int, found: list) -> list[dict]:
    """One closer tile per object the first pass left standing, pasted over that object only.

    A person in a doorway is a dozen pixels wide in a whole-lot tile; in a tile a third as wide
    the model can see what it is asked to remove. ``plate`` is updated in place.

    An entry with a fourth part is a person whose shadow was left (``shadows_left``): the closer
    tile shows the photo again where they and their shadow are, so the model sees whose shadow it
    is, and the result is used when less of the shadow is left and the person has not come back.
    """
    s, shape = run.s, m['lot'].shape
    edge = px(c.PRESET['edge'], s, 2)
    limit = int(run.options.get('clear_second_looks', 3))
    shown = np.where((m['edit'] & covered)[..., None], plate, base)      # what the first pass left
    seen = ~dilate(m['kept_objects'], px(4, s, 3))
    healing = run.options.get('second_look_tool') == 'heal'
    if healing and found:
        from .tool_edits import heal, surface
        early = folder / 'second-look-toolbox'
        keep, _ = consensus_keep(base, plate, m, s)
        protect.build(run, preview=(early, base, shown, keep & covered))
        fixed_things = mask(early / 'protected.png')
        locked = fixed_things | dilate(m['paint'], px(3, s, 1)) | ~seen
        removals = protect.removed_area(run, m)
        targets = protect.item_targets(run)
    reports = []
    for item, kept, pieces, *rest in found:
        shadow = rest[0] if rest else None
        report = dict(id=item['id'], cls=item['cls'], box=item['box'], applied=False,
                      **({'structure_kept': round(kept, 3)} if shadow is None else {'shadow_kept': round(kept, 3)}))
        reports.append(report)
        if sum('job' in r or r.get('route') == 'heal' for r in reports) >= limit:
            report['skipped'] = 'second-look limit reached'
            continue
        body = np.zeros(shape, np.uint8)
        cv.fillPoly(body, pieces, 1)
        x0, y0, x1, y1 = item['box']
        size = min(x1 - x0, y1 - y0)
        if shadow is None:
            target, view = dilate(body > 0, px(4, s, 3) + edge) & m['edit'] & covered, shown
        else:
            target = dilate((body > 0) | shadow, max(px(4, s, 3) + edge, item.get('grow_px', 0) + 2)) & m['edit'] & covered
            view = np.where(target[..., None], base, shown)
        if healing:
            # The still-visible object under repair is the only removal footprint we may write.
            own = (body > 0) | (shadow if shadow is not None else False)
            other = np.zeros(shape, bool)
            gate_rows = []
            for row in targets:
                if row['id'] == item['id']:
                    gate_rows.append(row)
                else:
                    l, t, r, b = row['box']
                    other[t:b, l:r] |= row['mask']
            selection = target & ~locked & ~other & (~removals | own)
            ring = px(96, s, 24)
            report['route'] = 'gpt_fallback'
            try:
                donors, material = surface(m, selection, locked | removals | dilate(target, 2), ring)
                trial, count = heal(early / str(item['id']), plate, selection, donors, ring)
                after = structure_kept(base, trial, m['edit'], pieces)
                shadow_after = shadow_kept(base, trial, shadow, size) if shadow is not None else None
                improved = (after is not None and after < kept) if shadow is None else (
                    shadow_after is not None and shadow_after < kept and (after is None or after < STILL_THERE))
                report['heal_trial'] = dict(material=material, changed=count, structure_kept_after=after,
                                            shadow_kept_after=shadow_after)
                if not count or not improved:
                    raise ValueError('heal failed existing leftover check')
                if protect.on(run, protect.GATE):
                    _, reverted, rows = protect.gate('second look', plate, trial,
                        targets=protect.Targets(base, gate_rows, fixed_things, s),
                        protected=fixed_things, ref=base, s=s, aimed=True)
                    if reverted.any():
                        report['heal_trial']['gate'] = rows
                        raise ValueError('heal rejected by stage gate')
                plate[selection] = trial[selection]
                report.update(route='heal', applied=True)
                continue
            except (ValueError, RuntimeError, OSError, cv.error, TimeoutExpired) as error:
                report['heal_fallback'] = f'{type(error).__name__}: {error}'
        width = max(4 * max(x1 - x0, y1 - y0), first_width // 3)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        box = (cx - width // 2, cy - width * 3 // 8, cx + width // 2, cy + width * 3 // 8)
        job = _job(folder / 'generation', f"{'L' if shadow is None else 'S'}{item['id']}", view,
                   dict(context=seen, fixed=seen & ~dilate(target, px(6, s, 2))), box)
        frame = tuple(load(job / 'crop.json')['xyxy'])
        zoom = GENERATED_WIDTH / (frame[2] - frame[0])
        tolerance = max(1.5, 4 * s, GENERATOR_WOBBLE / zoom)
        report.update(job=job.name, tile=list(frame), zoom=round(zoom, 3), tolerance=round(tolerance, 3))
        if not (job / 'attempt1').exists():
            if run.reuse.get('plate') or run.left('generation') < 1:
                report['skipped'] = 'no generation available'
                continue
            run.log(f"clear: second look at {item['cls']} {item['id']}")
            c.generate(job, 'attempt1', prompt=c.PROMPT_GENERAL)
        receipt = job / 'attempt1' / 'receipt.json'
        if not receipt.exists() or not load(receipt)['accepted']:
            report['skipped'] = 'generation not accepted'
            continue
        fixed = mask(job / 'fixed.png')
        try:
            pixels, valid, fit = c.align(image(job / 'input.png'), fixed, image(job / 'attempt1' / 'raw.png'))
        except (ValueError, cv.error) as error:
            report['skipped'] = f'not aligned: {error}'
            continue
        report['p90'] = round(fit['p90'], 3)
        if fit['p90'] > tolerance:
            report['skipped'] = f"landmark p90 {fit['p90']:.2f} px over {tolerance:.2f}"
            continue
        write(job / 'attempt1' / 'aligned.png', pixels)
        l, t, r, b = max(0, frame[0]), max(0, frame[1]), min(shape[1], frame[2]), min(shape[0], frame[3])
        dst, src = np.s_[t:b, l:r], np.s_[t - frame[1]:b - frame[1], l - frame[0]:r - frame[0]]
        new = pixels[src].astype(np.float32)
        calm = fixed[src] & valid[src]         # surroundings the model was told to leave alone set the tone
        if calm.sum() >= 200:
            new += np.clip(np.median(shown[dst][calm].astype(np.float32) - new[calm], axis=0), -24, 24)
        alpha = (inward(target[dst] & valid[src], edge) / 255.0)[..., None]
        trial = plate.copy()
        trial[dst] = c.u8(trial[dst] * (1 - alpha) + new * alpha)
        after = structure_kept(base, trial, m['edit'], pieces)
        report['structure_kept_after'] = None if after is None else round(after, 3)
        if shadow is not None:
            left = shadow_kept(base, trial, shadow, size)
            report['shadow_kept_after'] = None if left is None else round(left, 3)
            if left is not None and left < kept and (after is None or after < STILL_THERE):
                plate[dst] = trial[dst]
                report['applied'] = True
        elif after is not None and after < kept:       # only a look that shows less of the object is used
            plate[dst] = trial[dst]
            report['applied'] = True
    return reports


def kept_fixtures(base: np.ndarray, m: dict, s: float) -> dict:
    """The photo's coloured fixtures a cleared tile has to show where they are (wheel stops, painted curbs, signs).

    Pieces of the photo, clear of every removal and paint mark, whose colour stands out from this
    photo's own pavement, from the smallest piece the keep rule uses up to the size of a vehicle
    (grass and painted walls are larger and are not counted).
    """
    lab = cv.cvtColor(base, cv.COLOR_BGR2LAB).astype(np.float32)[..., 1:]
    chroma = np.hypot(lab[..., 0] - 128, lab[..., 1] - 128)
    open_ground = m['lot'] & ~dilate(m['envelope'], px(8, s, 3)) & ~dilate(m['paint'], px(4, s, 2))
    if open_ground.sum() < 200:
        return {}
    tone = chroma[open_ground]
    coloured = max(18.0, float(np.median(tone)) + 6 * 1.4826 * float(np.median(np.abs(tone - np.median(tone)))))
    zone = m['context'] & ~dilate(m['envelope'], px(6, s, 3)) & ~dilate(m['paint'], px(3, s, 1)) & ~m['building']
    count, labels, stats, _ = cv.connectedComponentsWithStats(((chroma > coloured) & zone).astype(np.uint8), 8)
    area = stats[:, cv.CC_STAT_AREA]
    counted = (area >= max(12, round(160 * s * s))) & (area <= (m.get('object_area_px') or np.inf))
    counted[0] = False
    return dict(labels=np.where(counted[labels], labels, 0), ab=lab, chroma=chroma, coloured=coloured)


def fixtures_moved(fixtures: dict, frame: tuple, pixels: np.ndarray, valid: np.ndarray) -> dict:
    """How much of the kept fixtures inside a tile the aligned generation moved or dropped.

    A piece counts as in place when the generation shows a similar colour on at least half of it.
    """
    if not fixtures:
        return dict(pieces=0, moved=0, share=0.0)
    h, w = fixtures['labels'].shape
    l, t, r, b = max(0, frame[0]), max(0, frame[1]), min(w, frame[2]), min(h, frame[3])
    dst, src = np.s_[t:b, l:r], np.s_[t - frame[1]:b - frame[1], l - frame[0]:r - frame[0]]
    labels = np.where(valid[src], fixtures['labels'][dst], 0)
    lab = cv.cvtColor(pixels[src], cv.COLOR_BGR2LAB).astype(np.float32)[..., 1:]
    similar = ((np.hypot(lab[..., 0] - 128, lab[..., 1] - 128) > fixtures['coloured'] / 2)
               & (np.hypot(*np.moveaxis(fixtures['ab'][dst] - lab, 2, 0)) < .5 * fixtures['chroma'][dst]))
    size = np.bincount(labels.ravel())
    shown = np.bincount(labels.ravel(), weights=similar.ravel().astype(np.float64), minlength=len(size))
    pieces = np.nonzero(size)[0]
    pieces = pieces[pieces > 0]
    gone = pieces[shown[pieces] < .5 * size[pieces]]
    total = int(size[pieces].sum())
    return dict(pieces=len(pieces), moved=len(gone), share=round(float(size[gone].sum() / max(1, total)), 3))


def went_along(base: np.ndarray, plate: np.ndarray, covered: np.ndarray, m: dict, folder: Path, s: float) -> np.ndarray:
    """What the model took away together with a removed person: a cane, a bag, the rest of their shadow.

    A person's outline comes from a detector and their shadow from a darkness rule, so what they
    hold, or the far end of a long shadow, can lie outside the envelope and would stay behind as a
    fragment. Beside each removed person (no further than twice their longer side: a low sun throws
    a shadow twice as long as a person is tall) a pixel on the ground off the lot joins the removal
    when the photo differs there from the cleared plate by more than two and a half times the spread
    of that difference on ground nothing was asked to change (read around the person; over the
    whole picture when there is too little of it there), the photo is the one with something there
    (it is further from the typical colour of the ground around the person than the plate is: a
    mark the model added fails this), and it is connected to the person's envelope. A piece up to a
    quarter of the person is something they carry. A larger one, up to the person's own size, is
    accepted only as shadow: darker than that ground, and different from it in lightness at least
    twice as much as in colour. Only people: beside a removed drop box the model also took a wheel
    stop away, and that must never be accepted. Buildings are never included.
    """
    lab = lambda picture: cv.GaussianBlur(cv.cvtColor(picture, cv.COLOR_BGR2LAB), (3, 3), 0).astype(np.float32)
    photo, cleared = lab(base), lab(plate)
    apart = np.linalg.norm(photo - cleared, axis=2)
    still = m['context'] & covered & ~dilate(m['edit'], px(6, s, 3)) & ~m['building']
    found = np.zeros(covered.shape, bool)
    if still.sum() < 500:
        return found

    def limit(values: np.ndarray) -> float:
        return max(12.0, float(np.median(values) + 2.5 * 1.4826 * np.median(np.abs(values - np.median(values)))))
    everywhere = limit(apart[still])
    h, w = covered.shape
    ground = covered & m['context'] & ~m['building'] & ~dilate(m['kept_objects'], px(4, s, 3))
    for item in load(folder / 'items.json'):
        if item['decision'] != 'remove' or item['kind'] != 'person':
            continue
        x0, y0, x1, y1 = item['box']
        reach = 2 * max(x1 - x0, y1 - y0)
        cut_out = np.s_[max(0, y0 - reach):min(h, y1 + reach), max(0, x0 - reach):min(w, x1 + reach)]
        seed = m['envelope'][cut_out]
        cut = limit(apart[cut_out][still[cut_out]]) if still[cut_out].sum() >= 200 else everywhere
        open_ground = ground[cut_out] & ~m['lot'][cut_out] & ~dilate(seed, 2)
        if open_ground.sum() < 50:
            continue
        typical = np.median(photo[cut_out][open_ground], axis=0)
        there = np.linalg.norm(photo[cut_out] - typical, axis=2) > np.linalg.norm(cleared[cut_out] - typical, axis=2)
        candidate = (apart[cut_out] > cut) & there & ground[cut_out]
        count, labels = cv.connectedComponents((candidate | seed).astype(np.uint8), 8)
        # Off the lot only (the lot is cleared whole anyway), and from the envelope outward: the
        # feather band around an envelope is where such a fragment would show through.
        joined = candidate & np.isin(labels, np.unique(labels[seed])) & ~seed & ~m['lot'][cut_out]
        count, labels, stats, _ = cv.connectedComponentsWithStats(joined.astype(np.uint8), 8)
        accepted = np.zeros(count, bool)
        for index in range(1, count):
            area = stats[index, cv.CC_STAT_AREA]
            if area <= .25 * item['body_px']:
                accepted[index] = True
            elif area <= item['body_px']:
                off = typical - np.median(photo[cut_out][labels == index], axis=0)
                accepted[index] = off[0] > 0 and off[0] >= 2 * float(np.hypot(off[1], off[2]))
        found[cut_out] |= accepted[labels]
    return found


def _replay(job: Path, attempt: str, plate: Path) -> None:
    """Zero-budget replay: cut the tile from an existing registered plate (no generation)."""
    dest = job / attempt
    dest.mkdir()
    x, y, r, b = load(job / 'crop.json')['xyxy']
    tile = c.crop(image(plate), (x, y, r, b), c.PRESET['gray'])
    height = round(GENERATED_WIDTH * tile.shape[0] / tile.shape[1])
    write(dest / 'raw.png', cv.resize(tile, (GENERATED_WIDTH, height), interpolation=cv.INTER_AREA))
    dump(dest / 'request.json', dict(referenced_image_paths=[str(job / 'input.png')], replayed=str(plate)))
    dump(dest / 'receipt.json', dict(accepted=True, replayed=str(plate), calls=[]))


def _job(root: Path, key: str, base: np.ndarray, m: dict, box, prompt: str | None = None) -> Path:
    """The tile's job folder; a tile whose masked input or instruction changed gets a new versioned folder.

    ``prompt`` is the instruction a generation would be given (None for a replayed plate, where no
    instruction is used): a tile generated under other decision rules is not reused.
    """
    probe = root / '_probe'
    if probe.exists():
        shutil.rmtree(probe)
    c.prepare(base, m['context'], m['fixed'], box, probe)
    wanted = load(probe / 'crop.json')['input_sha256']
    rules = hashlib.sha256(prompt.encode()).hexdigest() if prompt else None
    if rules:
        (probe / 'prompt.sha256').write_text(rules)
    version = 1
    while True:
        job = root / (key if version == 1 else f'{key}.v{version}')
        if not job.exists():
            probe.rename(job)
            return job
        told = (job / 'prompt.sha256').read_text().strip() if (job / 'prompt.sha256').exists() else None
        if (job / 'crop.json').exists() and load(job / 'crop.json')['input_sha256'] == wanted and (rules is None or told == rules):
            shutil.rmtree(probe)
            return job
        version += 1


def landmarks(reference: np.ndarray, fixed: np.ndarray) -> int:
    """Keypoints ``concrete.align`` will find on the reference side (same detector, same scale)."""
    h, w = reference.shape[:2]
    sw = min(w, c.PRESET['feature_scale'])
    sh = round(h * sw / w)
    gray = cv.resize(cv.cvtColor(reference, cv.COLOR_BGR2GRAY), (sw, sh), interpolation=cv.INTER_AREA)
    small = cv.resize(fixed.astype(np.uint8), (sw, sh), interpolation=cv.INTER_NEAREST)
    if not small.any():
        return 0
    return len(cv.SIFT_create(nfeatures=8000, contrastThreshold=.012).detect(gray, small))


def _plan(run: Run, folder: Path, edit: np.ndarray, s: float) -> list[tuple[int, int, int, int]]:
    """Reuse the tile layout while it still fits the options and covers the edit region."""
    wanted = dict(zoom_target=float(run.options.get('clear_zoom', 1.0)), max_tiles=int(run.options.get('clear_max_tiles', 6)))
    path = folder / 'tiles.json'
    if path.exists() and not run.flag('clear_replan'):
        prior = load(path)
        boxes = [tuple(b) for b in prior['boxes']]
        inside = np.zeros(edit.shape, bool)
        for x, y, r, b in boxes:
            inside[max(0, y):b, max(0, x):r] = True
        if all(prior.get(k) == v for k, v in wanted.items()) and not (edit & ~inside).any():
            return boxes
    boxes = plan_tiles(edit, s, zoom=wanted['zoom_target'], max_tiles=wanted['max_tiles'])
    dump(path, dict(boxes=boxes, zoom=[round(GENERATED_WIDTH / (b[2] - b[0]), 3) for b in boxes], **wanted))
    return boxes


def scene_prompt(plan: dict, frame: tuple) -> str:
    x, y, r, b = frame
    targets = []
    for row in plan['findings']:
        l, t, a, z = row['box']
        if row['outcome'] == 'remove' and l < r and a > x and t < b and z > y:
            targets.append(f"- {row['what'][:180]} at [{max(0,l-x)}, {max(0,t-y)}, {min(r,a)-x}, {min(b,z)-y}]")
    return ('Retouch this daylight listing crop. The list below is the only approved removal list; '
            'coordinates are pixels relative to this crop. Remove each listed distraction and its own shadow only. '
            'Continue its immediate visible background faithfully, matching grain, color and lighting. Preserve '
            'all unlisted content, fixtures, signs and text, property wear, pavement paint and non-target shadows. '
            'Do not add or redraw features, change the framing, or alter the flat gray masked border.\n' + '\n'.join(targets))


def clear(run: Run) -> dict:
    folder = run.dir('clear')
    base = image(run.base)
    s = run.s
    plan = load(run.dir('masks') / 'scene_plan.json') if str(run.options.get('judge', '1')) != '0' else None
    if plan is not None:
        from ..slab.spotfix import prepare
        spot = prepare(run.base, run.dir('masks'), run.dir('spotfix'), run.reuse.get('spot_evidence'))
        held = {r['finding'] for r in plan['held']}
        held.update(i['judge_id'] for g in spot['groups'] for i in g['items'])
        plan['findings'] = [r for r in plan['findings'] if r['id'] not in held]
    m = regions(run, late=False)
    for name in ('edit', 'context', 'fixed'):
        write_mask(folder / f'{name}.png', m[name])
    if not m['edit'].any() and plan is not None:
        edge = px(c.PRESET['edge'], s, 2)
        for name in ('plate', 'plate_first_pass', 'cleared', 'cleared_only'):
            write(folder / f'{name}.png', base)
        for name in ('covered', 'keep', 'gaps', 'went_along'):
            write_mask(folder / f'{name}.png', m['edit'])
        report = dict(tiles=0, aligned=0, blocked=[], uncovered_edit_px=0,
                      changed_outside_edit=0, edge_feather_px=edge, edit_sha256=mask_sha(m['edit']))
        dump(folder / 'alignment.json', {})
        dump(folder / 'clear.json', report)
        return report
    boxes = _plan(run, folder, m['edit'], s)
    attempts = int(run.options.get('clear_attempts', 2))
    tiles, stats = [], {}
    # A generation that registers well can still have redrawn the wheel stops a stall further on. With
    # more than a tenth of the kept fixtures moved or gone the next attempt is tried; when every
    # attempt does it, the one that moved least is used (a replay has only the plate it was given).
    fixtures = kept_fixtures(base, m, s) if run.relative and not run.reuse.get('plate') else {}
    most_moved = float(run.options.get('clear_fixtures_moved', .1))
    for index, box in enumerate(boxes, 1):
        key = f'T{index}'
        prompt = scene_prompt(plan, c.frame_43(box)) if plan is not None else c.PROMPT_GENERAL
        job = _job(folder / 'generation', key, base, m, box, None if run.reuse.get('plate') else prompt)
        frame = tuple(load(job / 'crop.json')['xyxy'])
        reference = image(job / 'input.png')
        # Registration limit in photo pixels: the photo-relative preset, but never finer than the
        # generator's own grid allows (its output wobbles about two of its pixels, whatever the tile).
        zoom = GENERATED_WIDTH / (frame[2] - frame[0])
        tolerance = max(1.5, 4 * s, GENERATOR_WOBBLE / zoom)
        write_mask(job / 'fixed_open.png', c.crop(m['fixed_open'] & m['context'], frame))
        choices = [(name, mask(job / file)) for name, file in (('border', 'fixed.png'), ('open pavement', 'fixed_open.png'))]
        counts = {name: landmarks(reference, value) for name, value in choices}
        usable = [(name, value) for name, value in choices if counts[name] >= 12]
        if not usable:      # no generation can be registered here, so none is spent
            stats[key] = dict(blocked=[f'no alignment landmarks in this tile {counts}'], box=box, job=job.name)
            continue
        errors, spare = [], []
        for number in range(1, attempts + 1):
            attempt = f'attempt{number}'
            if not (job / attempt).exists():
                if run.reuse.get('plate'):
                    _replay(job, attempt, Path(run.reuse['plate']))
                elif run.left('generation') < 1:
                    errors.append('generation budget used')
                    break
                else:
                    run.log(f'clear: generating {key} {attempt}')
                    c.generate(job, attempt, prompt=prompt)
            receipt = job / attempt / 'receipt.json'
            if not receipt.exists() or not load(receipt)['accepted']:
                errors.append(f'{attempt}: generation not accepted')
                continue
            raw, problems = image(job / attempt / 'raw.png'), []
            for name, value in usable:
                try:
                    pixels, valid, fit = c.align(reference, value, raw)
                except (ValueError, cv.error) as error:
                    problems.append(f'{name}: {error}')
                    continue
                if fit['p90'] > tolerance:
                    problems.append(f"{name}: landmark p90 {fit['p90']:.2f} px over {tolerance:.2f}")
                    continue
                moved = fixtures_moved(fixtures, frame, pixels, valid)
                row = dict(fit, attempt=attempt, job=job.name, box=box, landmarks=name, landmark_keypoints=counts,
                           tolerance=round(tolerance, 3), zoom=round(zoom, 3), fixtures=moved)
                if moved['share'] > most_moved:
                    problems.append(f"{name}: {moved['moved']} of {moved['pieces']} kept fixtures moved or gone ({moved['share']:.0%} of their pixels)")
                    spare.append((moved['share'], row, pixels, valid))
                    break
                stats[key] = dict(row, rejected=errors + problems)
                tiles.append((frame, pixels, valid))
                write(job / attempt / 'aligned.png', pixels)
                break
            if key in stats:
                break
            errors.append(f'{attempt}: ' + '; '.join(problems))
        if key not in stats and spare:
            share, row, pixels, valid = min(spare, key=lambda option: option[0])
            stats[key] = dict(row, rejected=errors, note='every aligned attempt moved kept fixtures; the one that moved least is used')
            tiles.append((frame, pixels, valid))
            write(job / row['attempt'] / 'aligned.png', pixels)
        if key not in stats:
            stats[key] = dict(blocked=errors, box=box, job=job.name, landmark_keypoints=counts, tolerance=round(tolerance, 3))
    dump(folder / 'alignment.json', stats)
    blocked = [k for k, v in stats.items() if 'blocked' in v]
    if not tiles and not (plan is not None and run.flag('clear_allow_gaps')):
        raise StageError('no cleared tile aligned; see 04-clear/alignment.json')
    plate, covered, tone = c.merge_tiles(base.shape, tiles, m['edit'], feather=px(c.PRESET['seam_feather'], s, 24))
    gaps = m['edit'] & ~covered
    plate[~covered] = base[~covered]      # never extrapolate: uncovered pixels keep the daylight base
    write(folder / 'plate_first_pass.png', plate)
    left = still_there(base, plate, m, run.dir('masks'))
    if run.relative:
        left = left + shadows_left(base, plate, m, run.dir('masks'), s)
    looks = second_look(run, folder, base, plate, covered, m, boxes[0][2] - boxes[0][0], left)
    write(folder / 'plate.png', plate)
    write_mask(folder / 'gaps.png', gaps)
    write_mask(folder / 'covered.png', covered)
    along = went_along(base, plate, covered, m, run.dir('masks'), s) if run.relative else np.zeros(covered.shape, bool)
    write_mask(folder / 'went_along.png', along)
    m = regions(run)                        # the edit region and the envelope with what went along
    write_mask(folder / 'edit.png', m['edit'])
    keep, keep_stats = consensus_keep(base, plate, m, s)
    keep &= covered
    write_mask(folder / 'keep.png', keep)
    edge = px(c.PRESET['edge'], s, 2)
    stack = Stack(folder, base)
    stack.add('Cleared lot', plate, inward(m['edit'] & covered, edge))
    write(folder / 'cleared_only.png', stack.frame)
    stack.add('Keep - source-visible fixtures', base, keep.astype(np.uint8) * 255)
    write(folder / 'cleared.png', stack.frame)
    rules = {}
    if protect.on(run, protect.PROTECT) or protect.on(run, protect.GATE):
        # RE-089: the protected-things map, from the daylight photo (and the plate inside removals).
        rules['protected'] = protect.build(run)
    for stale in ('gate.json', 'gate_rejected.png'):
        (folder / stale).unlink(missing_ok=True)
    if protect.on(run, protect.GATE):
        # RE-089 rule 2: each area of the clear's change has to remove its target and spare protected things.
        protected, ref = protect.load_map(run)
        targets = protect.Targets(base, protect.item_targets(run), protected, s)
        _, reverted, thrown_rows = protect.gate('clear', base, stack.frame, targets=targets, protected=protected, ref=ref,
                                                s=s, aimed=True)
        if reverted.any():
            stack.add('Stage gate - clear changes thrown out', base, reverted.astype(np.uint8) * 255)
            write(folder / 'cleared.png', stack.frame)
        rules['gate'] = {k: v for k, v in protect.write_ledger(folder, 'clear', thrown_rows, reverted).items() if k != 'rows'}
    changed = np.any(base != stack.frame, axis=2)
    report = dict(tiles=len(boxes), aligned=len(tiles), blocked=blocked,
                  tone=tone, second_looks=looks, uncovered_edit_px=int(gaps.sum()), uncovered_fraction=round(float(gaps.sum() / max(1, m['edit'].sum())), 4),
                  edge_feather_px=edge, keep=keep_stats, edit_sha256=mask_sha(m['edit']), went_along_px=int(along.sum()),
                  seam_feather_px=px(c.PRESET['seam_feather'], s, 24), changed_outside_edit=int((changed & ~m['edit']).sum()),
                  layers=stack.layers, **rules)
    dump(folder / 'clear.json', report)
    if (blocked or report['uncovered_fraction'] > .005) and not run.flag('clear_allow_gaps'):
        raise StageError(f"clear left gaps: blocked tiles {blocked}, {report['uncovered_fraction']:.1%} of the edit region uncovered; "
                         'outputs are written. Fix the cause, or continue with --option clear_allow_gaps=1')
    return dict({k: report[k] for k in ('tiles', 'aligned', 'blocked', 'uncovered_edit_px', 'changed_outside_edit', 'edge_feather_px')},
                still_there=sum('structure_kept' in r for r in looks), shadows_left=sum('shadow_kept' in r for r in looks),
                second_looks_applied=sum(r['applied'] for r in looks))


FEATURE_BUSY = .3     # share of a cover's ring that may be marks or removals before it is not a fixture of open pavement
PAD_UNDER_REMOVAL = .1    # share of a pad a removed vehicle may cover and the rest still come back


def ring_busy(part: np.ndarray, busy: np.ndarray) -> float:
    """Share of the ring around a found feature (5 to 14 px out) that is marks, paint or removals."""
    ring = dilate(part, 14) & ~dilate(part, 5)
    return float(busy[ring].mean()) if ring.any() else 0.0


def pad_to_restore(wide: np.ndarray, part: np.ndarray, edit: np.ndarray, lot: np.ndarray, envelope: np.ndarray) -> np.ndarray | None:
    """The part of a missing pad (and its apron) to paste back: only what the clear edited.

    Pixels outside the edit still show the photo's own pad. Pixels a removed vehicle covered are not
    known and stay as cleared. When more than a tenth of the pad lay under removals it is left alone
    (None): the rest would be a guess at its shape.
    """
    if not part.any() or (part & envelope).sum() > PAD_UNDER_REMOVAL * part.sum():
        return None
    return wide & edit & lot & ~envelope


def withdraw(stack, there, saved: np.ndarray) -> None:
    """Take back the layer just added to ``stack``: its pixels inside ``there`` and its layer file."""
    layer = stack.layers.pop()
    stack.frame[there] = saved
    (stack.dest / layer['path']).unlink(missing_ok=True)


def pad_is_stain(row: dict, part: np.ndarray, reach: np.ndarray) -> bool:
    """A found pad darker than its pavement (``polarity`` below zero) that touches a removed object's
    shadow reach: the object's stain or shadow tail, like a dark patch there. A light pad is concrete."""
    return float(row.get('polarity', 1)) < 0 and bool(reach[part].any())


def pad_stands_up(base: np.ndarray, m: dict, s: float, box, part: np.ndarray) -> tuple[bool, dict]:
    """Whether a found pad stands up from the pavement (casts its own shadow) rather than lying flat in it.

    The same flat-or-raised reading the paint rule uses (``masks.raised``), over the open pavement
    right around the pad: away from removals and paint.
    """
    from .masks import pavement_residual, raised
    if 'stands_up' not in m:
        open_ground = m['lot'] & ~dilate(m['envelope'], px(8, s, 3)) & ~dilate(m['paint'], px(4, s, 2))
        d_l, _, t_l, _, _ = pavement_residual(base, open_ground, s)
        m['stands_up'] = (open_ground, d_l, t_l)
    open_ground, d_l, t_l = m['stands_up']
    rim = px(8, s, 3)
    l, t, r, b = box
    pad = rim + 2
    L, T = max(0, l - pad), max(0, t - pad)
    R, B = min(base.shape[1], r + pad), min(base.shape[0], b + pad)
    held = np.zeros((B - T, R - L), bool)
    held[t - T:b - T, l - L:r - L] = part
    return raised(d_l[T:B, L:R], t_l, held, rim, open_ground[T:B, L:R])


def border_lines(base: np.ndarray, paint: np.ndarray, edit: np.ndarray, envelope: np.ndarray, line: float) -> np.ndarray:
    """Painted lines the lot's outline runs along: their pieces inside the edit come back from the photo.

    Paint is all-or-nothing. Where the outline runs along a painted line, the line's larger part lies
    outside the edit and stays as photographed, so wiping the pieces inside would cut gaps into it. A
    paint piece lying (four fifths or more) within a line's width of the outline is such a line's inside
    part when its own colour continues just past the outline over at least as many pixels as the piece
    has; it comes back with the line-coloured pixels beside it in that band. A stall line that ends at
    the outline runs across the band, so most of it lies further in and stays wiped. Nothing within a
    removed object's envelope comes back. ``line`` is the lot's measured paint half width.
    """
    band = 2 * int(np.ceil(line)) + 2
    outside = ~edit
    near_in = edit & dilate(outside, band)
    near_out = outside & dilate(edit, band)
    lab = cv.cvtColor(base, cv.COLOR_BGR2LAB).astype(np.float32)
    back = np.zeros(edit.shape, bool)
    h, w = edit.shape
    count, labels, stats, _ = cv.connectedComponentsWithStats((paint & edit).astype(np.uint8), 8)
    for i in range(1, count):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < 4:
            continue
        pad = max(bw, bh) + 2 * band
        l, t, r, b = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
        piece = labels[t:b, l:r] == i
        if near_in[t:b, l:r][piece].mean() < .8:
            continue
        window = lab[t:b, l:r]
        colour = np.median(window[piece], axis=0)
        ground = edit[t:b, l:r] & ~paint[t:b, l:r] & ~envelope[t:b, l:r]
        if ground.sum() < 20:
            continue
        contrast = float(np.linalg.norm(colour - np.median(window[ground], axis=0)))
        if contrast < 15:
            continue
        like = np.linalg.norm(window - colour, axis=2) < .5 * contrast
        if (like & near_out[t:b, l:r]).sum() < area:
            continue
        back[t:b, l:r] |= piece | (like & near_in[t:b, l:r] & dilate(piece, band))
    return back & edit & ~dilate(envelope, 2)


def condition(run: Run) -> dict:
    """Real cracks, joints, patches and stains back; ground features replayed; keep on top."""
    source, folder = run.dir('clear'), run.dir('condition')
    base, plate = image(run.base), image(source / 'plate.png')
    s = run.s
    m = regions(run)
    keep = mask(source / 'keep.png')
    report = load(source / 'clear.json')
    if report.get('edit_sha256') != mask_sha(m['edit']):
        raise StageError('the masks changed after the clear stage ran; rerun clear first')
    covered = mask(source / 'covered.png')
    edit = m['edit'] & covered
    if (folder / 'layers').exists():
        shutil.rmtree(folder / 'layers')
    stack = Stack(folder, base)
    stack.add('Cleared lot', plate, inward(edit, report['edge_feather_px']))
    gate_on, protect_on = protect.on(run, protect.GATE), protect.on(run, protect.PROTECT)
    thrown = source / 'gate_rejected.png'
    if gate_on and thrown.exists():         # RE-089: what the clear's own gate threw out stays thrown out
        stack.add('Stage gate - clear changes thrown out', base, mask(thrown).astype(np.uint8) * 255)
    x, y, w, h = cv.boundingRect(m['lot'].astype(np.uint8))
    sl = np.s_[y:y + h, x:x + w]
    # Pavement right beside a removed object still carries its contact shadow, which reads as a
    # crack or stain. The margin follows the objects' own size: a fixed count is a hair on a small photo.
    margin = max(px(5, s, 2), round(.25 * m['object_short_px'])) if run.relative else px(5, s, 2)
    clean = m['lot'] & edit & ~dilate(m['envelope'], margin) & ~dilate(keep, px(5, s, 2))
    open_area = clean & ~dilate(m['paint'], px(3, s, 1))
    lighter = run.dir('masks') / 'lighter.png'
    lighter_px = mask(lighter) if run.relative and lighter.exists() else np.zeros(m['lot'].shape, bool)
    if run.relative and lighter.exists():   # faded paint and litter are lighter than their pavement; condition is darker
        open_area &= ~lighter_px
    elements = c.conditions(base[sl], open_area[sl], m['water'][sl])
    traces = shadow_tails = 0
    if run.relative:
        # A dark edge that runs along a painted line is the line's own trace (its dirt edge, its
        # shadow side), not pavement condition: a mark lying mostly within a line's width of paint goes.
        measured = load(run.dir('masks') / 'masks.json').get('paint', {}).get('line_half_width', 1.0)
        line = max(measured.values()) if isinstance(measured, dict) else float(measured)
        beside = dilate(m['paint'], 2 * int(np.ceil(line)) + 2)[sl]
        real = [e for e in elements if not e[2].any() or beside[e[1][1]:e[1][3], e[1][0]:e[1][2]][e[2]].mean() <= .5]
        traces, elements = len(elements) - len(real), real
        # A removed object's shadow reaches past what was traced at a low sun, as far as half its short
        # side: a dark patch or stain touching that reach is the shadow's tail, not pavement condition,
        # and so is a "crack" there broader than a crack is (a tail is long and dark too). Thin cracks
        # and joints keep the narrower margin above.
        if m['object_short_px']:
            reach = dilate(m['envelope'], max(margin, round(.5 * m['object_short_px'])))[sl]
            thick = px(6, s, 2)

            def tail(e) -> bool:
                if not e[2].any() or not reach[e[1][1]:e[1][3], e[1][0]:e[1][2]][e[2]].any():
                    return False
                if e[0] in ('patches', 'stains'):
                    return True
                return float(cv.distanceTransform(e[2].astype(np.uint8), cv.DIST_L2, 3).max()) > thick

            kept = [e for e in elements if e[0] == 'puddles' or not tail(e)]
            shadow_tails, elements = len(elements) - len(kept), kept
    layers = c.condition_layers(base[sl], plate[sl], open_area[sl], elements)
    counts = {}
    for kind in c.TYPES:
        stack.add(kind.title(), *layers[kind], origin=(x, y))
        counts[kind] = sum(1 for e in elements if e[0] == kind)
    rows = load(run.dir('masks') / 'features.json')
    (folder / 'feature_masks').mkdir(exist_ok=True)
    for row in rows:
        box, part = component(base, row)
        l, t, r, b = box
        cut = np.s_[t:b, l:r]
        ring = dilate(part, 14) & ~dilate(part, 5) & ~m['paint'][cut]
        before = presence(base[cut], stack.frame[cut], part, ring)
        row.update(mask_box=list(box), component_pixels=int(part.sum()), present_cleared=before, restored=False)
        write_mask(folder / 'feature_masks' / f"{row['id']}.png", part)
        # A cover or a drain is permanent: it comes back as photographed, rim and all, whether the
        # model drew something there or not. Its apron is its own length, faded out over the outer quarter.
        whole = run.relative and row['type'] != 'concrete_pad'
        if whole and part.any():
            # A cover or a drain is a fixture of open pavement. One found among lighter marks, paint or
            # removed things (a dark gap between a cart corral's rails) is not one: pasting it "rim and
            # all" would bring those back as a see-through box.
            busy = ring_busy(part, lighter_px[cut] | m['paint'][cut] | m['envelope'][cut])
            if busy > FEATURE_BUSY:
                row.update(present_new=before, verified=False, skipped=f'not on open pavement ({busy:.0%} of its ring is marks or removals)')
                continue
        if run.relative and row['type'] == 'concrete_pad' and part.any() and not before['present']:
            # A "pad" darker than its pavement that reaches into a removed object's shadow reach is that
            # object's stain or shadow tail (the same reach the condition elements use), not a pad.
            if m['object_short_px'] and 'tail_reach' not in m:
                m['tail_reach'] = dilate(m['envelope'], max(margin, round(.5 * m['object_short_px'])))
            if m['object_short_px'] and pad_is_stain(row, part, m['tail_reach'][cut]):
                row.update(present_new=before, verified=False,
                           skipped="dark and inside a removed object's shadow reach: its stain, not a pad")
                continue
            # Pads stay because they lie flat in the pavement. A "pad" that stands up casts its own
            # shadow (a cart corral's roof seen from above): it is a structure, not a pad, and the
            # clear's decision on it holds.
            up, measures = pad_stands_up(base, m, s, box, part)
            if up:
                row.update(present_new=before, verified=False, raised=measures,
                           skipped='stands up (casts its own shadow): a structure, not a flat pad')
                continue
        if part.any() and (whole or not before['present']):
            wide, held, at, there = part, part, (l, t), cut
            if run.relative:    # a missing pad comes back with an apron half its own length, where the pavement is open
                ys, xs = np.nonzero(part)
                length = int(max(np.ptp(xs), np.ptp(ys))) + 1
                reach = max(1, round((1.0 if whole else .5) * length))
                if row['type'] == 'concrete_pad':
                    # Pads stay. The apron and the ring the paste reads around it need room past the
                    # pad's own window; a pad the outline cuts or a vehicle's edge touches is still whole
                    # in the photo outside the edit, so only its edited part comes back.
                    H, W = base.shape[:2]
                    L, T = max(0, l - reach - 16), max(0, t - reach - 16)
                    Rr, B = min(W, r + reach + 16), min(H, b + reach + 16)
                    held = np.zeros((B - T, Rr - L), bool)
                    held[t - T:b - T, l - L:r - L] = part
                    at, there = (L, T), np.s_[T:B, L:Rr]
                apron = dilate(held, reach)
                wide = held | (apron & m['lot'][there] & ~m['envelope'][there] & ~m['paint'][there] & ~lighter_px[there])
                if row['type'] == 'concrete_pad':
                    # The pad comes back alone: the pavement around it may still carry the lot's old paint
                    # (a hatch round the pad), which the paint rule wipes.
                    trimmed = pad_to_restore(held, held, edit[there], m['lot'][there], m['envelope'][there])
                    wide = wide if trimmed is None else trimmed
            pasted = paste(base[there], stack.frame[there], wide, m['lot'][there], m['envelope'][there], m['paint'][there],
                           pad=row['type'] == 'concrete_pad')
            if pasted:
                rgb, alpha, gain = pasted
                if whole:
                    depth = cv.distanceTransform(wide.astype(np.uint8), cv.DIST_L2, 3)
                    soft = np.clip(depth / max(2.0, .25 * length), 0, 1)
                    soft[held] = 1
                    alpha = np.minimum(alpha, np.uint8(soft * 255))
                if str(run.options.get('judge', '1')) != '0':
                    alpha = np.where(edit[there], alpha, 0).astype(np.uint8)
                saved = stack.frame[there].copy()
                stack.add(f"{row['id']} {row['type']}", rgb, alpha, origin=at)
                row.update(restored=True, gain=gain)
                after = presence(base[cut], stack.frame[cut], part, ring)
                if run.relative and after['correlation'] is not None and not after['present']:
                    # A restore has to restore: a paste after which the feature measurably still is not there (a
                    # "fixture" found inside a stain, a cover the paste could not match) only adds a pasted block.
                    withdraw(stack, there, saved)
                    row.update(restored=False, gain=None, withdrawn=f"the paste did not bring it back ({after})")
        row['present_new'] = presence(base[cut], stack.frame[cut], part, ring)
        # No hand review: a proposal counts as a feature when the source shows it and the result keeps it.
        row['verified'] = bool(part.any() and row['present_new']['present'])
    dump(folder / 'features.json', rows)
    border = np.zeros(base.shape[:2], bool)
    if run.relative and m.get('all_paint'):
        border = border_lines(base, m['paint'], edit, m['envelope'], line)
        if border.any():
            soft = np.maximum(cv.GaussianBlur(border.astype(np.float32), (0, 0), 1.0), border.astype(np.float32))
            soft[~edit] = 0
            stack.add('Border lines - the outline runs along them', base, np.uint8(np.clip(soft, 0, 1) * 255))
    stack.add('Keep - source-visible fixtures', base, keep.astype(np.uint8) * 255)
    spot_edit = np.zeros(base.shape[:2], bool)
    spot = run.dir('spotfix')
    if (spot / 'plan.json').exists():
        if load(spot / 'plan.json')['groups']:
            if not run.done('spotfix') or load(spot / 'spotfix.json')['current_sha256'] != sha(source / 'cleared.png'):
                raise StageError('run spotfix on the current clear before condition')
            spot_edit = mask(spot / 'changed.png')
            stack.add('Whole-object spot repairs', image(spot / 'spotfixed.png'), spot_edit.astype(np.uint8) * 255)
    rules = {}
    for stale in ('gate.json', 'gate_rejected.png'):
        (folder / stale).unlink(missing_ok=True)
    if gate_on or protect_on:
        protected, ref = protect.load_map(run)
        if protected is None:              # a clear that had nothing to edit wrote no map
            protect.build(run)
            protected, ref = protect.load_map(run)
    if gate_on:
        # RE-089 rule 2: the condition stage's own layers (condition, features, border lines) against
        # what it started from, the cleared lot with the spot repairs.
        previous = image(source / 'cleared.png')
        if spot_edit.any():
            previous[spot_edit] = image(spot / 'spotfixed.png')[spot_edit]
        targets = protect.Targets(base, protect.item_targets(run), protected, s)
        _, reverted, thrown_rows = protect.gate('condition', previous, stack.frame, targets=targets, protected=protected,
                                                ref=ref, s=s, aimed=False)
        if reverted.any():
            stack.add('Stage gate - condition changes thrown out', previous, reverted.astype(np.uint8) * 255)
        rules['gate'] = {k: v for k, v in protect.write_ledger(folder, 'condition', thrown_rows, reverted).items() if k != 'rows'}
    if protect_on:
        # RE-089 rule 1: permanent things go on top last, from the best earlier stage that had them whole.
        stack.add('Protected - permanent things', ref, protected.astype(np.uint8) * 255)
        rules['protected_layer_px'] = int(protected.sum())
    if run.options.get('fixture_restore') == 'toolbox':
        from .tool_edits import restore
        if not (gate_on or protect_on):
            protect.build(run)
            protected, _ = protect.load_map(run)
        rules['fixture_restore'] = restore(run, folder, stack, base, protected, protect.removed_area(run, m),
                                           dilate(m['paint'], px(3, s, 1)))
    write(folder / 'master.png', stack.frame)
    changed = np.any(base != stack.frame, axis=2)
    colours = dict(cracks=(230, 80, 230), joints=(255, 220, 35), patches=(35, 35, 250), stains=(20, 165, 255), puddles=(255, 125, 20))
    view = base.copy()
    for kind, (px0, py0, px1, py1), part, _ in elements:
        if kind in colours:
            region = view[y + py0:y + py1, x + px0:x + px1]
            region[part] = (region[part] * .4 + np.asarray(colours[kind]) * .6).astype(np.uint8)
    write(folder / 'conditions_overlay.png', view)
    result = dict(elements=counts, paint_traces_dropped=traces, shadow_tails_dropped=shadow_tails, object_margin_px=margin, features=len(rows), features_restored=sum(r['restored'] for r in rows),
                  features_not_on_open_pavement=sum(r.get('skipped', '').startswith('not on open') for r in rows),
                  pads_standing_up=sum(r.get('skipped', '').startswith('stands up') for r in rows),
                  pads_that_are_stains=sum(r.get('skipped', '').startswith('dark and inside') for r in rows),
                  features_withdrawn=sum('withdrawn' in r for r in rows), border_line_px=int(border.sum()),
                  features_present=sum(r['verified'] for r in rows), changed_outside_edit=int((changed & ~(m['edit'] | spot_edit)).sum()),
                  keep_px=int(keep.sum()), layers=stack.layers, **rules)
    dump(folder / 'condition.json', result)
    return {k: v for k, v in result.items() if k != 'layers'}
