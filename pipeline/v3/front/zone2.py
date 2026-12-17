"""Bounded three-zone cleanup experiment on a frozen front-half run.

Prepare the evidence, run one add-only judge, and trial individual edits. Target
geometry and observed QA decisions are run data, never property-specific code.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from .common import dump, image, inside_repo, load, mask, sha, write
from .masks import CLASSES, class_maps, ellipse, outlines
from ..cleanslate import concrete
from ..judge.codex import Codex
from ..slab import clear, common as c, plan, spotfix

ZONE_COLORS = np.array([(0, 0, 0), (40, 180, 245), (85, 220, 70), (180, 85, 180)], np.uint8)
FINDER_COLORS = {'a': '#54cbff', 'b': '#ffb845', 'c': '#ff72cb'}


def jpg(path: Path, bgr: np.ndarray) -> None:
    Image.fromarray(cv.cvtColor(bgr, cv.COLOR_BGR2RGB)).save(path, quality=96, subsampling=0)


def overlay(source: np.ndarray, zones: np.ndarray, path: Path) -> None:
    tint = np.rint(.67 * source + .33 * ZONE_COLORS[zones]).astype(np.uint8)
    im = Image.fromarray(tint[:, :, ::-1])
    draw = ImageDraw.Draw(im)
    labels = ['1  Frozen lot', '2  Cleanup', '3  Hands off']
    for i, label in enumerate(labels, 1):
        x = (i - 1) * 112
        draw.rectangle((x, 0, x + 111, 18), fill='#1c1c1c')
        draw.rectangle((x + 4, 5, x + 13, 13), fill=tuple(int(k) for k in ZONE_COLORS[i, ::-1]))
        draw.text((x + 18, 3), label, fill='white')
    im.save(path, quality=96, subsampling=0)


def components(m: np.ndarray):
    n, labels, stats, _ = cv.connectedComponentsWithStats(m.astype(np.uint8), 8)
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        yield (x, y, x + w, y + h), area, labels[y:y+h, x:x+w] == i


def contours(m: np.ndarray, origin=(0, 0)) -> list:
    parts, _ = cv.findContours(m.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    return [(p.reshape(-1, 2) + origin).tolist() for p in parts]


def prepare(a) -> None:
    run = a.run.resolve() if a.run else a.baseline.resolve() / 'run'
    original = a.original.resolve(strict=True)
    daylight_file = run / '01-daylight/daylight.png'
    master_file = run / '05-condition/master.png'
    day, frozen = image(daylight_file), image(master_file)
    x, y, r, b = a.box
    h, w = day.shape[:2]
    if not (day.shape == frozen.shape and 0 <= x < r <= w and 0 <= y < b <= h):
        raise ValueError('Crop is outside the registered source frame')
    view = c.sl(a.box)
    outline = run / '02-outline'
    lot_file = next(p for p in (outline/'sector-judge/lot.png', outline/'lot.png') if p.is_file())
    color_file = next(p for p in (outline/'corrected-map.png', outline/'raw-color-map.png') if p.is_file())
    traced_lot = mask(lot_file)
    settled_file = run/'03-masks/lot.png'
    lot = mask(settled_file)
    classes = class_maps(color_file, (h, w))
    # The class map can label the roof of a passing car/building in projection.
    # Assign an isolated detector body to its surrounding road only if both the
    # depth/footprint and its outer ring support street, never override the lot.
    street, concrete, grass = map(CLASSES.index, ('street', 'concrete', 'grass'))
    settled = load(run/'03-masks/masks.json')
    for island in settled.get('vehicle_islands_dropped', []):
        region = c.sl(island['box'])
        classes[region][traced_lot[region] & ~lot[region]] = CLASSES.index(island['ground'])
    de_file = run/'03-masks/detections.json'
    de = load(de_file)
    if de['image_sha256'] != sha(daylight_file):
        raise ValueError('Detector cache is not bound to frozen daylight')
    classes = classes[view].copy()
    lot = lot[view]
    detected, blocked = [], np.zeros(lot.shape, bool)
    for i, row in enumerate(de['detections']):
        l, t, rr, bb = row['box']
        if min(r, rr) <= max(x, l) or min(b, bb) <= max(y, t):
            continue
        p = [part - [x, y] for part in outlines(row)]
        body = np.zeros(lot.shape, np.uint8)
        cv.fillPoly(body, [v.astype(np.int32) for v in p], 1)
        body = body > 0
        if not body.any():
            continue
        ring = c.dilate(body, 7) & ~body & ~lot
        if ring.any() and ((classes == street) & ring).sum() > .77 * ring.sum():
            classes[body & ~lot] = street
        blocked |= c.dilate(body, 3)
        detected.append(dict(id=f'A{i+1:02d}', finder='a', kind=row['cls'],
                             box=[l-x, t-y, rr-x, bb-y], polygons=[v.tolist() for v in p]))

    ground = np.isin(classes, (concrete, street))
    grass_edge = (classes == grass) & c.dilate(ground | lot, 18)
    zones = np.where(lot, 1, np.where(ground | grass_edge, 2, 3)).astype(np.uint8)
    # Vehicles on the public road: the front left each one whole (body, rim and shadow, 03-masks/road.png)
    # for this zone to remove. That area is editable here wherever it lies in the picture, lot included.
    road_rows = road_targets(run, (x, y, r, b), zones.shape)
    for row in road_rows:
        zones[raster(row['polygons'], zones.shape)] = 2
    # Ground color/surface arrays are saved losslessly for applying exact clips.
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    write(out/'zones.png', zones)
    write(out/'surfaces.png', classes)
    jpg(out/'source.jpg', day[view])
    jpg(out/'reference.jpg', frozen[view])
    overlay(frozen[view], zones, out/'zones.jpg')
    overlay(day[view], zones, out/'source-zones.jpg')

    changed = np.any(cv.absdiff(day[view], frozen[view]) > 12, axis=2)
    for row in detected:
        body = raster(row['polygons'], zones.shape)
        row['zone_pixels'] = [int((body & (zones == i)).sum()) for i in range(1, 4)]
        row['baseline_change_share'] = float(changed[body].mean())
    dump(out/'detector.json', detected)
    dump(out/'road-targets.json', road_rows)
    # Surface branch: the RE-071/plan close-minus-source test picks trace pixels,
    # while small compact light/chroma residuals pick debris against local material.
    # Discard long narrow straight structures instead of flattening joints/curbs.
    anomalies = surface_find(frozen[view], classes, (zones == 2) & ~blocked)
    dump(out/'anomaly.json', anomalies)
    # Native crops remain readable and avoid unbounded image height on large photos.
    surface_cards(frozen[view], anomalies, out/'surface-cards')
    dump(out/'inputs.json', dict(box=a.box, master=str(master_file), master_sha256=sha(master_file),
         original_sha256=sha(original), daylight=str(daylight_file), daylight_sha256=sha(daylight_file),
         outline=str(lot_file), outline_sha256=sha(lot_file), settled_lot=str(settled_file),
         settled_lot_sha256=sha(settled_file), color_map=str(color_file), color_map_sha256=sha(color_file),
         detections_sha256=sha(de_file), zone_population=[int((zones == i).sum()) for i in (1, 2, 3)]))


def road_targets(run: Path, box: tuple, shape: tuple) -> list:
    """One zone-2 target per connected area of road vehicles the masks stage marked for removal.

    Each target is the vehicle's body with its rim and shadow (``03-masks/road.png``) inside the
    crop; vehicles whose areas touch are one target, so their edits never overlap.
    """
    path = run / '03-masks/road.png'
    if not path.is_file():
        return []
    items = {i['id']: i for i in load(run / '03-masks/items.json') if i.get('route') == 'road'}
    if not items:
        return []
    x, y, r, b = box
    area = mask(path)[y:b, x:r]
    count, labels, stats, _ = cv.connectedComponentsWithStats(area.astype(np.uint8), 8)
    rows = []
    for index in range(1, count):
        part = labels == index
        members = [i for i in items.values()
                   if part[max(0, i['box'][1] - y):max(0, i['box'][3] - y), max(0, i['box'][0] - x):max(0, i['box'][2] - x)].any()]
        if not members:
            continue
        l, t, w, h = (int(v) for v in stats[index, :4])
        polygons = [q.reshape(-1, 2).tolist() for q in cv.findContours(part.astype(np.uint8), cv.RETR_EXTERNAL,
                                                                        cv.CHAIN_APPROX_NONE)[0] if len(q) >= 3]
        rows.append(dict(id=f'R{len(rows) + 1:02d}', finder='masks', kind='vehicle', route='road',
                         items=[m['id'] for m in members], classes=sorted({m['cls'] for m in members}),
                         box=[l, t, l + w, t + h], polygons=polygons, pad=0))
    return rows


ROAD = ('At 100% and 200%, assess removal of a vehicle from the public road. Original left, trial right. '
        'Accept only complete removal (no body, wheels, ghost or dark shadow left) with natural road texture, '
        'and the road edge, curb, lane paint and any other vehicles or fixtures kept as photographed. Reject any '
        'clearly worse crop. JSON only {"accept":true/false,"reason":"visible evidence"}.')


def roads(a) -> None:
    """Remove every road vehicle target: spot trials, the numeric screen, then the vision review.

    Attempt 1 uses the translucent target highlight and attempt 2 the opaque silhouette; a trial
    is accepted only when the numeric screen passes and the vision review accepts it. Decisions
    are written for ``render``; a vehicle with no accepted trial is held and says why.
    """
    meta, full, zones = frame_data(a.out)
    targets = a.out / 'road-targets.json'
    rows = load(targets) if targets.is_file() else []
    decisions = load(a.decisions) if a.decisions.is_file() else {}
    if not (a.out / 'add-only.json').is_file():
        dump(a.out / 'add-only.json', dict(result={'add': []}, receipt={'note': 'road route only; no add-only judge run'}))
    old = full[c.sl(meta['box'])]
    gpt = Codex(a.out / 'road-reviews', generation_limit=0, vision_limit=2 * max(1, len(rows)), vision_timeout=200)
    for row in rows:
        key = row['id']
        if key in decisions:
            continue
        attempts = []
        for number in (1, 2):
            spot_trial(argparse.Namespace(out=a.out, targets=targets, target=key, attempt=number, refine_with=None,
                                          source=None, road_donor=False))
            dest = a.out / 'spots' / key / f'attempt{number}'
            check = load(a.out / 'spots' / key / f'attempt{number}-check.json')
            if check.get('rejected') or not (dest / 'candidate.png').is_file():
                attempts.append(dict(attempt=number, rejected=check.get('rejected') or ['no candidate']))
                continue
            trial = image(dest / 'candidate.png')
            l, t, r, b = bounds(raster(row['polygons'], zones.shape), 36)
            folder = a.out / 'road-reviews' / f'{key}-{number}'
            folder.mkdir(parents=True, exist_ok=True)
            shots = [folder / '100.jpg', folder / '200.jpg']
            for zoom, shot in zip((1, 2), shots):
                pair(old[t:b, l:r], trial[t:b, l:r], shot, 'Trial after edit', zoom=zoom)
            vote, receipt = gpt.vision(folder, shots, ROAD)
            attempts.append(dict(attempt=number, screen=check.get('screen'), verdict=vote, receipt=receipt))
            if vote.get('accept') is True and not receipt.get('error'):
                decisions[key] = dict(status='removed; road spot', reason=vote.get('reason'),
                                      file=str((dest / 'candidate.png').relative_to(a.out)),
                                      mask=str((dest / 'edit.png').relative_to(a.out)), attempts=attempts)
                break
        if key not in decisions:
            last = attempts[-1] if attempts else {}
            decisions[key] = dict(status='held after trials', attempts=attempts,
                                  reason=str(last.get('verdict') or last.get('rejected') or 'no trial'))
        dump(a.decisions, decisions)
    dump(a.decisions, decisions)


def raster(parts: list, shape: tuple) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for p in parts:
        cv.fillPoly(m, [np.asarray(p, np.int32)], 1)
    return m > 0


def surface_find(src: np.ndarray, classes: np.ndarray, allowed: np.ndarray) -> list:
    lab = cv.cvtColor(src, cv.COLOR_BGR2LAB).astype(np.float32)
    lum = lab[:, :, 0]
    dark = cv.morphologyEx(lum, cv.MORPH_CLOSE, ellipse(6)) - lum
    light = lum - cv.morphologyEx(lum, cv.MORPH_OPEN, ellipse(5))
    chroma = np.linalg.norm(lab[:, :, 1:] - cv.GaussianBlur(lab[:, :, 1:], (0, 0), 3), axis=2)
    rows = []
    for surface in ('street', 'concrete', 'grass'):
        plane = classes == CLASSES.index(surface)
        road = surface == 'street'
        interior = cv.erode(plane.astype(np.uint8), ellipse(2)) > 0
        # Dark marks on road must be interior. Isolated contrasting material can
        # lie closer to a gutter/grass edge, but a long bright edge is not litter.
        trace = allowed & interior & (dark > 8) & (lum < 175) if road else np.zeros_like(allowed)
        specks = allowed & plane & (((light > 23) & ((chroma > 5) | (light > 37))) | (chroma > 15))
        for signal, kind in ((trace, 'road trace candidate'), (specks, 'debris candidate')):
            for box, area, patch in components(signal):
                x, y, r, b = box
                if area < (16 if kind.startswith('road') else 5) or (kind.startswith('debris') and area > 220):
                    continue
                yy, xx = np.nonzero(patch)
                xy = np.column_stack((xx, yy)).astype(np.float32)
                _, values = cv.PCACompute(xy, mean=None)
                linear = np.std(xy @ values[1]) < 1.1
                if max(r-x, b-y) > 15 and linear:
                    continue
                row = dict(finder='b', kind=kind, surface=surface, box=list(box), area=area,
                           polygons=contours(patch, (x, y)))
                rows.append(row)
    rows.sort(key=lambda v: (v['box'][1], v['box'][0]))
    return [dict(row, id=f'B{i:02d}') for i, row in enumerate(rows, 1)]


def surface_cards(src, rows, out, *, columns=8, per_card=96, cell=(112, 86)):
    out.mkdir(exist_ok=True)
    photo = Image.fromarray(src[:, :, ::-1])
    w, h = cell
    for offset in range(0, len(rows), per_card):
        page = rows[offset:offset+per_card]
        sheet = Image.new('RGB', (columns*w, ((len(page)+columns-1)//columns)*h), '#202020')
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(page):
            x, y, r, b = row['box']
            cx, cy = (x+r)//2, (y+b)//2
            xx, yy = (i % columns)*w, (i//columns)*h
            l, t = cx-w//2+3, cy-(h-20)//2
            patch = photo.crop((l, t, l+w-6, t+h-20))
            sheet.paste(patch, (xx+3, yy+17))
            draw.rectangle((xx+3+max(0, x-l), yy+17+max(0, y-t),
                            xx+3+min(w-7, r-l), yy+17+min(h-21, b-t)), outline='#ffb845')
            draw.text((xx+4, yy+2), f"{row['id']} {row['surface'][:3]}", fill='white')
        sheet.save(out/f'page-{offset//per_card+1:03}.jpg', quality=94)


def numbered(src: np.ndarray, zones: np.ndarray, rows: list, path: Path, title: str) -> None:
    w, h = src.shape[1::-1]
    im = Image.new('RGB', (w, h + 24 + 17 * ((len(rows)+1)//2)), '#232323')
    im.paste(Image.fromarray(src[:, :, ::-1]), (0, 24))
    d = ImageDraw.Draw(im)
    d.text((6, 5), f'{title}  |  A detector   B surface   C add-only judge', fill='white')
    occupied = []
    for i, row in enumerate(rows):
        x, y, r, b = row['box']
        x, y, r, b = max(0, x), max(0, y), min(w-1, r), min(h-1, b)
        color = FINDER_COLORS[row['finder']]
        if x < r and y < b:
            d.rectangle((x, y+24, r, b+24), outline=color, width=1)
        u, v = min(x, w-36), max(24, y+8)
        while v < h+9 and any(abs(uu-u) < 29 and abs(vv-v) < 13 for uu, vv in occupied):
            v += 13
        occupied.append((u, v))
        d.line((u+12, v+8, x, y+24), fill=color)
        d.rectangle((u, v, u+29, v+12), fill='#151515')
        d.text((u+1, v-1), row['id'], fill=color)
        note = row.get('status', row.get('surface', 'proposal'))
        d.text((7 + (i % 2) * (w//2), h + 26 + 17*(i//2)),
               f"{row['id']}  {row['kind'][:36]} — {note[:46]}", fill=color)
    im.save(path, quality=96, subsampling=0)


DISCOVER = '''Inspect the same photo crop in daylight source and frozen cleanup, with
zone overlays. Green is zone 2 (sidewalk, storefront walk, roadway, curb and grass edge).
Amber and purple are locked. This is an independent add-only pass: discover temporary
or unappealing objects still visible in the frozen cleanup and standing on green ground.
Inspect all of green, including tiny loose debris. List each instance separately; a
connected tire trace can be one instance. Keep permanent paint, cracks, curb damage,
joints, trees, posts, road fittings and signs. Rooted weeds in sidewalk cracks may be
flagged but not removed. Do not advise on other finders or on aesthetics generally.
Return JSON only: {"add":[{"kind":"short description","box":[left,top,right,bottom],
"action":"remove or flag","reason":"visible evidence"}]}. Boxes are pixels of the
unlabeled crop, top-left origin; locate tightly around the visible item, not surrounding context.
Return only distinct physically supported items and plausible removable litter, not guesses.'''


def judge(a) -> None:
    names = ['reference.jpg', 'zones.jpg', 'source.jpg', 'source-zones.jpg']
    backend = Codex(a.out/'judges', vision_limit=2, generation_limit=0,
                    reasoning_effort='medium', vision_timeout=210)
    paths = [a.out/n for n in names]
    with Image.open(paths[0]) as photo:
        native = photo.size
    size = native
    if max(native) > a.max_side:
        scaled = a.out/'judge-previews'
        scaled.mkdir(exist_ok=True)
        for p in paths:
            with Image.open(p) as im:
                im.thumbnail((a.max_side, a.max_side), Image.Resampling.LANCZOS)
                size = im.size
                im.save(scaled/p.name, quality=92)
        paths = [scaled/n for n in names]
    result, receipt = backend.vision(a.out/'judges'/('add' if size == native else 'preview'), paths, DISCOVER)
    for row in result.get('add', []):
        if size != native and len(row.get('box', [])) == 4:
            row['preview_box'] = row['box']
            row['box'] = [round(v*native[i%2]/size[i%2]) for i,v in enumerate(row['box'])]
    dump(a.out/'add-only.json', dict(result=result, receipt=receipt, native_size=native, judged_size=size))
    if receipt.get('error'):
        raise ValueError(receipt['error'])


def pair(before: np.ndarray, after: np.ndarray, path: Path, title: str, zoom=1) -> None:
    w, h = before.shape[1]*zoom, before.shape[0]*zoom
    im = Image.new('RGB', (2*w + 6, h+22), '#222222')
    for idx, src in enumerate((before, after)):
        panel = Image.fromarray(src[:, :, ::-1])
        if zoom != 1:
            panel = panel.resize((w, h), Image.Resampling.LANCZOS)
        im.paste(panel, (idx*(w+6), 22))
    draw = ImageDraw.Draw(im)
    draw.text((5, 4), 'RE-055', fill='white')
    draw.text((w+11, 4), title, fill='white')
    im.save(path, quality=96, subsampling=0)


def bounds(core: np.ndarray, pad=0) -> tuple:
    return c.bbox(core, pad=pad)


def frame_data(out):
    meta = load(out/'inputs.json')
    master = Path(meta['master'])
    if sha(master) != meta['master_sha256']:
        raise ValueError('Frozen master changed since preparation')
    full = image(master)
    zones = cv.imread(str(out/'zones.png'), cv.IMREAD_GRAYSCALE)
    return meta, full, zones


def footprints(a) -> None:
    """Correct foreground object pixels painted building by the color map.

    Requires touching concrete at the contact margin. Never converts lot pixels,
    the surrounding wall, or a rectangle behind an object into editable ground.
    """
    meta, full, zones = frame_data(a.out)
    if (a.out/'zones-unadjusted.png').exists():
        zones = cv.imread(str(a.out/'zones-unadjusted.png'), 0)
    classes = cv.imread(str(a.out/'surfaces.png'), cv.IMREAD_GRAYSCALE)
    concrete_id = CLASSES.index('concrete')
    correction = np.zeros(zones.shape, bool)
    for row in ([] if a.reset else load(a.targets)):
        if not row.get('concrete_footprint'):
            continue
        body = raster(row['polygons'], zones.shape)
        if (body & (zones == 1)).any() or not (c.dilate(body, 3) & (classes == concrete_id) & (zones == 2)).any():
            raise ValueError(f"{row['id']}: no uncontested contact with the concrete walk")
        correction |= body & (zones == 3)
    if not (a.out/'zones-unadjusted.png').exists():
        write(a.out/'zones-unadjusted.png', zones)
    zones[correction] = 2
    write(a.out/'zones.png', zones)
    write(a.out/'projected-objects.png', ((cv.imread(str(a.out/'zones-unadjusted.png'), 0) != zones)*255).astype(np.uint8))
    overlay(full[c.sl(meta['box'])], zones, a.out/'zones.jpg')


SPOT = '''Edit this photograph in place. Remove exactly the one temporary item and
its own shadow from the translucent magenta target highlight. The highlight itself
is a guide and must vanish. Reconstruct only the short hidden part of the real surface.
Continue existing concrete joints, lane paint, curb, wall base and sidewalk edges
through the occlusion where applicable, meeting the visible ends on both sides.
Match the concrete/brick grain and local tone. Keep all unaffected pixels, permanent
fixtures, signs, posts, cracks, lane markings and other objects exactly as photographed.
No smeared textures, dark outlines or X-shaped seam artifacts. Keep the exact framing,
scale, viewpoint and any flat gray border. This is a single-object photo retouch.'''


def spot_trial(a) -> None:
    meta, full, zones = frame_data(a.out)
    view = c.sl(meta['box'])
    if a.source:
        src = image(a.source)
        if src.shape != full.shape or (np.any(src[view] != full[view], axis=2) & (zones != 2)).any():
            raise ValueError('Spot source does not match the prepared photo outside editable pixels')
        full = src
    old = full[view]
    row = next(t for t in load(a.targets) if t['id'] == a.target)
    raw_body = raster(row['polygons'], zones.shape)
    pad = int(row.get('pad', 3))
    # The authored polygons may include contact shadow; zone clipping is absolute.
    raw_core = c.dilate(raw_body, pad)
    body = raw_body & (zones == 2)
    core = raw_core & (zones == 2)
    if not core.any() or body.sum() < .95 * raw_body.sum():
        raise ValueError('Whole target is not contained in editable zone 2')
    if not re.fullmatch(r'[A-Z][0-9]{2,4}', row['id']):
        raise ValueError('Unsafe target ID')
    job = a.out/'spots'/row['id']
    job.mkdir(parents=True, exist_ok=True)
    x, y, r, b = bounds(core)
    margin = max(82, int(.39 * max(b-y, r-x)))
    fx, fy, fr, fb = clear.frame_43((x-margin, y-margin, r+margin, b+margin))
    original_core = core.copy()
    if a.refine_with is not None:
        # A cached generation has its original framing; improve only the
        # compositing silhouette using better source segmentation evidence.
        support = next(t for t in load(a.refine_with) if t['id'] == row['id'])
        extra = raster(support['polygons'], zones.shape)
        if support.get('detector_body'):
            detected = next(t for t in load(a.out/'detector.json') if t['id'] == row['id'])
            extra |= raster(detected['polygons'], zones.shape)
        body |= extra & (zones == 2)
        core |= c.dilate(extra, pad) & (zones == 2)
        x, y, r, b = bounds(core)
    # Use real pixels outside the requested frame only as fixed registration context.
    ox, oy = meta['box'][:2]
    frame = (fx+ox, fy+oy, fr+ox, fb+oy)
    ref = clear.crop(full, frame, clear.GRAY)
    in_crop = clear.crop(core, (fx, fy, fr, fb))
    fixed = clear.crop(np.ones(full.shape[:2], bool), frame) & ~c.dilate(in_crop, 4)
    prompt = SPOT
    if a.road_donor:
        prompt += ('\nThe target is fresh rubber on the roadway. Preserve every line, joint and crack; '
                   'remove the curved rubber only. Do not smooth the pavement.')
    guide = ref.copy()
    if a.attempt == 1:
        guide[in_crop] = np.round(.60*guide[in_crop] + .40*np.array([228, 0, 228])).astype(np.uint8)
    else:
        guide[in_crop] = [185, 135, 185]
        prompt += '\nThe opaque colored silhouette is the one item to replace with natural continuation.'
    label = f'attempt{a.attempt}'
    dest = job/label
    verdict = dict(id=row['id'], attempt=a.attempt, route='registered GPT spot', rejected=[])
    try:
        if not (dest/'receipt.json').exists():
            if a.refine_with is not None:
                raise ValueError('Refinement requires an existing audited generation')
            if sum(1 for _ in (a.out/'spots').glob('*/*/request.json')) >= 8:
                raise ValueError('Eight-generation budget already reserved')
            write(job/'input.png', guide)
            clear.generate(job, label, prompt)
        receipt = load(dest/'receipt.json')
        if not receipt['accepted'] or receipt['output_sha256'] != sha(dest/'raw.png'):
            raise ValueError(f"No audited generation: {receipt.get('error') or receipt.get('exit')}")
        if a.refine_with is not None:
            dest = job/f'{label}-refined'
            dest.mkdir(exist_ok=True)
            verdict['additional_source_support'] = int((core & ~original_core).sum())
        raw = job/label/'raw.png'
        aligned, valid, fit = concrete.align(ref, fixed, image(raw))
        verdict['registration_p90_px'] = fit['p90']
        if not np.isfinite(fit['p90']) or fit['p90'] > 4 or not valid[in_crop].all():
            raise ValueError('Incomplete registered coverage or landmark p90 above 4 px')
        if a.road_donor:
            # Rubber compositing is separate; supply the registered colour field
            # around the mark as well as in it, for estimating a clean-road offset.
            donor_box = tuple(row['box'])
            basin = clear.crop(np.ones(old.shape[:2], bool), donor_box)
            lx, ly, lr, lb = donor_box
            support = valid[ly-fy:lb-fy, lx-fx:lr-fx]
            if support.shape != basin.shape or not support.all():
                raise ValueError('Road donor does not cover the entire evaluated road box')
            donor = full.copy()
            xx, yy = meta['box'][:2]
            donor[yy+ly:yy+lb, xx+lx:xx+lr] = aligned[ly-fy:lb-fy, lx-fx:lr-fx]
            dpath = dest/'road-donor.png'
            write(dpath, donor)
            dump(dest/'road-audit.json', dict(accepted=True, registration_p90_px=fit['p90'],
                 aligned_sha256=sha(dpath), source_sha256=sha(a.source or Path(meta['master'])),
                 generation_sha256=sha(raw), box=list(donor_box)))
            dump(job/f'{dest.name}-check.json', verdict)
            return
        tile = aligned[y-fy:b-fy, x-fx:r-fx]
        # Project the registered tile into a padded local review box. Outside
        # the clipped alpha mask the original frozen pixel bytes are retained.
        aligned_frame = old.copy()
        aligned_frame[y:b, x:r] = tile
        ref_box = bounds(core, 36)
        around = c.sl(ref_box)
        local_core = core[around]
        yy, xx = np.indices(local_core.shape)
        # Real anchor comparison uses the registered model output before masking.
        lx, ly, lr, lb = ref_box
        registered_context = aligned[ly-fy:lb-fy, lx-fx:lr-fx]
        verdict['edge_anchors'] = plan.anchors(old[around], registered_context, local_core,
                                               [xx < np.mean(xx[local_core]), xx >= np.mean(xx[local_core])])
        result = compose(old, aligned_frame, core, body)
        numeric = spotfix.check(old[around], result[around], body[around], local_core,
                                (zones != 2)[around], [(row['id'], body[around].copy())])
        verdict['screen'] = numeric
        verdict['rejected'].extend(numeric['rejected'])
        if any(side['pixels'] >= 12 and side['same'] < .5 for side in verdict['edge_anchors']):
            verdict['rejected'].append('registered proposal missed visible edge anchors')
        write(dest/'candidate.png', result)
        write(dest/'edit.png', core.astype(np.uint8)*255)
        pair(old[around], result[around], dest/'trial.jpg', row['id'], zoom=2)
    except (OSError, ValueError, KeyError, cv.error) as exc:
        verdict['rejected'].append(f'{type(exc).__name__}: {exc}')
    dump(job/f'{dest.name}-check.json', verdict)


def compose(old, donor, core, body):
    distance = cv.distanceTransform(core.astype(np.uint8), cv.DIST_L2, 5)
    alpha = np.where(body, 1., np.minimum(1., distance/3.))[:, :, None]
    result = old.copy()
    result[core] = np.rint((alpha*donor + (1-alpha)*old)[core]).astype(np.uint8)
    return result


def local_trials(a) -> None:
    meta, full, zones = frame_data(a.out)
    view = c.sl(meta['box'])
    old = full[view]
    prior = image(a.road_donor) if a.road_donor else None
    if prior is not None and full.shape != prior.shape:
        raise ValueError('Prior trace donor is not at the frozen photo scale')
    surfaces = cv.imread(str(a.out/'surfaces.png'), 0)
    occupied = np.zeros(zones.shape, bool)
    rows = load(a.targets)
    for row in rows:
        occupied |= c.dilate(raster(row['polygons'], zones.shape), row.get('pad', 1))
    for row in rows:
        route = row['route']
        if route not in ('trace', 'clone'):
            continue
        body = raster(row['polygons'], zones.shape) & (zones == 2)
        x, y, r, b = bounds(body)
        if route == 'trace':
            if prior is None:
                raise ValueError('The trace trial requires --road-donor')
            street = (surfaces == CLASSES.index('street')) & (zones == 2)
            ref_g, prior_g = [cv.cvtColor(j, cv.COLOR_BGR2GRAY).astype(np.float32) for j in (old, prior[view])]
            # RE-071 trace rule: positive registered donor difference, scoped to
            # the independently visible arc corridor. Keep true paint EXACT.
            delta = cv.GaussianBlur(prior_g-ref_g, (0, 0), .65)
            paint = (ref_g - cv.GaussianBlur(ref_g, (0, 0), 2) > 9) & (ref_g > 155) & (np.ptp(old, axis=2) < 32)
            dash = np.zeros_like(body)
            for box, area, part in components(paint & c.dilate(body, 6)):
                if box[2] - box[0] >= 14 and area >= 18:
                    dash[c.sl(box)] |= part
            dash = c.dilate(dash, 1) & street
            # Trace donor cannot dim or break source-visible contraction joints.
            # Fit straight anchors outside the arc, then lock observed dark
            # pixels following those two-sided straight directions at crossings.
            ref_edges = cv.Canny(ref_g.astype(np.uint8), 23, 57)
            ref_edges[c.dilate(body, 2) | ~street] = 0
            joints = np.zeros(body.shape, np.uint8)
            lines = cv.HoughLinesP(ref_edges, 1, np.pi/360, 42, minLineLength=82, maxLineGap=28)
            if lines is not None:
                for sx, sy, ex, ey in lines.reshape(-1, 4):
                    if .18 < abs(ey-sy)/max(1, abs(ex-sx)) < .7:
                        cv.line(joints, (int(sx), int(sy)), (int(ex), int(ey)), 1, 3)
            for segment in row.get('observed_joints', []):
                cv.polylines(joints, [np.array(segment, np.int32)], False, 1, 3)
            joint_keep = (joints > 0) & (ref_g < cv.GaussianBlur(ref_g, (0, 0), 2) - 4)
            reserved = mask(a.van_mask) if a.van_mask else np.zeros_like(body)
            trace = c.remove_small((delta > 2.2) & body & ~reserved, 8) & ~dash & ~joint_keep
            core = c.dilate(trace, 2) & body & street & ~dash & ~reserved & ~joint_keep
            # Transfer change only along the trace, preserving native grain where
            # possible and leaving unrelated sections of the old road plate alone.
            aligned = prior[view].astype(np.float32)
            rim = c.dilate(body, 6) & ~body & street & (np.abs(prior_g-ref_g) < 9)
            shift = np.median((old.astype(np.float32)-aligned)[rim], axis=0) if rim.any() else 0
            donor = np.rint(np.clip(aligned + shift, 0, 255)).astype(np.uint8)
            write(a.out/'lane-keep.png', dash.astype(np.uint8)*255)
            trials = [(donor, core, trace, dict(trace_pixels=int(trace.sum()), paint_locked=int(dash.sum()),
                       joint_pixels_locked=int((joint_keep & body).sum()),
                       donor_sha256=sha(a.road_donor)))]
        else:
            core = c.dilate(body, row.get('pad', 2)) & (zones == 2)
            trials = []
            ys, xs = np.nonzero(core)
            surf = int(np.bincount(surfaces[body]).argmax())
            for dx, dy in row['donor_shifts'][:2]:
                sy, sx = ys+dy, xs+dx
                if min(sy.min(), sx.min()) < 0 or sy.max() >= old.shape[0] or sx.max() >= old.shape[1]:
                    continue
                if np.any(occupied[sy, sx] | (zones[sy, sx] != 2) | (surfaces[sy, sx] != surf)):
                    continue
                donor = old.copy()
                donor[ys, xs] = old[sy, sx]
                trials.append((donor, core, body, dict(donor_shift=[dx, dy])))
        folder = a.out/'local'/row['id']
        folder.mkdir(parents=True, exist_ok=True)
        for i, (donor, core, body, proof) in enumerate(trials, 1):
            around = c.sl(bounds(core, 36))
            pair(old[around], compose(old, donor, core, body)[around], folder/f'trial{i}.jpg', row['id'], zoom=2)
            write(folder/f'candidate{i}.png', compose(old, donor, core, body))
            write(folder/f'edit{i}.png', core.astype(np.uint8)*255)
            dump(folder/f'check{i}.json', proof)
        if not trials:
            dump(folder/'no-trial.json', dict(error='No uncontaminated same-surface donor shift'))


def render(a) -> None:
    meta, full, zones = frame_data(a.out)
    view = c.sl(meta['box'])
    old = full[view].copy()
    assembled = old.copy()
    rendered = a.out/'pictures'
    rendered.mkdir(exist_ok=True)
    rows = load(a.targets)
    decisions = load(a.decisions)
    judge_rows = load(a.out/'add-only.json')['result'].get('add', [])
    detector = load(a.out/'detector.json')
    # Merged inventory shows finder provenance, duplicates, and protected flags.
    for i, j in enumerate(judge_rows, 1):
        key = f'C{i:02d}'
        rows.append(dict(j, id=key, finder='c'))
    for row in detector:
        if row['id'] not in {j['id'] for j in rows}:
            if row['zone_pixels'][1] > 0 or row['kind'] == 'person':
                rows.append(row)
    selected = np.zeros(zones.shape, bool)
    new_boxes = {}
    committed = []
    for row in rows:
        key = row['id']
        verdict = decisions.get(key, {})
        row['status'] = verdict.get('status') or ('flagged; kept' if row.get('action') == 'flag' else 'not selected; no edit by this stage')
        if 'reason' in verdict:
            row['reason'] = verdict['reason']
        if 'file' not in verdict:
            continue
        edited, support = [a.out / verdict[k] for k in ('file', 'mask')]
        tile, core = image(edited), mask(support)
        if tile.shape != old.shape or core.shape != zones.shape:
            raise ValueError(f'{key}: patch raster mismatch')
        diff = np.any(tile != old, axis=2)
        if (core & (zones != 2)).any() or (diff & ~core).any():
            raise ValueError(f'{key}: trial escaped zone 2 or its edit support')
        if not diff.any():
            raise ValueError(f'{key}: approved patch makes no change')
        if (diff & selected).any():
            raise ValueError(f'{key}: overlapping committed edit pixels')
        assembled[diff] = tile[diff]
        selected |= diff
        new_boxes[key] = bounds(core, 28)
        row['changed_pixels'] = int(diff.sum())
        committed.append((key, core))
    candidate = full.copy()
    candidate[view] = assembled
    if getattr(a, 'stage_gate', 1) and committed:
        # RE-089 rule 2: each committed edit has to remove its own target and spare protected things.
        from . import protect
        x0, y0 = meta['box'][:2]
        targets = []
        for key, core in committed:
            l, t, r, b = c.bbox(core)
            targets.append(dict(id=key, box=(x0 + l, y0 + t, x0 + r, y0 + b), mask=core[t:b, l:r]))
        protected, ref = protect.load_map(Path(meta['master']).parents[1])
        daylight = image(Path(meta['daylight']))
        scale = full.shape[1] / 5280
        gated, reverted, ledger = protect.gate('zone2', full, candidate, targets=protect.Targets(daylight, targets, protected, scale),
                                               protected=protected, ref=ref, s=scale, aimed=True, exclude_targets=True)
        candidate = gated
        assembled = candidate[view].copy()
        protect.write_ledger(a.out, 'zone2', ledger, reverted, dict(protected_map=protected is not None))
        thrown = {t for g in ledger for t in g.get('targets', []) if g['kind'] in ('target', 'target area')}
        for row in rows:
            if row['id'] in thrown:
                row['status'] = 'thrown out by the stage gate'
    write(a.out/'master.png', candidate)
    delta = np.any(image(a.out/'master.png') != full, axis=2)
    inside = np.zeros(delta.shape, bool)
    inside[view] = zones == 2
    counts = {f'zone{i}': {'pixels': int((zones == i).sum()), 'changed': int((delta[view] & (zones == i)).sum())}
              for i in (1, 2, 3)}
    dash = a.out/'lane-keep.png'
    proof = dict(zones=counts, outside_crop_changed=int(delta.sum() - delta[view].sum()),
                 protected_changed=int((delta & ~inside).sum()), native_size=list(full.shape[1::-1]),
                 crop_size=list(zones.shape[::-1]), master_sha256=sha(a.out/'master.png'),
                 frozen_sha256=meta['master_sha256'], zone_map_sha256=sha(a.out/'zones.png'),
                 observed_lane_paint_changed=int((mask(dash) & delta[view]).sum()) if dash.exists() else None)
    if proof['protected_changed'] or proof['observed_lane_paint_changed']:
        raise ValueError('Written PNG changes a protected pixel or original lane dash')
    write(a.out/'diff.png', delta.astype(np.uint8)*255)
    dump(a.out/'pixel-proof.json', proof)
    dump(a.out/'ledger.json', rows)
    pair(old, assembled, rendered/'comparison.jpg', 'Three-zone candidate')
    pair(old, assembled, rendered/'comparison-200.jpg', 'Three-zone candidate (200%)', zoom=2)
    numbered(assembled, zones, rows, rendered/'targets.jpg', 'Merged target outcomes')
    overlay(assembled, zones, rendered/'zones.jpg')
    for key, box in new_boxes.items():
        pair(old[c.sl(box)], assembled[c.sl(box)], rendered/f'{key}.jpg', key + ' after', zoom=2)
    for row in rows:
        key = row['id']
        if 'route' not in row or key in new_boxes:
            continue
        region = bounds(raster(row['polygons'], zones.shape), 25)
        pair(old[c.sl(region)], assembled[c.sl(region)], rendered/f'{key}.jpg', key + ' held', zoom=2)


FINAL = '''Compare the input review photographs (left is the prior crop, right is the candidate).
The last image lists scoped edits and their IDs. Review ONLY actual changed areas. Identify
object remnants, blurred or smeared patches, X-shaped artifacts, and the curb, joint or lane
line continuation through each changed area. In any doubtful region look at the enlarged
crop. An original defect visible on both sides is not a new flaw. Give a short overall
winner (prior, candidate or tie), per changed item whether it is visually worse, and why.
Return only JSON: {"winner":"prior/candidate/tie","notes":"short","edits":[{"id":"label","worse":false,"reason":"specific visual evidence"}]}'''


def review(a) -> None:
    photos = a.out/'pictures'
    inputs = [photos/'comparison.jpg', photos/'comparison-200.jpg']
    inputs += sorted(p for p in photos.glob('*.jpg') if re.fullmatch(r'[A-Z][0-9]{2,3}', p.stem))
    inputs += [photos/'targets.jpg']
    backend = Codex(a.out/'judges', vision_limit=2, generation_limit=0,
                    reasoning_effort='medium', vision_timeout=210)
    result, receipt = backend.vision(a.out/'judges/final', inputs, FINAL)
    dump(a.out/'side-by-side-judge.json', dict(result=result, receipt=receipt))
    if receipt.get('error'):
        raise ValueError(receipt['error'])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    p0 = sub.add_parser('prepare')
    run = p0.add_mutually_exclusive_group(required=True)
    run.add_argument('--baseline', type=Path)
    run.add_argument('--run', type=Path)
    p0.add_argument('--original', type=Path, required=True)
    p0.add_argument('--box', type=int, nargs=4, required=True)
    p0.add_argument('--out', type=Path, required=True)
    p0 = sub.add_parser('judge')
    p0.add_argument('--out', type=Path, required=True)
    p0.add_argument('--max-side', type=int, default=2048)
    p0 = sub.add_parser('footprints')
    p0.add_argument('--out', type=Path, required=True)
    fp = p0.add_mutually_exclusive_group(required=True)
    fp.add_argument('--targets', type=Path)
    fp.add_argument('--reset', action='store_true')
    p0 = sub.add_parser('spot')
    p0.add_argument('--out', type=Path, required=True)
    p0.add_argument('--targets', type=Path, required=True)
    p0.add_argument('--target', required=True)
    p0.add_argument('--attempt', type=int, choices=(1, 2), required=True)
    p0.add_argument('--refine-with', type=Path)
    p0.add_argument('--source', type=Path, help='Optional approved zone-2 master for the donor input')
    p0.add_argument('--road-donor', action='store_true', help='Write aligned donor and receipt, not a composited patch')
    p0 = sub.add_parser('local')
    p0.add_argument('--out', type=Path, required=True)
    p0.add_argument('--targets', type=Path, required=True)
    p0.add_argument('--road-donor', type=Path)
    p0.add_argument('--van-mask', type=Path)
    p0 = sub.add_parser('render')
    p0.add_argument('--out', type=Path, required=True)
    p0.add_argument('--targets', type=Path, required=True)
    p0.add_argument('--decisions', type=Path, required=True)
    p0.add_argument('--stage-gate', type=int, choices=(0, 1), default=1,
                    help='RE-089 rule 2: throw out an edit that does not remove its target or damages protected things')
    p0 = sub.add_parser('review')
    p0.add_argument('--out', type=Path, required=True)
    p0 = sub.add_parser('roads', help='Remove the road vehicles the masks stage handed to zone 2')
    p0.add_argument('--out', type=Path, required=True)
    p0.add_argument('--decisions', type=Path, required=True)
    a = p.parse_args()
    if inside_repo(a.out) or 'baseline' in (part.lower() for part in a.out.resolve().parts):
        p.error('outputs cannot be written inside a baseline tree')
    {'prepare': prepare, 'judge': judge, 'footprints': footprints, 'spot': spot_trial,
     'local': local_trials, 'render': render, 'review': review, 'roads': roads}[a.command](a)


if __name__ == '__main__':
    main()
