"""Stage 8 (`check`): an independent look at the slab, region by region, with planted defects, and stage-level fixes.

The lot is cut into regions the reviewer sees at native size. For each region
the reviewer (a different model from the one that drew the plate: GPT vision
through the Codex login, read-only) gets the original, the daylight photo, the
slab and the lot mask, and lists defects with pixel boxes.

Every review carries a control: one defect planted in the slab crop the
reviewer is shown (a strip of the old paint pasted back, a ground fixture
deleted, a patch blurred). A review whose control was not reported does not
count as a verdict; the region is shown again with a different control.

Nothing is painted on the final image. A reported defect becomes an adjustment
to the stage that caused it (`work/adjustments.json`), and the stages from
there on are run again:

    paint_left, vehicle_ghost, shadow_left   map: marks in the box count as temporary; sweep: forced there
    invented_crack                           sweep: forced there
    missing_condition                        map: condition in the box is kept whatever the plate did; condition:
                                             daylight detail restored in the box on the plate's tone; sweep: kept out
    damaged_fixture                          sweep kept out if the sweep changed the place, otherwise the clear
                                             stage draws a spot tile there with the fixture named in the prompt
    smear_or_seam, blur                      recorded; sweeping a soft or smeared place again only adds to it
    fixture_in_front (operator only)         map: the upright fixture in the box is kept whatever the plate did and
                                             nothing is cut out of it as a marking; its daylight pixels are used
                                             even in front of a removed object; sweep: kept out

A box much larger than a mark (an "area" finding) is recorded and not acted on.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from . import common as c
from .common import CODE

KINDS = ('paint_left', 'vehicle_ghost', 'shadow_left', 'smear_or_seam', 'blur', 'missing_condition',
         'damaged_fixture', 'invented_crack')
PLANTS = ('paint_stripe', 'deleted_ground_fixture', 'blurred_patch')
EXPECTED = dict(paint_stripe=('paint_left',), deleted_ground_fixture=('missing_condition', 'damaged_fixture'),
                blurred_patch=('blur', 'smear_or_seam'))
OPERATOR_KINDS = ('fixture_in_front',)     # only from --finding: an upright fixture in front of a removed object, kept from the photo
REGION_PX = (1024, 768)        # what a vision model reads without downscaling; a property of the reviewer, not the photo
MAX_SPOTS_PER_ROUND = 2

INSTRUCTION = """You are checking an edited aerial photo of a parking lot for leftover mistakes. You are given four images of the same {w}x{h} pixel crop.
Image 1: the original photo as shot.
Image 2: the daylight version of it, before cleaning.
Image 3: the cleaned slab. It should be image 2 with the lot emptied: every vehicle, person, cart and loose object gone together with its shadow, standing water gone, and every painted marking gone (stall lines, hatching, arrows, letters, symbols, painted blocks), leaving plain weathered pavement.
Image 4: white where the lot is. Only the lot was edited. Ignore everything in the black part: buildings, sidewalks, streets and other lots keep their cars and paint on purpose.

What must still be in image 3 as in image 2: real pavement condition (cracks, joints, patches, stains) wherever image 2 shows it in the open; manholes, drains, grates, utility covers and concrete pads; curbs and islands; light poles and their bases; sign posts and sign structures; bollards; utility boxes; cart corrals; overhead wires; and the shadows of these kept things. Under a removed vehicle plain pavement is expected: condition that was hidden there is not a defect.

Look closely at image 3, compare it with images 1 and 2, and list every defect you can actually see. Kinds:
- paint_left: a remaining piece or faint trace of a painted marking.
- vehicle_ghost: a remaining part, outline or tint of a vehicle, person or loose object.
- shadow_left: the shadow of something that was removed, or leftover standing water.
- smear_or_seam: smeared, repeated or copy-pasted texture, a visible patch edge or a straight seam.
- blur: an area clearly softer than the pavement around it.
- missing_condition: a crack, joint, patch, stain, manhole, drain, grate, cover or pad that image 2 shows in the open and image 3 lacks.
- damaged_fixture: a kept thing (pole, base, sign, bollard, utility box, cart corral, wire, curb) that is missing, cut, partly erased or changed.
- invented_crack: a crack, stain, line or object in image 3 that image 2 does not show.

Give each defect a tight box in image 3 pixel coordinates [x0, y0, x1, y1] (x to the right, y down, origin at the top left; the image is {w} wide and {h} high) and a short note saying what you see. Be strict and complete: a missed defect is worse than a doubtful report. Do not report anything in the black part of image 4.

Reply with JSON only, no prose and no code fence:
{{"defects": [{{"kind": "paint_left", "box": [x0, y0, x1, y1], "note": "..."}}], "clean": false}}
Use "defects": [] and "clean": true only if image 3 has no defect at all."""


# ---------------------------------------------------------------- reviewer call

def codex(loc: Path, images, instruction: str, timeout: int = 600) -> dict:
    """One read-only vision call on the Codex login.

    Copied from cleanslate.whole_lot.codex and changed: vision only, a longer
    timeout (four native-size images), medium reasoning, and it returns the
    call record instead of only writing it.
    """
    env = {k: v for k, v in os.environ.items() if k not in ('OPENAI_API_KEY', 'CODEX_API_KEY')}
    cmd = ['codex', 'exec', '--ignore-user-config', '--skip-git-repo-check', '--json', '--color', 'never',
           '-s', 'read-only', '-C', str(loc), '-o', str(loc / 'message.txt'), '-c', 'model_reasoning_effort="medium"']
    for image in images:
        cmd += ['-i', str(image)]
    start = time.monotonic()
    try:
        p = subprocess.run([*cmd, '--', '-'], input=instruction, env=env, capture_output=True, text=True, timeout=timeout)
        stdout, stderr, code = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = (exc.stdout or b'').decode(errors='replace') if isinstance(exc.stdout, bytes) else (exc.stdout or '')
        stderr, code = 'Codex timeout', -1
    (loc / 'events.jsonl').write_text(stdout)
    (loc / 'stderr.txt').write_text(stderr)
    session = None
    for line in stdout.splitlines():
        if line.startswith('{'):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get('type') == 'thread.started':
                session = row.get('thread_id')
                break
    record = dict(session=session, exit=code, seconds=round(time.monotonic() - start, 2))
    c.dump(loc / 'cli.json', record)
    return record


def parse(text: str, w: int, h: int):
    """Reviewer reply -> list of defects with clipped integer boxes, or None if it is not readable."""
    a, b = text.find('{'), text.rfind('}')
    if a < 0 or b <= a:
        return None
    try:
        data = json.loads(text[a:b + 1])
    except ValueError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get('defects'), list):
        return None
    out = []
    for row in data['defects']:
        try:
            x0, y0, x1, y1 = (float(v) for v in row['box'])
        except (KeyError, TypeError, ValueError):
            continue
        x0, x1 = sorted((min(max(x0, 0), w), min(max(x1, 0), w)))
        y0, y1 = sorted((min(max(y0, 0), h), min(max(y1, 0), h)))
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        kind = str(row.get('kind', '')).strip().lower()
        out.append(dict(kind=kind if kind in KINDS else 'smear_or_seam', said_kind=kind,
                        box=[int(x0), int(y0), int(math.ceil(x1)), int(math.ceil(y1))], note=str(row.get('note', ''))[:300]))
    return out


# ---------------------------------------------------------------- regions

def regions(lot, class_map, focus, size=REGION_PX):
    """Native-size crops covering the lot. A named focus box rides in the grid cell that holds it, or gets its own crop."""
    h, w = lot.shape
    tw, th = min(size[0], w), min(size[1], h)
    x0, y0, x1, y1 = c.bbox(lot)

    def starts(lo, hi, t, limit):
        n = max(1, math.ceil((hi - lo) / t))
        if n == 1:
            return [int(min(max(0, (lo + hi - t) // 2), limit - t))]
        return [int(min(max(0, round(lo + i * (hi - lo - t) / (n - 1))), limit - t)) for i in range(n)]

    removed = np.isin(class_map, (CODE['paint'], *c.TEMPORARY))
    out = []
    for y in starts(y0, y1, th, h):
        for x in starts(x0, x1, tw, w):
            cell = lot[y:y + th, x:x + tw]
            if cell.mean() < .03:
                continue
            out.append(dict(box=[x, y, x + tw, y + th], focus=[], lot_fraction=round(float(cell.mean()), 3),
                            removed_pixels=int(removed[y:y + th, x:x + tw].sum())))
    margin = 24
    for name, (fx0, fy0, fx1, fy1) in focus:
        home = [r for r in out if r['box'][0] + margin <= fx0 and r['box'][1] + margin <= fy0 and
                fx1 <= r['box'][2] - margin and fy1 <= r['box'][3] - margin]
        if home:
            cx, cy = (fx0 + fx1) / 2, (fy0 + fy1) / 2
            home.sort(key=lambda r: abs((r['box'][0] + r['box'][2]) / 2 - cx) + abs((r['box'][1] + r['box'][3]) / 2 - cy))
            home[0]['focus'].append(dict(name=name, box=[fx0, fy0, fx1, fy1]))
            continue
        x = int(min(max(0, (fx0 + fx1 - tw) // 2), w - tw))
        y = int(min(max(0, (fy0 + fy1 - th) // 2), h - th))
        cell = lot[y:y + th, x:x + tw]
        out.append(dict(box=[x, y, x + tw, y + th], focus=[dict(name=name, box=[fx0, fy0, fx1, fy1])],
                        lot_fraction=round(float(cell.mean()), 3), removed_pixels=int(removed[y:y + th, x:x + tw].sum())))
    out.sort(key=lambda r: (not r['focus'], -r['removed_pixels']))
    for i, r in enumerate(out):
        r['id'] = f'r{i:02d}'
        r['name'] = r['id'] + ('_' + '+'.join(f['name'] for f in r['focus']) if r['focus'] else '')
    return out


# ---------------------------------------------------------------- planted defects

def _feather(mask, sigma):
    return np.clip(cv.GaussianBlur(mask.astype(np.float32), (0, 0), max(.8, sigma)) * 1.6 - .3, 0, 1)[..., None]


def _spots(ok, bw, bh, rng, edge):
    """Top-left corners of bw x bh boxes that lie wholly inside `ok`, in a shuffled order."""
    h, w = ok.shape
    integral = cv.integral(ok.astype(np.uint8))
    pts = [(x, y) for y in range(edge, h - bh - edge, max(8, bh // 3)) for x in range(edge, w - bw - edge, max(8, bw // 3))]
    rng.shuffle(pts)
    for x, y in pts:
        inside = integral[y + bh, x + bw] - integral[y, x + bw] - integral[y + bh, x] + integral[y, x]
        if inside >= .97 * bw * bh:
            yield x, y


def plant(kind, slab, daylight, cm, avoid, units: c.Units, rng, lines=None):
    """Put one known defect into a slab crop. Returns (image, box, what) or None if this kind has no place here."""
    h, w = cm.shape
    edge = units.pm(5)
    open_ok = (cm == CODE['pavement']) & ~avoid
    out = slab.copy()
    if kind == 'paint_stripe':
        # A length of the real old marking, straight from the daylight photo.
        paint = (cm == CODE['paint']) & ~avoid
        if lines is not None:                      # thin painted lines only, not painted blocks
            paint &= c.dilate(lines, 1)
        paint[:edge] = paint[-edge:] = False
        paint[:, :edge] = paint[:, -edge:] = False
        best = None
        for box, m, area in c.components(paint, units.area(1.2)):
            x, y, r, b = box
            if max(r - x, b - y) < units.pm(7):
                continue
            ys, xs = np.nonzero(m)
            k = int(rng.integers(len(xs)))
            cx, cy, half = x + int(xs[k]), y + int(ys[k]), units.pm(13)
            wx0, wy0, wx1, wy1 = max(x, cx - half), max(y, cy - half), min(r, cx + half), min(b, cy + half)
            piece = np.zeros((h, w), bool)
            piece[wy0:wy1, wx0:wx1] = m[wy0 - y:wy1 - y, wx0 - x:wx1 - x]
            grown = c.dilate(piece, units.pm(.6))
            diff = float(np.abs(daylight[grown].astype(np.float32) - slab[grown].astype(np.float32)).mean())
            score = diff * min(piece.sum(), units.area(12))
            if diff >= 7 and piece.sum() >= units.area(1) and (best is None or score > best[0]):
                best = (score, grown)
        if best is not None:
            a = _feather(best[1], units.pm(.25))
            out = c.u8(out * (1 - a) + daylight * a)
            return out, list(c.bbox(best[1])), 'a piece of the old painted marking pasted back from the daylight photo'
        # No marking in this crop: draw a plain pale stripe on open pavement.
        length, width = units.pm(24), max(3, units.pm(1.0))
        for x, y in _spots(open_ok, length, units.pm(9), rng, edge):
            canvas = np.zeros((h, w), np.uint8)
            cv.line(canvas, (x + 2, y + units.pm(7)), (x + length - 2, y + units.pm(2)), 255, width, cv.LINE_AA)
            a = cv.GaussianBlur(canvas.astype(np.float32) / 255, (0, 0), .8)[..., None] * .82
            tone = np.median(slab[y:y + units.pm(9), x:x + length].reshape(-1, 3), axis=0)
            out = c.u8(out * (1 - a) + np.clip(tone + 62, 0, 255) * a)
            return out, [x, y, x + length, y + units.pm(9)], 'a pale painted stripe drawn on open pavement'
        return None
    if kind == 'deleted_ground_fixture':
        ground = cm == CODE['ground_fixture']
        rows = sorted(c.components(ground, units.area(2.5)), key=lambda row: -row[2])
        for box, m, area in rows:
            x, y, r, b = box
            pad = units.pm(1.6)
            if x < edge + pad or y < edge + pad or r > w - edge - pad or b > h - edge - pad or avoid[y:b, x:r].any():
                continue
            mask = np.zeros((h, w), bool)
            mask[y:b, x:r] = m
            mask = c.dilate(mask, pad)
            mx0, my0, mx1, my1 = c.bbox(mask)
            bw, bh = mx1 - mx0, my1 - my0
            for dx, dy in ((bw + pad, 0), (-bw - pad, 0), (0, bh + pad), (0, -bh - pad), (bw + pad, bh // 2), (-bw - pad, -bh // 2),
                           (2 * bw, 0), (-2 * bw, 0)):
                if mx0 + dx < 0 or mx1 + dx > w or my0 + dy < 0 or my1 + dy > h:
                    continue
                donor_ok = open_ok[my0 + dy:my1 + dy, mx0 + dx:mx1 + dx]
                if donor_ok[mask[my0:my1, mx0:mx1]].mean() < .97:
                    continue
                donor = slab[my0 + dy:my1 + dy, mx0 + dx:mx1 + dx].astype(np.float32)
                ring = c.dilate(mask, units.pm(1.2))[my0:my1, mx0:mx1] & ~mask[my0:my1, mx0:mx1]
                here = slab[my0:my1, mx0:mx1].astype(np.float32)
                if ring.sum() >= 12:
                    donor = donor + (np.median(here[ring], axis=0) - np.median(donor[ring], axis=0))
                a = _feather(mask, units.pm(.5))[my0:my1, mx0:mx1]
                out[my0:my1, mx0:mx1] = c.u8(here * (1 - a) + donor * a)
                return out, [mx0, my0, mx1, my1], 'a ground fixture (cover, drain or pad) covered with pavement copied from beside it'
        return None
    if kind == 'blurred_patch':
        bw, bh = units.pm(40), units.pm(28)
        for x, y in _spots(open_ok, bw, bh, rng, edge):
            mask = np.zeros((h, w), np.uint8)
            cv.ellipse(mask, (x + bw // 2, y + bh // 2), (bw // 2 - 2, bh // 2 - 2), 0, 0, 360, 255, -1)
            a = cv.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), units.pm(.9))[..., None]
            soft = cv.GaussianBlur(slab, (0, 0), units.pm(1.7))
            out = c.u8(out * (1 - a) + soft * a)
            return out, [x, y, x + bw, y + bh], 'an oval patch of pavement blurred'
        return None
    raise ValueError(kind)


def matches(defect_box, plant_box, units: c.Units) -> bool:
    """Did a reported box point at the planted one?"""
    x0, y0, x1, y1 = defect_box
    px0, py0, px1, py1 = plant_box
    grow = max(units.pm(4), .4 * max(px1 - px0, py1 - py0))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if px0 - grow <= cx <= px1 + grow and py0 - grow <= cy <= py1 + grow:
        return True
    iw, ih = min(x1, px1) - max(x0, px0), min(y1, py1) - max(y0, py0)
    if iw <= 0 or ih <= 0:
        return False
    inter = iw * ih
    union = (x1 - x0) * (y1 - y0) + (px1 - px0) * (py1 - py0) - inter
    return inter / union >= .15


# ---------------------------------------------------------------- adjustments

def load_adjustments(out: Path) -> dict:
    path = out / 'work/adjustments.json'
    data = c.load(path) if path.exists() else {}
    for key in ('spots', 'force', 'drop', 'keep', 'protect'):
        data.setdefault(key, [])
    return data


def box_mask(shape, rows, grow: int = 0) -> np.ndarray:
    m = np.zeros(shape[:2], bool)
    for row in rows:
        x0, y0, x1, y1 = row['box']
        m[max(0, y0 - grow):y1 + grow, max(0, x0 - grow):x1 + grow] = True
    return m


def fixtures_in_front(adjustments) -> list:
    """The operator's `fixture_in_front` boxes (kept in `protect`)."""
    return [r for r in adjustments['protect'] if r.get('source') == 'operator' and r.get('kind') == 'fixture_in_front']


def _overlaps(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def adjust(defects, adjustments, facts, units: c.Units, spots_room: int):
    """Turn reported defects (full-frame boxes) into stage adjustments. Returns the stages to run again and a log."""
    stages, log, spots_now, wanted = set(), [], 0, []
    grow = units.pm(1.5)
    largest = units.area(400)          # a box wider than this is a description of an area, not a pointer to a mark
    for d in sorted(defects, key=lambda d: d.get('source') != 'operator'):      # what the operator saw goes first
        x0, y0, x1, y1 = d['box']
        box = [max(0, x0 - grow), max(0, y0 - grow), x1 + grow, y1 + grow]
        entry = dict(box=box, kind=d['kind'], note=d.get('note', ''), source=d.get('source', 'reviewer'), region=d.get('region'),
                     round=d.get('round'))
        sub = np.s_[box[1]:box[3], box[0]:box[2]]
        area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
        if facts['lot'][sub].mean() < .25:
            log.append(dict(entry, action='ignored: outside the lot'))
            continue

        def add(key, row=entry):
            if not any(o['box'] == row['box'] and o.get('kind') == row.get('kind') for o in adjustments[key]):
                adjustments[key].append(row)
                return True
            return False

        kind = d['kind']
        removal = kind in ('paint_left', 'vehicle_ghost', 'shadow_left', 'invented_crack')
        # A thing cut off by the edge of the reviewed crop is seen without its context (half a lamp head reads
        # as a bumper). A removal there is left to the neighbouring region, which sees the whole thing.
        rb, (fh, fw) = d.get('region_box'), facts['lot'].shape
        cut = rb is not None and ((x0 - rb[0] <= 2 and rb[0] > 0) or (y0 - rb[1] <= 2 and rb[1] > 0) or
                                  (rb[2] - x1 <= 2 and rb[2] < fw) or (rb[3] - y1 <= 2 and rb[3] < fh))
        inside = lambda o: (max(0, min(o['box'][2], box[2]) - max(o['box'][0], box[0])) *
                            max(0, min(o['box'][3], box[3]) - max(o['box'][1], box[1]))) >= \
            .5 * (o['box'][2] - o['box'][0]) * (o['box'][3] - o['box'][1])
        if removal and d.get('source') == 'operator' and area <= largest:
            # The operator says a leftover is here: reviewer requests to keep or restore things in the same place
            # (a "missing stain" that was the dark inside of a hatch) are withdrawn.
            gone_rows = 0
            for key in ('keep', 'protect'):
                rows_left = [o for o in adjustments[key] if o.get('source') == 'operator' or not inside(o)]
                gone_rows += len(adjustments[key]) - len(rows_left)
                adjustments[key][:] = rows_left
            if gone_rows:
                stages.add('plate')
                log.append(dict(entry, action='operator: leftover here; reviewer keep and restore boxes in the box withdrawn',
                                new=True, reviewer_boxes_withdrawn=gone_rows))
        if kind == 'fixture_in_front':
            if d.get('source') != 'operator':
                log.append(dict(entry, action='recorded: only the operator can give this kind'))
                continue
            # The operator says an upright fixture stands here in front of something removed (a sign post across a
            # parked car) and the plate has no drawing of it: the map keeps it whatever the plate did, nothing is
            # cut out of it as a marking, its photo pixels are used, the sweep stays out and reviewer removals in
            # the box are withdrawn. No spot tile is asked for.
            withdrawn = 0
            for key in ('drop', 'force'):
                keep_rows = [o for o in adjustments[key] if o.get('source') == 'operator' or not inside(o)]
                withdrawn += len(adjustments[key]) - len(keep_rows)
                adjustments[key][:] = keep_rows
            new = add('protect')
            stages.update(('plate',) if new or withdrawn else ())
            log.append(dict(entry, action='operator: upright fixture in front of a removed object; kept from the daylight photo, '
                                          'sweep kept out', new=bool(new or withdrawn), reviewer_boxes_withdrawn=withdrawn))
            continue
        if kind == 'damaged_fixture' and d.get('source') == 'operator':
            # The operator says a fixture stands here: reviewer removals pointing at the same place are withdrawn
            # and the sweep stays out.
            withdrawn = 0
            for key in ('drop', 'force'):
                keep_rows = [o for o in adjustments[key] if o.get('source') == 'operator' or not inside(o)]
                withdrawn += len(adjustments[key]) - len(keep_rows)
                adjustments[key][:] = keep_rows
            new = add('protect')
            if withdrawn or new:
                stages.update(('plate',) if withdrawn else ('sweep',))
            log.append(dict(entry, action='operator: fixture here; sweep kept out and reviewer removals in the box withdrawn',
                            new=bool(new or withdrawn), reviewer_boxes_withdrawn=withdrawn))
            if facts['structure_gone'][sub].sum() < units.area(8):
                continue                                  # nothing for a spot tile to put back
        if removal and area > largest:
            log.append(dict(entry, action='recorded: the box is too large to act on without sweeping real pavement'))
        elif removal and cut:
            log.append(dict(entry, action='recorded: cut off by the edge of the reviewed crop, left to the neighbouring region'))
        elif kind in ('paint_left', 'vehicle_ghost', 'shadow_left'):
            new = add('drop') | add('force')
            stages.update(('plate',) if new else ())
            log.append(dict(entry, action='map: marks in the box count as temporary; sweep forced there', new=new))
        elif kind == 'invented_crack':
            new = add('force')
            stages.update(('sweep',) if new else ())
            log.append(dict(entry, action='sweep forced there', new=new))
        elif kind == 'missing_condition':
            new = add('keep') | add('protect')
            stages.update(('plate',) if new else ())
            log.append(dict(entry, action='map: condition in the box kept whatever the plate did; condition: daylight detail '
                                          'restored there; sweep kept out', new=new))
        elif kind == 'damaged_fixture':
            swept = int(facts['sweep_changed'][sub].sum())
            gone = int(facts['structure_gone'][sub].sum())
            swept_gone = int((facts['sweep_changed'][sub] & facts['structure_gone'][sub]).sum())
            numbers = dict(sweep_changed_pixels=swept, structure_missing_pixels=gone)
            if gone >= units.area(1) and swept_gone >= .3 * gone:
                new = add('protect')
                stages.update(('sweep',) if new else ())
                log.append(dict(entry, action='sweep kept out (the sweep had erased kept structure here)', new=new, **numbers))
            elif gone >= units.area(8):
                if any(_overlaps(box, s['box']) for s in adjustments['spots']):
                    log.append(dict(entry, action='no new spot tile: one already covers this place', **numbers))
                else:
                    wanted.append((d.get('source') != 'operator', -gone, entry, numbers, d))
            elif swept >= max(units.area(.5), .01 * area):
                new = add('protect')
                stages.update(('sweep',) if new else ())
                log.append(dict(entry, action='sweep kept out (the sweep had changed this place)', new=new, **numbers))
            else:
                log.append(dict(entry, action='no stage change: the daylight photo shows no kept structure missing here', **numbers))
        else:
            log.append(dict(entry, action='recorded: no stage can fix this kind'))
    # Spot tiles cost a generation each: the operator's places first, then the largest missing structure.
    for _, _, entry, numbers, d in sorted(wanted, key=lambda row: row[:2]):
        if any(_overlaps(entry['box'], s['box']) for s in adjustments['spots']):
            log.append(dict(entry, action='no new spot tile: one already covers this place', **numbers))
        elif spots_now >= min(spots_room, MAX_SPOTS_PER_ROUND):
            log.append(dict(entry, action=f'not fixed this round: at most {MAX_SPOTS_PER_ROUND} spot tiles a round and '
                                          f'{max(0, spots_room)} generations left', **numbers))
        else:
            adjustments['spots'].append(dict(entry, keep=(d.get('note') or 'the fixture the daylight photo shows here')[:200]))
            spots_now += 1
            stages.add('tiles')
            log.append(dict(entry, action='clear: spot tile with the fixture named in the prompt', new=True, **numbers))
    order = ('tiles', 'plate', 'condition', 'sweep', 'compose')
    first = min((order.index(s) for s in stages), default=None)
    return ([] if first is None else list(order[first:])), log


# ---------------------------------------------------------------- the stage

def _facts(a, lot):
    """Small full-frame masks the adjustment rules need (read fresh after every rerun)."""
    from . import mapping
    daylight = c.read(a.daylight)
    slab = c.read(a.out / 'slab.png')
    swept = cv.imread(str(a.out / 'sweep_rgba.png'), cv.IMREAD_UNCHANGED)[..., 3] > 0
    kept_evidence = np.zeros(lot.shape, bool)
    for k in ('loose_fixture', 'colour_blob', 'bright_blob', 'pole', 'light_pole', 'wire', 'edge'):
        kept_evidence |= c.read_mask(a.out / f'work/map/{k}.png')
    kept_evidence &= ~c.read_mask(a.out / 'work/map/vehicle.png')
    lab_d = cv.cvtColor(cv.GaussianBlur(daylight, (0, 0), 1.5), cv.COLOR_BGR2LAB).astype(np.int16)
    lab_s = cv.cvtColor(cv.GaussianBlur(slab, (0, 0), 1.5), cv.COLOR_BGR2LAB).astype(np.int16)
    differs = np.abs(lab_d - lab_s).sum(axis=2) > 28
    del mapping
    # Only bodies count (a corral, a sign, a pad): a spot tile cannot be trusted to redraw a thin wire, and
    # asking for one where a wire fades risks bringing back whatever the clear removed beside it.
    units = c.Units(lot.shape[1])
    gone = kept_evidence & differs & lot
    gone &= c.dilate(c.erode(gone, units.pm(.9)), units.pm(.9))
    return dict(lot=lot, sweep_changed=swept, structure_gone=gone)


def _sheet(folder: Path, defects, plant_row, scale=.62):
    """Original | daylight | slab as shown | slab with the reviewer's boxes (green: the planted control)."""
    names = ('original.png', 'daylight.png', 'slab_shown.png', 'slab.png')
    ims = [cv.imread(str(folder / n)) for n in names]
    marked = ims[3].copy()
    for d in defects or []:
        x0, y0, x1, y1 = d['box']
        colour = (0, 200, 0) if d.get('control') else (0, 0, 255)
        cv.rectangle(marked, (x0, y0), (x1, y1), colour, 2)
        cv.putText(marked, d['kind'], (x0, max(14, y0 - 4)), cv.FONT_HERSHEY_SIMPLEX, .5, colour, 1, cv.LINE_AA)
    if plant_row:
        x0, y0, x1, y1 = plant_row['box']
        cv.rectangle(ims[2], (x0, y0), (x1, y1), (0, 200, 0), 1)
    ims[3] = marked
    row = np.hstack([cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA) for im in ims])
    c.write_jpeg(folder / 'sheet.jpg', row, 90)


def _operator(text: str) -> dict:
    """`KIND:X0,Y0,X1,Y1[:NOTE]` from the command line as a finding."""
    kind, box, *note = text.split(':', 2)
    return dict(kind=kind.strip(), box=[int(v) for v in box.split(',')], note=(note[0] if note else ''), source='operator')


def run(a, progress, rerun) -> dict:
    """Review rounds. `rerun(stages)` runs the named stages again, each in its own bounded subprocess."""
    units = c.Units(c.read(a.lot, cv.IMREAD_GRAYSCALE).shape[1], a.scale)
    lot = c.read_mask(a.lot)
    dest = a.out / 'review'
    dest.mkdir(parents=True, exist_ok=True)
    focus = []
    for text in a.focus or []:
        name, _, box = text.partition(':')
        focus.append((name.strip().replace(' ', '_'), [int(v) for v in box.split(',')]))
    plan = dest / 'regions.json'
    if plan.exists():
        regs = c.load(plan)
    else:
        regs = regions(lot, c.read_class_map(a.out / 'map.png'), focus)
        c.dump(plan, regs)
    state_path = dest / 'state.json'
    state = c.load(state_path) if state_path.exists() else dict(calls=0, rounds={}, fixes=[], operator_findings_used=False)
    if (dest / 'verdicts.json').exists():
        # A finished check is not repeated when a later run passes through this stage again (delete
        # review/verdicts.json to review again); the verdict table is rebuilt from what is on disk.
        history = {r['name']: [c.load(p) for p in sorted((dest / r['name']).glob('round*/verdict.json'))] for r in regs}
        # A finding the operator adds after the check (from looking at the crops) is applied as one more fix
        # step. It costs no review call and is marked in the fix log as not independently reviewed.
        used = {(row.get('kind'), row.get('note')) for fix in state.get('fixes', []) for row in fix['log']
                if row.get('source') == 'operator'}
        fresh = [f for f in map(_operator, a.finding or []) if (f['kind'], f['note']) not in used]
        if fresh:
            from . import clear
            adjustments = load_adjustments(a.out)
            room = a.max_generations - clear.count_generations(a.out / 'work/tiles')
            before = c.read(a.out / 'slab.png')
            stages, log = adjust([dict(f, round='after the check') for f in fresh], adjustments, _facts(a, lot), units, room)
            c.dump(a.out / 'work/adjustments.json', adjustments)
            fix = dict(round='after the check (operator findings, not independently reviewed)', reported=len(fresh),
                       stages=stages, log=log)
            if stages:
                progress.note('check', f'{len(fresh)} operator findings after the check -> rerun {stages}')
                rerun(stages)
                fix['slab_pixels_changed'] = int(np.any(before != c.read(a.out / 'slab.png'), axis=2).sum())
            state.setdefault('fixes', []).append(fix)
            c.dump(state_path, state)
        return summarise(a, regs, history, state)
    adjustments = load_adjustments(a.out)
    rng = np.random.default_rng(56)

    def calls_used():
        return len(list(dest.glob('r*/round*/cli.json')))

    def review_one(region, rnd):
        folder = dest / region['name'] / f'round{rnd}'
        verdict = folder / 'verdict.json'
        if verdict.exists():
            return c.load(verdict)
        folder.mkdir(parents=True, exist_ok=True)
        x0, y0, x1, y1 = region['box']
        sub = np.s_[y0:y1, x0:x1]
        slab = c.read(a.out / 'slab.png')[sub]
        daylight = c.read(a.daylight)[sub]
        cm = c.read_class_map(a.out / 'map.png')[sub]
        lines = c.read_mask(a.out / 'work/map/paint_line.png')[sub]
        avoid = np.zeros(cm.shape, bool)
        for f in region['focus']:
            fx0, fy0, fx1, fy1 = f['box']
            avoid[max(0, fy0 - y0):max(0, fy1 - y0), max(0, fx0 - x0):max(0, fx1 - x0)] = True
        earlier = [c.load(p)['plant']['kind'] for p in sorted((dest / region['name']).glob('round*/verdict.json'))
                   if c.load(p).get('plant')]
        order = [PLANTS[(int(region['id'][1:]) + rnd + i) % 3] for i in range(3)]
        order.sort(key=lambda k: k in earlier)          # a kind this region has not had yet goes first
        planted = None
        for kind in order:
            got = plant(kind, slab, daylight, cm, avoid, units, rng, lines)
            if got is not None:
                planted = dict(kind=kind, box=[int(v) for v in got[1]], what=got[2])
                shown = got[0]
                break
        if planted is None:
            shown = slab
        c.write(folder / 'original.png', c.read(a.original)[sub])
        c.write(folder / 'daylight.png', daylight)
        c.write(folder / 'slab.png', slab)
        c.write(folder / 'slab_shown.png', shown)
        c.write(folder / 'lot.png', (lot[sub].astype(np.uint8) * 255))
        del slab, daylight, cm
        h, w = shown.shape[:2]
        record = codex(folder, [folder / 'original.png', folder / 'daylight.png', folder / 'slab_shown.png', folder / 'lot.png'],
                       INSTRUCTION.format(w=w, h=h))
        text = (folder / 'message.txt').read_text(errors='replace') if (folder / 'message.txt').exists() else ''
        defects = parse(text, w, h)
        row = dict(region=region['name'], round=rnd, box=region['box'], plant=planted, call=record,
                   slab_sha256=c.sha(a.out / 'slab.png'))
        if defects is None:
            row.update(status='no readable reply', counted=False, defects=[], control_caught=False)
        else:
            for d in defects:
                d['control'] = bool(planted and matches(d['box'], planted['box'], units))
            caught = any(d['control'] for d in defects) if planted else None
            real = [d for d in defects if not d['control']]
            row.update(defects=defects, control_caught=caught,
                       control_kind_named=bool(planted and any(d['control'] and d['kind'] in EXPECTED[planted['kind']] for d in defects)),
                       counted=bool(caught) if planted else False,
                       status=('control missed' if planted and not caught else 'no control could be planted' if not planted
                               else 'defects' if real else 'pass'))
        _sheet(folder, row['defects'], planted)
        c.dump(verdict, row)
        return row

    history = {r['name']: [c.load(p) for p in sorted((dest / r['name']).glob('round*/verdict.json'))] for r in regs}
    todo = [r for r in regs]
    for rnd in range(1, a.review_rounds + 1):
        batch = []
        for r in todo:
            have = len(history[r['name']])
            if have >= rnd:
                continue                                  # done in an earlier run of this stage
            if calls_used() + len(batch) >= a.review_calls:
                break
            batch.append(r)
        if batch:
            progress.note('check', f'round {rnd}: {len(batch)} regions, {calls_used()} review calls used so far')
            with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
                for r, row in zip(batch, pool.map(lambda r: review_one(r, rnd), batch)):
                    history[r['name']].append(row)
        latest = {name: rows[-1] for name, rows in history.items() if rows}
        # Reported defects (control excluded), in full-frame coordinates.
        found = []
        for r in regs:
            row = latest.get(r['name'])
            if not row or row['round'] != rnd:
                continue
            for d in row['defects']:
                if d['control']:
                    continue
                x0, y0 = r['box'][:2]
                found.append(dict(d, box=[d['box'][0] + x0, d['box'][1] + y0, d['box'][2] + x0, d['box'][3] + y0],
                                  region=r['name'], region_box=r['box'], round=rnd))
        if not state['operator_findings_used']:
            found.extend(dict(f, round=rnd) for f in map(_operator, a.finding or []))
            state['operator_findings_used'] = True
        missed = [r for r in regs if latest.get(r['name']) and latest[r['name']]['round'] == rnd and not latest[r['name']]['counted']]
        if rnd == a.review_rounds:
            break
        from . import clear
        room = a.max_generations - clear.count_generations(a.out / 'work/tiles')
        before = c.read(a.out / 'slab.png')
        stages, log = adjust(found, adjustments, _facts(a, lot), units, room)
        c.dump(a.out / 'work/adjustments.json', adjustments)
        fix = dict(round=rnd, reported=len(found), stages=stages, log=log)
        changed_regions = set()
        if stages:
            progress.note('check', f'round {rnd}: {len(found)} reported defects -> rerun {stages}')
            rerun(stages)
            after = c.read(a.out / 'slab.png')
            diff = np.any(before != after, axis=2)
            fix['slab_pixels_changed'] = int(diff.sum())
            for r in regs:
                x0, y0, x1, y1 = r['box']
                if diff[y0:y1, x0:x1].sum() >= units.area(.5):
                    changed_regions.add(r['name'])
            del after, diff
        del before
        state['fixes'].append(fix)
        c.dump(state_path, state)
        # Next round: regions whose slab changed after a report, and regions whose control was missed.
        todo = [r for r in regs if (r['name'] in changed_regions and any(_overlaps(d['box'], r['box']) for d in found))
                or r in missed]
        if not todo:
            break
    state['calls'] = calls_used()
    c.dump(state_path, state)
    return summarise(a, regs, history, state)


def summarise(a, regs, history, state) -> dict:
    """Region verdicts, planted-defect catch rate and the fix log, written to review/verdicts.json."""
    dest = a.out / 'review'
    table, planted, caught, by_kind = [], 0, 0, {}
    for r in regs:
        rows = history.get(r['name'], [])
        for row in rows:
            if row.get('plant'):
                k = row['plant']['kind']
                by_kind.setdefault(k, dict(planted=0, caught=0))
                by_kind[k]['planted'] += 1
                planted += 1
                if row.get('control_caught'):
                    by_kind[k]['caught'] += 1
                    caught += 1
        counted = [row for row in rows if row.get('counted')]
        last = counted[-1] if counted else None
        if not rows:
            verdict = 'not reviewed: review-call budget used up'
        elif last is None:
            verdict = 'no counted review: the planted control was missed every time'
        elif last is not rows[-1]:
            verdict = f'{last["status"]} in round {last["round"]}; a later review did not count (control missed)'
        else:
            verdict = last['status']
        table.append(dict(region=r['name'], box=r['box'], focus=[f['name'] for f in r['focus']], rounds=len(rows),
                          counted_rounds=len(counted), verdict=verdict,
                          open_defects=[d for d in (rows[-1]['defects'] if rows else []) if not d['control']],
                          per_round=[dict(round=row['round'], status=row['status'], control=row.get('plant', {}) and row['plant']['kind'],
                                          control_caught=row.get('control_caught'),
                                          reported=sum(1 for d in row['defects'] if not d['control'])) for row in rows]))
    out = dict(review_calls_used=len(list(dest.glob('r*/round*/cli.json'))), review_call_budget=a.review_calls,
               reviewer='GPT vision through the Codex login (codex exec, read-only)', regions=len(regs),
               planted=planted, caught=caught, catch_rate=round(caught / planted, 3) if planted else None, by_control=by_kind,
               verdicts={k: sum(1 for t in table if t['verdict'] == k) for k in sorted({t['verdict'] for t in table})},
               fixes=state.get('fixes', []), table=table)
    c.dump(dest / 'verdicts.json', out)
    return {k: v for k, v in out.items() if k not in ('table', 'fixes')}
