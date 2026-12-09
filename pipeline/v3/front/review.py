"""Independent stage review: full-size before/after crop pairs judged by GPT through the Codex login.

The reviewer never fixes anything and the fixer never grades itself. Each pair shows the
stage's input crop on the left and its result on the right at the photo's own scale; the
reviewer returns a verdict and a list of defects with pixel boxes, which are mapped back
to the photo frame and drawn on a full-size sheet for a human (or the fixer) to check.
"""
from __future__ import annotations

from inspect import signature
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pipeline.v3.cleanslate.concrete import dilate
from pipeline.v3.judge.codex import Codex

from .common import Run, dump, image, load, mask, write

PANEL = (736, 700)   # one crop; a pair sheet stays under the model's 768 px short side, so no downscale
RULES = ('Rules of the edit: vehicles on the property are removed whole, with their shadows; people are removed '
         'everywhere in the frame (the public sidewalk and the street included), with their shadows and what they carry; '
         'donation bins, drop boxes and traffic cones are temporary and are removed wherever they stand; '
         'permanent things stay exactly as they are (buildings, signs and their text, poles, wires, hydrants, utility '
         'boxes, curbs, wheel stops, grass islands, manhole covers and drains, cracks, patches and stains); vehicles on '
         'the public street stay; apart from a removed person or object and its shadow, the public street and the '
         'public sidewalk must be untouched; dusk to daylight is allowed; nothing physical may change.')
# What each stage is meant to do, so the reviewer does not judge a stage by a later stage's job.
PAINT = (' Painted stall lines, arrows, hatching and symbols on the lot are removed on purpose here (a later stage '
         'paints the layout again): never list missing paint as a defect.')
SCOPE = dict(
    daylight=('This stage changes the light only: dusk to daylight over the whole frame, street and sidewalk included, '
              'so a brighter or more neutral surface is not a defect. Vehicles and people are meant to stay at this '
              'stage (a later stage removes them): never list one as retained. Nothing physical may change.'),
    outline=('This stage only draws the lot outline. Nothing is removed yet; vehicles and people are still in the photo.'),
    masks=RULES + ' This stage only marks things; nothing is removed yet.',
    clear=RULES + PAINT,
    condition=RULES + PAINT,
)
BRIEF = dict(
    daylight=('LEFT is the original dusk photo. RIGHT is its daylight conversion, same frame. List every defect in RIGHT: '
              'lamp light pools or warm glow left on pavement or walls; signs, windows or lamps still glowing; orange, '
              'sodium or pink sunset colour cast; halos, dark or bright bands along edges; blur, smearing or doubled edges; '
              'an unnatural sky or sky edge; and any building, sign, lettering, pole, wire, tree, vehicle, person, parking '
              'line or pavement mark that moved, changed shape, vanished, appeared or became illegible.'),
    outline=('LEFT is the photo. RIGHT is the same crop with the lot outline: the area inside is tinted magenta and its '
             'edge is a bright line. The outline must enclose only the property\'s drivable pavement (parked cars count as '
             'pavement). It must exclude buildings, storefront walks, public sidewalk, street, grass, landscaped islands and '
             'neighbouring pavement, and follow curbs and walls closely. List every place the outline is wrong: pavement '
             'left out, non-pavement included, an edge more than a few pixels off, a missed island.'),
    masks=('LEFT is the photo. RIGHT is the same crop with masks: red = vehicle or person to remove, blue = its shadow, '
           'green = vehicle or person left in place because it is off the lot, yellow = painted lines, white boxes = '
           'ground features, cyan line = lot edge. List every defect: a vehicle or person on the lot with no red; red on '
           'something that is not a vehicle or person; red that misses part of a vehicle (wheels, mirrors, bumper, roof) '
           'or spills well past it; a clear shadow with no blue; green on something that is actually on the lot; red on '
           'something on the street or public sidewalk; painted lines with no yellow; yellow on things that are not paint.'),
    clear=('LEFT is the daylight photo. RIGHT is the same frame with the lot emptied: vehicles, people, their shadows and '
           'painted lines removed, everything permanent kept. List every defect in RIGHT: remains of a vehicle or person '
           '(partial object, wheels, a sliver at a wall or curb); leftover shadow; leftover paint; smeared, blurry or '
           'plastic-looking pavement; visible seams, tone steps or rectangular patches; a pole, lamp base, sign, hydrant, '
           'box, curb, island or wall that changed, doubled, ghosted or vanished; invented objects, cracks or marks; any '
           'change outside the lot.'),
    condition=('LEFT is the daylight photo. RIGHT is the finished front half: the lot emptied, with the real cracks, '
               'patches and stains of the pavement kept and ground features (manholes, drains, pads) kept. List every '
               'defect in RIGHT: a real crack, patch or stain visible on open pavement in LEFT that is missing in RIGHT; '
               'dark blobs or outlines that are really vehicle shadows or tyre marks pasted back; visible paste edges or '
               'tone-mismatched patches; ground features missing or doubled; remains of vehicles; fixtures changed.'),
)


def panels(shape: tuple[int, int], focus: np.ndarray | None, limit: int,
           weight: np.ndarray | None = None) -> list[tuple[int, int, int, int]]:
    """Full-size windows that tile the focus area once (small overlap), most relevant first."""
    h, w = shape
    if focus is None or not focus.any():
        x, y, bw, bh = 0, 0, w, h
    else:
        x, y, bw, bh = cv.boundingRect(focus.astype(np.uint8))
        pad = 24
        x, y, r, b = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
        bw, bh = r - x, b - y

    def spans(lo, extent, most):
        count = int(np.ceil(extent / most))
        size = min(most, int(np.ceil(extent / count)) + 24)      # 24 px shared between neighbours
        return [(int(v), int(v) + size) for v in np.linspace(lo, lo + extent - size, count)]

    boxes = [(x0, y0, x1, y1) for y0, y1 in spans(y, bh, min(PANEL[1], bh)) for x0, x1 in spans(x, bw, min(PANEL[0], bw))]
    score = weight if weight is not None else focus
    if score is not None and score.any():
        if focus is not None and focus.any():
            boxes = [bx for bx in boxes if focus[bx[1]:bx[3], bx[0]:bx[2]].any()]
        boxes.sort(key=lambda bx: -float(score[bx[1]:bx[3], bx[0]:bx[2]].sum()))
    return boxes[:limit]


def light_sources(source: np.ndarray) -> np.ndarray:
    """Where the dusk photo is lit: the pixels a daylight conversion most often gets wrong."""
    value = cv.cvtColor(source, cv.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    ground = value[value.shape[0] // 3:]
    lit = value >= np.percentile(ground, 98)
    lit[:value.shape[0] // 3] = False          # the sky is replaced, not converted
    return cv.dilate(lit.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(np.float32)


def merge(defects: list[dict]) -> list[dict]:
    """Overlapping pairs report the same defect twice; keep the more severe copy."""
    rank = dict(high=0, medium=1, low=2)
    kept: list[dict] = []
    for row in sorted(defects, key=lambda d: rank.get(d['severity'], 1)):
        x0, y0, x1, y1 = row['box']
        area = max(1, (x1 - x0) * (y1 - y0))
        for other in kept:
            a0, b0, a1, b1 = other['box']
            inter = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
            if inter / min(area, max(1, (a1 - a0) * (b1 - b0))) > .6:
                break
        else:
            kept.append(row)
    return kept


def sheet(left: np.ndarray, right: np.ndarray, box: tuple[int, int, int, int], tag: str, path: Path) -> None:
    x, y, r, b = box
    w, h = r - x, b - y
    canvas = Image.new('RGB', (2 * w + 8, h + 26), '#10151c')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('DejaVuSans.ttf', 14)
    for index, (label, pixels) in enumerate((('LEFT (before)', left), ('RIGHT (result)', right))):
        ox = index * (w + 8)
        canvas.paste(Image.fromarray(pixels[y:b, x:r, ::-1]), (ox, 26))
        draw.text((ox + 4, 5), f'{tag}  {label}  {w}x{h} px', font=font, fill='white')
    ox = w + 8
    for gx in range(0, w, 100):       # ticks give the reviewer RIGHT-panel pixel coordinates
        draw.line((ox + gx, 26, ox + gx, 32), fill='#00e5ff')
        draw.text((ox + gx + 2, 33), str(gx), font=font, fill='#00e5ff', stroke_width=2, stroke_fill='black')
    for gy in range(100, h, 100):
        draw.line((ox, 26 + gy, ox + 6, 26 + gy), fill='#00e5ff')
        draw.text((ox + 8, 26 + gy - 8), str(gy), font=font, fill='#00e5ff', stroke_width=2, stroke_fill='black')
    canvas.save(path, quality=95, subsampling=0)


def outline_view(base: np.ndarray, lot: np.ndarray) -> np.ndarray:
    view = base.copy()
    view[lot] = (view[lot] * .72 + np.asarray((255, 0, 255)) * .28).astype(np.uint8)
    edge = lot & ~(cv.erode(lot.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    view[dilate(edge, 1)] = (0, 255, 255)
    return view


def rim(value: np.ndarray, width: int) -> np.ndarray:
    """A band around a mask's edge: where an outline can be wrong."""
    edge = value & ~(cv.erode(value.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    return dilate(edge, width)


def inputs(run: Run, stage: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Before image, result image, the focus area for a stage and what ranks its panels."""
    masks, clear = run.dir('masks'), run.dir('clear')
    if stage == 'daylight':
        source = image(run.source)
        return source, image(run.base), None, light_sources(source)      # whole frame, lit areas first
    base = image(run.base)
    if stage == 'outline':
        from .masks import lot_files
        # The lot's footprint from the masks stage (vehicle-only pieces dropped, holes under standing
        # objects closed); before that stage has run, the outline tool's own answer.
        settled = next((p for p in (masks / 'footprint.png', masks / 'outline.png') if p.exists()), None)
        outline = mask(settled) if run.done('masks') and settled else mask(lot_files(run)[0])
        band = rim(outline, 40)
        return base, outline_view(base, outline), band, band.astype(np.float32)   # panels with the most edge first
    if stage == 'masks':
        lot = mask(masks / 'lot.png')
        objects = mask(masks / 'body.png') | mask(masks / 'kept_objects.png') | mask(masks / 'paint.png')
        return base, image(masks / 'overlay.png'), dilate(lot | objects, 40), dilate(objects, 6).astype(np.float32)
    edit = mask(clear / 'edit.png')
    result = clear / 'cleared.png' if stage == 'clear' else run.dir('condition') / 'master.png'
    removed = mask(masks / 'envelope.png')
    return base, image(result), dilate(edit, 30), dilate(removed, 6).astype(np.float32) + .02 * edit   # removals first


def review(run: Run, stage: str, round_no: int = 1, *, pairs: int = 12, model: str | None = None,
           effort: str = 'medium', only: list[tuple[int, int, int, int]] | None = None) -> dict:
    """One Codex vision session per six pairs; returns the verdict with defects in photo coordinates.

    ``only`` restricts a later round to the photo boxes an earlier round failed.
    """
    if stage not in BRIEF:
        raise ValueError(f'No review brief for stage {stage}')
    folder = run.out / 'review' / stage / f'round-{round_no}'
    folder.mkdir(parents=True, exist_ok=True)
    before, after, focus, weight = inputs(run, stage)
    if only:
        focus = np.zeros(before.shape[:2], bool)
        for x0, y0, x1, y1 in only:
            focus[max(0, y0):y1, max(0, x0):x1] = True
        weight = None
    every = panels(before.shape[:2], focus, 10 ** 6, weight)
    boxes = every[:pairs]
    write(folder / 'result_full.png', after)
    defects, verdicts, receipts = [], [], []
    wanted = dict(vision_limit=run.limits['vision'], model=model, reasoning_effort=effort, vision_timeout=300)
    accepted = signature(Codex.__init__).parameters       # older backends take fewer settings
    backend = Codex(run.out / 'review', **{k: v for k, v in wanted.items() if k in accepted})
    skipped = 0
    for start in range(0, len(boxes), 6):
        group = boxes[start:start + 6]
        work = folder / f'call-{start // 6 + 1}'
        work.mkdir(exist_ok=True)
        images, tags = [], {}
        for offset, box in enumerate(group):
            tag = f'P{start + offset + 1}'
            path = work / f'{tag}.jpg'
            sheet(before, after, box, tag, path)
            images.append(path)
            tags[tag] = box
        if run.left('vision') < 1 and not (work / 'receipt.json').exists():
            receipts.append(dict(call=work.name, error='vision budget used'))
            skipped += 1
            continue
        prompt = (f'You are an independent photo-retouching reviewer. {SCOPE[stage]}\n{BRIEF[stage]}\n'
                  f'Each attached sheet is one pair with an ID ({", ".join(tags)}); the two panels are the same frame at '
                  'full size. Cyan ticks on the RIGHT panel give pixel coordinates measured from that panel\'s top-left '
                  'corner. Look closely at every part of every pair; small defects matter. Do not use tools. Reply with '
                  'JSON only: {"verdict":"pass" or "fail","grade":integer 0-10 for this stage on these crops,'
                  '"summary":"two sentences","defects":[{"pair":"P1","box":[x0,y0,x1,y1],"severity":"high|medium|low",'
                  '"type":"short label","what":"what is wrong, one sentence"}]}. Boxes are tight, in RIGHT-panel pixels. '
                  'Use "fail" when any high-severity defect exists. An empty defects list means you found nothing wrong.')
        answer, receipt = backend.vision(work, images, prompt)
        receipts.append(dict(call=work.name, exit=receipt.get('exit'), error=receipt.get('error'), session=receipt.get('session')))
        if not answer:
            skipped += 1
            continue
        verdicts.append(dict(call=work.name, verdict=answer.get('verdict'), grade=answer.get('grade'), summary=answer.get('summary')))
        for row in answer.get('defects') or []:
            try:
                x, y, r, b = tags[row['pair']]
                bx = [int(round(float(v))) for v in row['box']][:4]
                width, height = r - x, b - y
                if min(bx[0], bx[2]) >= width:           # measured on the whole sheet, not the right panel
                    bx[0], bx[2] = bx[0] - width - 8, bx[2] - width - 8
                x0, x1 = sorted((min(max(bx[0], 0), width), min(max(bx[2], 0), width)))
                y0, y1 = sorted((min(max(bx[1], 0), height), min(max(bx[3], 0), height)))
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                defects.append(dict(pair=row['pair'], severity=str(row.get('severity', 'medium')).lower(), type=str(row.get('type', ''))[:60],
                                    what=str(row.get('what', ''))[:300], box=[x0 + x, y0 + y, x1 + x, y1 + y]))
            except (KeyError, TypeError, ValueError, IndexError):
                continue
    defects = merge(defects)
    grades = [v['grade'] for v in verdicts if isinstance(v.get('grade'), (int, float))]
    # A pass needs every shown pair answered; unanswered sessions leave the review incomplete.
    verdict = ('no verdict' if not verdicts else 'fail' if any(v['verdict'] != 'pass' for v in verdicts)
               else 'incomplete' if skipped else 'pass')
    marked = Image.fromarray(after[:, :, ::-1])
    draw = ImageDraw.Draw(marked)
    font = ImageFont.truetype('DejaVuSans.ttf', 13)
    colours = dict(high='#ff3050', medium='#ffb020', low='#40d0ff')
    for index, row in enumerate(defects, 1):
        row['id'] = index
        colour = colours.get(row['severity'], '#ffb020')
        draw.rectangle(row['box'], outline=colour, width=2)
        draw.text((row['box'][0] + 2, max(0, row['box'][1] - 15)), str(index), font=font, fill=colour, stroke_width=2, stroke_fill='black')
    marked.save(folder / 'defects_marked.png', compress_level=3)
    result = dict(stage=stage, round=round_no, reviewer='GPT via Codex login' + (f' ({model})' if model else ''),
                  verdict=verdict, grade=min(grades) if grades else None, calls=verdicts, receipts=receipts,
                  panels_total=len(every), panels_shown=len(boxes), sessions_unanswered=skipped,
                  pairs={f'P{i + 1}': list(b) for i, b in enumerate(boxes)}, defects=defects)
    dump(folder / 'review.json', result)
    return dict(verdict=verdict, grade=result['grade'], defects=len(defects),
                high=sum(d['severity'] == 'high' for d in defects), panels_shown=len(boxes), panels_total=len(every))
