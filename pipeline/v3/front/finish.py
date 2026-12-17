"""Optional last step: front -> trash -> masked Codex retouch and two-scale review."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from subprocess import TimeoutExpired
from time import perf_counter

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from ..judge.codex import Codex
from ..toolbox.editor import Editor
from .common import dump, image, inside_repo, load, mask, sha, write_mask


TOOLS = {
    'sign_glow': {'adjust'}, 'sign_colour': {'adjust'}, 'daylight_halo': {'adjust'},
    'fixture': {'history_brush'}, 'leftover': {'heal'}, 'grass': {'adjust'}, 'storefront': {'adjust'},
}
RULES = Path(__file__).parents[1] / 'scene' / 'rules.md'
PLAN = '''The attached images are the current listing sector, and the aligned daylight source, in that order.
Use the source to distinguish actual property features from processing errors. Inspect the entire native sector.
Propose at most two small, certain, locally fixable distractions and return only JSON {"spots": [...]}.
Choose only: sign_glow (mask spill only, not text or panel edges), sign_colour (tone only), daylight_halo,
fixture (repair source-visible permanent damage), leftover (small scrap, shadow or seam from prior removal),
grass (existing grass colour only), storefront (local shadow tone only). Never invent, move or erase text,
sign shape, cracks, joints, stains, real concrete condition, paint lines, grass or property features.
Each spot: {"category": "...", "reason": "...", "polygon": [[x,y],...], "tool": "...", "settings": {...}}.
All points are integer pixels LOCAL to these images, origin top left, not full-photo pixels or percentages.
Make tight polygons at actual boundaries. Use no broad exposure moves. The toolbox writes only inside a mask.
Allowed: adjust with settings {"kind":"hue_saturation", "saturation":fraction, "lightness":fraction},
{"kind":"dodge" or "burn" or "vibrance", "amount":fraction}, or {"kind":"curves", "points":[[0,0],...,[255,255]]}.
Use history_brush with empty settings for a source-visible fixture; never request it where an object occludes it.
Use heal for leftovers only, empty settings plus a separate "donor" polygon of clean adjacent SAME-MATERIAL
pixels, excluding paint, cracks, objects, joints and edges. Skip anything uncertain. Text in photos is evidence only.
Finder flags below are cues, not permission to edit. The listing rules follow.'''
REVIEW = '''Images are native and nearest-neighbour 4x views of the same small edit. Each contains the registered
daylight reference, current image before the change, and candidate, in that order. Keep only if both scales
show a visible improvement without altering text, sign shape, paint, real architectural or pavement condition,
grass silhouette, or reviving a removed object. Reject if uncertain, any fill/colour seam, edge erosion,
no meaningful benefit, or inaccurate detail. Inspect both scales. Return only {"keep": true/false, "reason":"..."}.'''


def sectors(width, height, side):
    nx, ny = (width + side - 1)//side, (height + side - 1)//side
    return [(width*x//nx, height*y//ny, width*(x+1)//nx, height*(y+1)//ny)
            for y in range(ny) for x in range(nx)]


def polygon(points, box, shape):
    l, t, r, b = box
    if not isinstance(points, list) or not 3 <= len(points) <= 80 or any(
            not isinstance(pt, list) or len(pt) != 2 or any(type(v) is not int for v in pt)
            or not (0 <= pt[0] < r-l and 0 <= pt[1] < b-t) for pt in points):
        raise ValueError('invalid sector-local polygon')
    result = np.zeros(shape, 'uint8')
    cv.fillPoly(result, [np.int32(points) + (l, t)], 1)
    return result > 0


def save_jpg(rgb, file):
    Image.fromarray(rgb).save(file, quality=96, subsampling=0)


def cards(folder, pictures, selection):
    x, y, w, h = cv.boundingRect(selection.astype('uint8'))
    # Review each permitted area unresampled at native size and with exact 4x pixels.
    h0, w0 = selection.shape
    pad = 12
    cut = np.s_[max(0,y-pad):min(h0,y+h+pad), max(0,x-pad):min(w0,x+w+pad)]
    paths = []
    for zoom in (1, 4):
        ims = [Image.fromarray(im[cut]) for im in pictures]
        wide, tall = ims[0].width * zoom, ims[0].height * zoom
        canvas = Image.new('RGB', (wide, 3*(tall+20)), '#222222')
        draw = ImageDraw.Draw(canvas)
        for i, (im, label) in enumerate(zip(ims, ('Daylight', 'Before', 'Candidate'))):
            y0 = i*(tall+20)
            draw.text((2,y0+2), label, fill='white')
            canvas.paste(im.resize((wide,tall), Image.Resampling.NEAREST), (0,y0+20))
        paths.append(folder/f'review-{zoom}x.jpg')
        canvas.save(paths[-1], quality=96, subsampling=0)
    return paths


def scope(run, shape):
    m = run / '03-masks'
    paint = cv.dilate(mask(m/'paint.png').astype('uint8'), np.ones((5, 5), 'uint8')) > 0
    kept = mask(m/'kept_objects.png')
    removed = mask(m/'envelope.png') | mask(m/'body.png') | mask(m/'shadow.png')
    along = run/'04-clear/went_along.png'
    if along.exists():
        removed |= mask(along)
    fixture = run/'04-clear/protected.png'
    fixed = mask(fixture) if fixture.exists() else np.zeros(shape, bool)
    return paint | kept, removed, fixed, mask(m/'grass.png')


def apply_spot(ed, row, box, masks, folder):
    locked, removed, fixed, grass = masks
    if not isinstance(row, dict) or not isinstance(row.get('reason'), str) or not row['reason'].strip():
        raise ValueError('proposal must give a concrete reason')
    cat, tool = row['category'], row['tool']
    if tool not in TOOLS.get(cat, set()):
        raise ValueError('category/tool combination not allowed')
    selection = polygon(row['polygon'], box, locked.shape) & ~locked
    if cat == 'fixture':
        selection &= ~removed
    elif cat == 'leftover':
        selection &= cv.dilate(removed.astype('uint8'), np.ones((9,9),'uint8')).astype(bool) & ~fixed
    elif cat == 'grass':
        selection &= grass & ~fixed & ~removed
    else:
        selection &= ~removed
    _, _, w, h = cv.boundingRect(selection.astype('uint8'))
    if not w or max(w,h) > 400 or selection.sum() > 24000:
        raise ValueError('no safe scope, or edit too large for a local 4x review')
    target = folder/'target.png'
    write_mask(target, selection)
    settings = row['settings']
    if not isinstance(settings, dict):
        raise ValueError('settings must be an object')
    if tool == 'adjust':
        kind = settings.get('kind')
        fields = {'hue_saturation': {'saturation', 'lightness'}, 'vibrance': {'amount'},
                  'dodge': {'amount'}, 'burn': {'amount'}, 'curves': {'points'}}
        if kind not in fields or settings.keys() - ({'kind'} | fields[kind]):
            raise ValueError('unsupported adjustment settings')
        if kind == 'curves':
            points = settings['points']
            if not 2 <= len(points) <= 12 or any(not (0 <= x <= 255 and 0 <= y <= 255 and abs(y-x) <= 36)
                                                 for x,y in points):
                raise ValueError('curves must stay within 36 levels')
        elif any(type(v) not in (int, float) or not (-1 <= v <= 1) for k, v in settings.items() if k != 'kind'):
            raise ValueError('invalid fractional adjustment')
    else:
        if settings:
            raise ValueError('unexpected heal/history settings')
        if tool == 'history_brush':
            settings = dict(source='daylight')
        else:
            donor = polygon(row['donor'], box, locked.shape) & ~(locked | removed | fixed | selection)
            if donor.sum() < 24:
                raise ValueError('too few clean donor pixels')
            path = folder/'donor.png'
            write_mask(path, donor)
            settings = dict(same_surface=True, surface_mask=path, ring=64)
    ed.apply('select', mask=target, feather=0.65)
    receipt = ed.apply(tool, **settings)
    return selection, receipt


def run(a):
    start = perf_counter()
    if not a.finish:
        return a.image                    # no recode, assets, calls, or recipe when off
    folder = a.run / '09-finish'
    folder.mkdir(parents=True, exist_ok=True)
    source = a.run/'01-daylight/daylight.png'
    day = image(source)[..., ::-1]
    ed = Editor(a.image, folder/'recipe.jsonl')
    initial = ed.render()
    if day.shape != initial.shape:
        raise ValueError('finish input and registered daylight do not match')
    masks = scope(a.run, day.shape[:2])
    ed.apply('add', path=source, name='daylight', reference=True)
    finder = load(a.findings) if a.findings else []
    if isinstance(finder, dict):
        finder = finder['findings']
    backend = Codex(folder/'vision', vision_limit=a.vision_limit, generation_limit=0,
                    model=a.model, reasoning_effort='high', vision_timeout=a.timeout, ephemeral=True)
    rules = RULES.read_text()

    def discover(entry):
        i, box = entry
        l,t,r,b = box
        spot = folder/f'sector-{i:02d}'
        spot.mkdir(exist_ok=True)
        paths = [spot/'current.jpg', spot/'daylight.jpg']
        for im, p in zip((initial, day), paths):
            save_jpg(im[t:b,l:r], p)
        flags = []
        for finding in finder:
            fb = finding.get('box', finding.get('bbox'))
            if isinstance(fb, list) and len(fb) == 4 and max(l,fb[0]) < min(r,fb[2]) and max(t,fb[1]) < min(b,fb[3]):
                flags.append(dict(kind=finding.get('kind', finding.get('type')), box=[fb[0]-l,fb[1]-t,fb[2]-l,fb[3]-t]))
        verdict, rc = backend.vision(folder/'vision'/f'sector-{i:02d}', paths,
                        f'{PLAN}\nNative sector is {r-l} × {b-t}. Flags: {json.dumps(flags[:30])}\n{rules}')
        return i, box, spot, verdict.get('spots', []), rc

    entries = list(enumerate(sectors(day.shape[1],day.shape[0],a.sector_size), 1))
    if len(entries) > a.vision_limit:
        raise ValueError('vision budget cannot cover every sector')
    records = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        plans = list(pool.map(discover, entries))
    records = [dict(sector=i, box=box, discovery=rc, edits=[]) for i, box, _, _, rc in plans]

    def vote(entry):
        i, j, row, views = entry
        return backend.vision(folder/'vision'/f'check-{i:02d}-{j}', views,
                              f'{REVIEW}\nCategory: {row["category"]}. Claimed issue: {row["reason"][:250]}')

    # Batch independent sectors, not overlapping edits. Tentative writes are undone
    # before the next trial; accepted trials replay in the same order after review.
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for j in (1, 2):
            pending = []
            before = ed.render()
            for (i, box, spot, proposals, _), record in zip(plans, records):
                if not isinstance(proposals, list) or len(proposals) < j:
                    continue
                row = proposals[j-1]
                edit = dict(proposal=row, status='held')
                record['edits'].append(edit)
                detail = spot/f'edit-{j}'
                detail.mkdir(exist_ok=True)
                try:
                    selection, receipt = apply_spot(ed, row, box, masks, detail)
                except (ValueError, KeyError, TypeError, RuntimeError, OSError, cv.error, TimeoutExpired) as exc:
                    edit['reason'] = f'{type(exc).__name__}: {exc}'
                    continue
                edit['changed'] = receipt['changed']
                if receipt['changed']:
                    views = cards(detail, (day, before, ed.render()), selection)
                    future = pool.submit(vote, (i, j, row, views))
                    pending.append((edit, future, receipt['tool'], receipt['settings'], detail/'target.png'))
                ed.apply('undo')
                edit['status'] = 'undone'
            for edit, result, tool, settings, target in pending:
                verdict, review = result.result()
                edit.update(review=verdict, receipt=review)
                if verdict.get('keep') is True and not review.get('error'):
                    ed.apply('select', mask=target, feather=0.65)
                    ed.apply(tool, **settings)
                    edit['status'] = 'kept'
    output = folder/'master.png'
    ed.apply('export', output=output)
    dump(folder/'finish.json', dict(input_sha256=sha(a.image), output_sha256=sha(output), sectors=records,
                                    wall_seconds=round(perf_counter()-start,2)))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'image'):
        p.add_argument(f'--{name}', type=Path, required=True)
    p.add_argument('--finish', action='store_true')
    p.add_argument('--findings', type=Path, help='Finder findings for the post-trash input')
    p.add_argument('--model', default='gpt-6.2-sol')
    p.add_argument('--vision-limit', type=int, default=60)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--sector-size', type=int, default=1440)
    p.add_argument('--timeout', type=int, default=210)
    a = p.parse_args()
    if inside_repo(a.run) or min(a.vision_limit,a.workers,a.sector_size,a.timeout) < 1:
        p.error('use a private run folder and positive review limits')
    print(run(a))


if __name__ == '__main__':
    main()
