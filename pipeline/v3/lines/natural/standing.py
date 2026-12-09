"""Standing objects on the pavement as a layer above the paint: lamp poles and bases, sign posts and footings,
bollards, cart corrals, utility boxes and anything else standing on the lot.

Command: python -m pipeline.v3.lines.natural objects --slab slab.png --original original.jpg --lot lot.png
         --camera loop.json --out DIR [--map slab_map.png] [--workers 5]
1. GPT lists every standing object on ticked tiles of the slab (the slab class map is drawn as a faint hint).
2. GPT outlines each object on a zoomed ticked crop, base (the part on the ground) and body separately.
3. The code snaps each outline to the object's edges (GrabCut inside the outline, pavement outside) and
   softens the edge. A base is grown by 3 inches on the ground, so paint stops short of it and never crosses.
Writes DIR/objects.json (per object: type, parts, ground point) and DIR/objects_alpha.png (0-255).
"""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from . import pick
from .ground import Ground, boost

BASE_GAP_FT = .25          # paint stops this far short of any base

INVENTORY = '''These images are tiles of a drone photo of a parking lot after the cars were removed (image 1: the
cleaned photo, image 2: the same tile of the ORIGINAL photo, colour-boosted). Ticks are full-resolution photo pixel
coordinates. Make a complete inventory of every object that STANDS on the pavement or on its curbs/islands and
rises above the ground: light (lamp) poles with their concrete bases, the pylon sign post and its footing,
bollards, cart corrals (each corral is one object), the utility/transformer box, hydrants, trash cans, benches,
sign posts, planters, trees in pits. Ignore cars, people, paint, manholes, cracks, buildings and shadows.
For each object give a box that covers the whole visible object from its top to its foot (include the base), and
the point where it meets the ground (centre of its foot). Include objects cut by the tile edge.
Output: {"objects": [{"type": "lamp|sign_post|bollard|corral|utility_box|hydrant|trash_can|bench|post|other",
"box": [x0, y0, x1, y1], "ground": [x, y], "note": ""}]}'''

OUTLINE = '''Image 1 is a zoomed crop of a cleaned drone photo of a parking lot; image 2 is the same crop of the
original photo. Ticks are full-resolution photo pixel coordinates. The object near the centre is a {typ} (its
ground point is about ({gx:.0f}, {gy:.0f})). Outline it so parking paint can be drawn BEHIND it.
Give polygons of points placed exactly on the object's visible edge, clockwise, 8-40 points each:
 - "base": the part that sits on the ground (concrete base, footing, foot plate, the box itself for a utility box,
   the whole bollard). Its lowest edge is where it meets the pavement.
 - "body": the parts above the base (pole shaft up to the top of the crop, sign panel, corral bars and frame).
   For thin parts (pole shaft, corral bars) put points on both edges so the polygon is as thin as the part.
   For a cart corral give one polygon per bar group if needed; never include the pavement seen between bars.
Leave out shadows on the ground. If a part does not exist, give an empty list.
Output: {{"base": [[[x, y], ...], ...], "body": [[[x, y], ...], ...], "hidden_base": false, "note": ""}}
Set "hidden_base" true if image 2 shows that the base was hidden (behind a vehicle) in the original photo.'''


def tiles(lot, size=(1500, 950), overlap=160):
    ys, xs = np.where(lot > 0); x0, x1, y0, y1 = xs.min(), xs.max(), max(0, ys.min() - 250), ys.max()
    out = []
    for ty in range(y0, y1, size[1] - overlap):
        for tx in range(x0, x1, size[0] - overlap):
            b = (tx, ty, min(tx + size[0], lot.shape[1]), min(ty + size[1], lot.shape[0]))
            if (lot[b[1]:b[3], b[0]:b[2]] > 0).mean() > .03: out.append(b)
    return out


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.


def dedupe(objs):
    out = []
    for o in sorted(objs, key=lambda o: -(o['box'][2] - o['box'][0]) * (o['box'][3] - o['box'][1])):
        g = np.asarray(o['ground'], float)
        dup = next((q for q in out if (q['type'] == o['type'] or 'other' in (q['type'], o['type'])) and
                    (_iou(q['box'], o['box']) > .3 or np.linalg.norm(np.asarray(q['ground']) - g) < 25)), None)
        if dup is None: out.append(dict(o))
        else: dup.setdefault('seen', 1); dup['seen'] += 1
    return out


def snap_mask(img, polys, box, iters=4):
    """Object mask in `box` from GPT polygons: polygon interior is probably object, a band outside is pavement;
    GrabCut settles the edge; then the edge is softened. Returns float32 alpha for the box."""
    x0, y0, x1, y1 = box; c = img[y0:y1, x0:x1]
    poly = np.zeros(c.shape[:2], np.uint8)
    for p in polys:
        q = np.round(np.asarray(p, float) - [x0, y0]).astype(np.int32)
        if len(q) >= 3: cv.fillPoly(poly, [q], 1)
    if poly.sum() < 6: return np.zeros(c.shape[:2], np.float32)
    k = max(3, int(round(.06 * np.sqrt(poly.sum()))) | 1)
    gc = np.full(c.shape[:2], cv.GC_BGD, np.uint8)
    grow = cv.dilate(poly, np.ones((k, k), np.uint8)); shrink = cv.erode(poly, np.ones((3, 3), np.uint8))
    gc[grow > 0] = cv.GC_PR_BGD; gc[poly > 0] = cv.GC_PR_FGD; gc[shrink > 0] = cv.GC_PR_FGD
    core = cv.erode(poly, np.ones((k, k), np.uint8))
    gc[core > 0] = cv.GC_FGD
    try:
        bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv.grabCut(c, gc, None, bg, fg, iters, cv.GC_INIT_WITH_MASK)
        m = np.isin(gc, (cv.GC_FGD, cv.GC_PR_FGD)).astype(np.uint8)
        if m.sum() < .35 * poly.sum(): m = poly          # GrabCut lost the object: keep the outline
    except cv.error:
        m = poly
    m = m & grow
    return cv.GaussianBlur(m.astype(np.float32), (0, 0), .8)


def outline_jobs(slab_b, orig_b, objs, folder):
    jobs = []
    for i, o in enumerate(objs):
        x0, y0, x1, y1 = o['box']; w, h = x1 - x0, y1 - y0; m = max(24, int(.25 * max(w, h)))
        box = (x0 - m, y0 - m, x1 + m, y1 + m); side = max(box[2] - box[0], box[3] - box[1])
        scale = float(np.clip(900 / side, 1., 8.)); step = next(s for s in (5, 10, 20, 25, 50, 100, 200) if side / s <= 14)
        a = pick.crop_card(slab_b, box, scale, step, folder / f'o{i:02d}_slab.jpg')
        b = pick.crop_card(orig_b, box, scale, step, folder / f'o{i:02d}_orig.jpg')
        o['crop'] = list(box)
        jobs.append((i, [a, b], OUTLINE.format(typ=o['type'].replace('_', ' '), gx=o['ground'][0], gy=o['ground'][1]),
                     folder / f'o{i:02d}.answer.txt'))
    return jobs


def alpha(slab, objs, ground):
    """Whole-photo standing-objects alpha (float32 0-1); bases grown by BASE_GAP_FT on the ground."""
    out = np.zeros(slab.shape[:2], np.float32)
    for o in objs:
        if not o.get('parts'): continue
        x0, y0, x1, y1 = o['crop']; x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(slab.shape[1], x1), min(slab.shape[0], y1)
        box = (x0, y0, x1, y1)
        for part in ('base', 'body'):
            polys = [p for p in o['parts'].get(part, []) if len(p) >= 3]
            if not polys: continue
            a = snap_mask(slab, polys, box)
            if part == 'base':
                lo, hi = ground.ppf(np.asarray([o['ground']], float))
                r = max(1, int(round(BASE_GAP_FT * float(hi[0]))))
                a = cv.dilate(a, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
            out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], a)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog='natural objects', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--slab', type=Path, required=True); p.add_argument('--original', type=Path, required=True)
    p.add_argument('--lot', type=Path, required=True); p.add_argument('--camera', type=Path, required=True)
    p.add_argument('--map', type=Path); p.add_argument('--workers', type=int, default=5)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--stage', choices=('all', 'inventory', 'outline', 'alpha'), default='all')
    a = p.parse_args(argv)
    from .render import read_mask
    slab = cv.imread(str(a.slab)); orig = cv.imread(str(a.original)); lot = read_mask(a.lot, slab.shape)
    g = Ground.load(a.camera); out = a.out; (out / 'picks').mkdir(parents=True, exist_ok=True)
    slab_b, orig_b = boost(slab, 1.3, 1.05), boost(orig)
    inv_path = out / 'inventory.json'
    if a.stage in ('all', 'inventory') or not inv_path.exists():
        jobs = []
        for k, b in enumerate(tiles(lot)):
            ia = pick.crop_card(slab_b, b, .95, 100, out / 'picks' / f't{k:02d}_slab.jpg')
            ib = pick.crop_card(orig_b, b, .95, 100, out / 'picks' / f't{k:02d}_orig.jpg')
            jobs.append((k, [ia, ib], INVENTORY, out / 'picks' / f't{k:02d}.answer.txt'))
        res = pick.ask_many(jobs, a.workers)
        objs = []
        for k, (ans, rec) in sorted(res.items()):
            for o in (ans or {}).get('objects', []):
                try:
                    o = dict(o, box=[float(v) for v in o['box']], ground=[float(v) for v in o['ground']], tile=k)
                except (KeyError, TypeError, ValueError): continue
                if (lot[int(np.clip(o['ground'][1], 0, lot.shape[0] - 1)), int(np.clip(o['ground'][0], 0, lot.shape[1] - 1))] == 0
                        and cv.dilate(lot, np.ones((61, 61), np.uint8))[int(np.clip(o['ground'][1], 0, lot.shape[0] - 1)),
                                                                        int(np.clip(o['ground'][0], 0, lot.shape[1] - 1))] == 0):
                    continue           # stands off the lot: its paint is not ours
                objs.append(o)
        objs = dedupe(objs)
        for i, o in enumerate(objs): o['id'] = f'O{i + 1}'; o['box'] = [int(round(v)) for v in o['box']]
        inv_path.write_text(json.dumps(dict(objects=objs, calls={k: r[1].get('session_id') for k, r in res.items()}), indent=1))
        print('inventory:', len(objs), 'objects')
    objs = json.loads(inv_path.read_text())['objects']
    if a.stage in ('all', 'outline'):
        res = pick.ask_many(outline_jobs(slab_b, orig_b, objs, out / 'picks'), a.workers)
        for i, o in enumerate(objs):
            ans = res.get(i, (None, {}))[0] or {}
            o['parts'] = {k: [[[float(x), float(y)] for x, y in poly] for poly in ans.get(k, []) if isinstance(poly, list)]
                          for k in ('base', 'body')}
            o['hidden_base'] = bool(ans.get('hidden_base')); o['note'] = ans.get('note', o.get('note', ''))
        inv_path.write_text(json.dumps(dict(objects=objs), indent=1))
    if a.stage in ('all', 'alpha', 'outline'):
        for i, o in enumerate(objs):
            if 'crop' not in o:
                x0, y0, x1, y1 = o['box']; m = max(24, int(.25 * max(x1 - x0, y1 - y0))); o['crop'] = [x0 - m, y0 - m, x1 + m, y1 + m]
        al = alpha(slab, objs, g)
        cv.imwrite(str(out / 'objects_alpha.png'), (np.clip(al, 0, 1) * 255).round().astype(np.uint8))
        (out / 'objects.json').write_text(json.dumps(dict(objects=objs, base_gap_ft=BASE_GAP_FT), indent=1))
        print('objects alpha:', int((al > .5).sum()), 'px')


if __name__ == '__main__':
    main()
