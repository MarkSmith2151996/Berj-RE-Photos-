"""Region crops for an independent reviewer, planted mistakes, and scoring.

Command: python -m pipeline.v3.lines.natural review plant --marks marks.json --camera loop.json --lot lot.png
           --seed N --n 6 --out ROUND_DIR   (writes planted_marks.json + plants.json; render the planted marks, then
           apply_image_plants() adds the 'layering' and 'sticker' plants to that render as ROUND_DIR/planted.png)
         python -m pipeline.v3.lines.natural review crops --result final.png --original original.jpg --td TD_DIR
           --camera loop.json --lot lot.png --out ROUND_DIR/crops [--planted planted.png --plants plants.json]
         python -m pipeline.v3.lines.natural review score --round ROUND_DIR --verdicts verdicts.json
           [--marks marks.json --camera loop.json]   (fills the planted line of plants made before it was stored)
         python -m pipeline.v3.lines.natural review diag --result final.png --marks marks.json --camera loop.json
           [--open open_items.json] --out diagnostic.jpg
         python -m pipeline.v3.lines.natural review keycrops --spots spots.json --original original.jpg
           --before before.png --result final.png --out DIR
Each region gets three full-resolution crops: the original (colour-boosted), the top-down drone view of the same
ground, and the result; photo crops carry photo-pixel ticks so a reviewer answers with photo points. Planted
regions are extra regions cut from a re-render with known mistakes; reviewers never see the same area twice.
"""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .ground import Frame, Ground, boost, ticks

CHECKLIST = ['every real marking is present', 'nothing extra is drawn', 'shapes and stripe counts are right',
             'lengths are right', 'colour is right (yellow; blue for handicap and sign zones)',
             'lines go behind poles and posts', 'it looks natural (no seams, no sticker look)',
             'nothing is on buildings or sidewalks']
PLANT_TYPES = ('missing', 'extra', 'colour', 'length', 'layering', 'sticker')


def regions(lot, cols=5, rows=3, min_share=.08):
    ys, xs = np.where(lot > 0); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    # rows get taller toward the camera (bottom): split y by a square-root law
    yb = [int(y0 + (y1 - y0) * (k / rows) ** 1.25) for k in range(rows + 1)]
    out = []
    for r in range(rows):
        for c in range(cols):
            b = [int(x0 + (x1 - x0) * c / cols), yb[r], int(x0 + (x1 - x0) * (c + 1) / cols), yb[r + 1]]
            if (lot[b[1]:b[3], b[0]:b[2]] > 0).mean() >= min_share:
                out.append(dict(id=f'A{len(out) + 1:02d}', box=b))
    return out


def tick_crop(img, box, step=50):
    x0, y0, x1, y1 = box; c = img[y0:y1, x0:x1].copy()
    s = 1. if c.shape[1] >= 900 else 900 / c.shape[1]
    if s != 1: c = cv.resize(c, None, fx=s, fy=s, interpolation=cv.INTER_CUBIC)
    return ticks(c, x0, y0, s, step if s == 1 else max(10, int(round(step / s / 10)) * 10))


def td_crop(td_dir, ground, box):
    frame = Frame.from_meta(json.loads((Path(td_dir) / 'td.json').read_text())); tdb = cv.imread(str(Path(td_dir) / 'td_boost.png'))
    x0, y0, x1, y1 = box
    c = frame.to_px(ground.to_ground([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
    a = np.floor(c.min(axis=0)).astype(int); b = np.ceil(c.max(axis=0)).astype(int)
    a = np.maximum(a, 0); b = np.minimum(b, [tdb.shape[1], tdb.shape[0]])
    out = tdb[a[1]:b[1], a[0]:b[0]]
    if out.size == 0: return np.zeros((10, 10, 3), np.uint8)
    s = min(4., 1100 / max(out.shape[:2]))
    return cv.resize(out, None, fx=s, fy=s, interpolation=cv.INTER_CUBIC)


def crops(result, original, td_dir, ground, regs, out, tag='', planted=()):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); ob = boost(original); rec = []
    for r in regs:
        rid = r['id']; box = r['box']
        cv.imwrite(str(out / f'{rid}_1_original.jpg'), tick_crop(ob, box), [cv.IMWRITE_JPEG_QUALITY, 92])
        cv.imwrite(str(out / f'{rid}_2_topdown.jpg'), td_crop(td_dir, ground, box), [cv.IMWRITE_JPEG_QUALITY, 92])
        cv.imwrite(str(out / f'{rid}_3_result.jpg'), tick_crop(result, box), [cv.IMWRITE_JPEG_QUALITY, 92])
        rec.append(dict(r, files=[f'{rid}_1_original.jpg', f'{rid}_2_topdown.jpg', f'{rid}_3_result.jpg']))
    return rec


def plant(marks, regs, seed, n=6):
    """Known mistakes in copies of the marks. Returns (planted marks, plants)."""
    rng = np.random.default_rng(seed); out = [dict(m) for m in marks]; plants = []
    lines = [i for i, m in enumerate(out) if m['kind'] == 'line' and m.get('type') in ('stall', 'angled_stall')]
    rng.shuffle(lines)
    used = set()
    def region_of(pt_photo):
        for r in regs:
            x0, y0, x1, y1 = r['box']
            if x0 + 40 <= pt_photo[0] < x1 - 40 and y0 + 40 <= pt_photo[1] < y1 - 40: return r['id']
        return None
    return out, plants, region_of, lines, rng, used


LINE_PLANTS = ('missing', 'length', 'colour', 'extra')     # changes to a whole line; 'sticker' and 'layering' are local


def _photo_seg(ground, pts):
    """Photo end points of a ground segment, rounded, for scoring a finding anywhere along a planted line."""
    q = ground.to_photo(np.asarray(pts, float)[[0, -1]])
    return [[round(float(v)) for v in e] for e in q]


def make_plants(marks, regs, ground, lot, seed, n=6):
    out, plants, region_of, lines, rng, used = plant(marks, regs, seed, n)
    types = list(PLANT_TYPES); rng.shuffle(types)
    types = (types * 2)[:n]
    k = 0
    for t in types:
        while k < len(lines):
            i = lines[k]; k += 1; m = out[i]; p = np.asarray(m['pts'], float)
            mid = ground.to_photo([p.mean(axis=0)])[0]; rid = region_of(mid)
            if rid is None or rid in used or not (0 <= int(mid[1]) < lot.shape[0] and 0 <= int(mid[0]) < lot.shape[1]) or not lot[int(mid[1]), int(mid[0])]: continue
            used.add(rid)
            if t == 'missing': out[i] = dict(m, kind='deleted')
            elif t == 'length': out[i] = dict(m, pts=[p[0].tolist(), (p[0] + .45 * (p[1] - p[0])).tolist()])
            elif t == 'colour': out[i] = dict(m, color='blue' if m['color'] == 'yellow' else 'yellow')
            elif t == 'extra':
                d = p[1] - p[0]; nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
                out.append(dict(m, id=m['id'] + '/planted', pts=[(p[0] + 4.5 * nrm).tolist(), (p[1] + 4.5 * nrm + .3 * d).tolist()]))
            seg = out[-1]['pts'] if t == 'extra' else m['pts']
            plants.append(dict(region=rid, type=t, mark=m['id'], photo_point=[round(float(v)) for v in mid],
                               **({'photo_seg': _photo_seg(ground, seg)} if t in LINE_PLANTS else {})))
            break
    return [m for m in out if m['kind'] != 'deleted'], plants


def apply_image_plants(img, objects_alpha, slab, plants):
    """Image-level plants: 'layering' paints over a standing object; 'sticker' flattens the paint of a patch."""
    out = img.copy()
    for pl in plants:
        x, y = pl['photo_point']; b = (max(0, x - 60), max(0, y - 40), x + 60, y + 40)
        if pl['type'] == 'sticker':
            patch = out[b[1]:b[3], b[0]:b[2]].astype(np.float32); base = slab[b[1]:b[3], b[0]:b[2]].astype(np.float32)
            paint = np.abs(patch - base).sum(axis=2) > 25
            patch[paint] = (60, 200, 245); out[b[1]:b[3], b[0]:b[2]] = patch.astype(np.uint8)
        elif pl['type'] == 'layering':
            # a yellow line drawn straight across the nearest standing object
            ys, xs = np.where(objects_alpha > .5)
            if not len(ys): continue
            j = np.argmin((xs - x) ** 2 + (ys - y) ** 2); ox, oy = int(xs[j]), int(ys[j])
            cv.line(out, (ox - 40, oy + 6), (ox + 40, oy - 6), (60, 190, 225), 3, cv.LINE_AA)
            pl['photo_point'] = [ox, oy]
    return out


DIAG_LEGEND = ['solid: drawn from visible paint (drone photo)', 'dashed: filled from the aerial layout or from neighbouring lines',
               'dotted: RE-054 row layout kept as placed (length not measurable)', 'red ring: reviewer open item']


def _dash(img, q, col, w, on, off):
    q = np.asarray(q, float)
    for a, b in zip(q, q[1:]):
        L = np.linalg.norm(b - a); d = (b - a) / max(L, 1e-9); t = 0.
        while t < L:
            e = min(t + on, L); cv.line(img, tuple(np.round(a + d * t).astype(int)), tuple(np.round(a + d * e).astype(int)), col, w, cv.LINE_AA); t = e + off


def diagnostic(result, marks, ground, open_items=(), dim=.55):
    from . import marks as mk
    img = (result.astype(np.float32) * dim).astype(np.uint8); W = max(2, result.shape[1] // 2400)
    cols = dict(yellow=(40, 220, 255), blue=(255, 150, 40))
    for m in marks:
        col = cols.get(mk.palette_color(m.get('color', 'yellow')), (255, 255, 255)); src = m.get('source', 'paint')
        polys = []
        if m['kind'] in ('line', 'stripe', 'outline', 'fill'): polys = [ground.to_photo(m['pts'])]
        elif m['kind'] == 'symbol':
            strokes, _ = mk.wheelchair(m['center'], m.get('heading_deg'), m.get('size_ft', 3.5))
            polys = [ground.to_photo(pl) for pl, _w in strokes]
        for q in polys:
            if m['kind'] in ('outline', 'fill'): q = np.vstack([q, q[:1]])
            if src == 'paint': cv.polylines(img, [np.round(q).astype(np.int32)], False, col, W, cv.LINE_AA)
            elif src == 'layout': _dash(img, q, col, W, 2 * W, 4 * W)
            else: _dash(img, q, col, W, 9 * W, 6 * W)
    for it in open_items:
        x, y = [int(v) for v in it['point']]; cv.circle(img, (x, y), 46, (40, 40, 255), 3 * W // 2 + 1, cv.LINE_AA)
        cv.putText(img, it.get('label', ''), (x + 50, y), cv.FONT_HERSHEY_SIMPLEX, 1.1, (40, 40, 255), 3, cv.LINE_AA)
    y = 60
    for t in DIAG_LEGEND:
        cv.putText(img, t, (40, y), cv.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv.LINE_AA); y += 55
    return img


def keycrops(spots, original, before, result, out, width=760):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); files = []
    def c(img, b):
        x0, y0, x1, y1 = b; z = img[y0:y1, x0:x1]; s = width / z.shape[1]
        return cv.resize(z, (width, int(round(z.shape[0] * s))), interpolation=cv.INTER_AREA if s < 1 else cv.INTER_CUBIC)
    for sp in spots:
        b = [int(v) for v in sp['box']]; b = [max(0, b[0]), max(0, b[1]), min(original.shape[1], b[2]), min(original.shape[0], b[3])]
        tiles = [c(original, b), c(before, b), c(result, b)]
        for t, lab in zip(tiles, ('original', 'before (RE-057)', 'after (RE-058)')):
            cv.putText(t, lab, (12, 34), cv.FONT_HERSHEY_SIMPLEX, .9, (0, 0, 0), 5, cv.LINE_AA); cv.putText(t, lab, (12, 34), cv.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2, cv.LINE_AA)
        row = np.hstack([np.pad(t, ((0, 0), (0, 6), (0, 0)), constant_values=255) for t in tiles])
        head = np.full((54, row.shape[1], 3), 255, np.uint8); cv.putText(head, f"{sp['id']}: {sp['title']}", (12, 38), cv.FONT_HERSHEY_SIMPLEX, 1., (0, 0, 0), 2, cv.LINE_AA)
        f = out / f"{sp['id']}.jpg"; cv.imwrite(str(f), np.vstack([head, row]), [cv.IMWRITE_JPEG_QUALITY, 90]); files.append(f.name)
    return files


MATCH = dict(missing=('missing', 'length'), extra=('extra',), colour=('colour', 'color'), length=('length', 'missing'),
             layering=('layering',), sticker=('natural', 'sticker', 'colour'))


def _seg_dist(pt, seg):
    p = np.asarray(pt, float); a, b = np.asarray(seg, float); d = b - a; L2 = float(d @ d)
    t = 0. if L2 < 1e-9 else float(np.clip((p - a) @ d / L2, 0, 1))
    return float(np.linalg.norm(p - (a + t * d)))


def score(plants, verdicts, tol=80):
    """A plant is caught when its reviewer reports a problem of a matching type within `tol` px of the planted line
    (anywhere along `photo_seg` when the plant has one, else its `photo_point`). `caught_midpoint` keeps the stricter
    rule of earlier rounds: within `tol` px of the line's midpoint."""
    caught = []
    for pl in plants:
        v = verdicts.get(pl.get('region_label', pl['region']), {})
        ok = MATCH.get(pl['type'], (pl['type'],))
        typed = [f for f in v.get('problems', []) if any(t in str(f.get('type', '')).lower() for t in ok)]
        mid = lambda f: float(np.hypot(*(np.asarray(f.get('point', [1e9, 1e9]), float) - pl['photo_point'])))
        along = (lambda f: _seg_dist(f.get('point', [1e9, 1e9]), pl['photo_seg'])) \
            if pl.get('photo_seg') and pl['type'] in LINE_PLANTS else mid
        hits = [f for f in typed if along(f) <= tol]
        caught.append(dict(pl, caught=bool(hits), caught_midpoint=any(mid(f) <= tol for f in typed),
                           matched=[h.get('description', '')[:160] for h in hits]))
    return caught


def main(argv=None):
    p = argparse.ArgumentParser(prog='natural review', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('crops'); c.add_argument('--result', type=Path, required=True); c.add_argument('--original', type=Path, required=True)
    c.add_argument('--td', type=Path, required=True); c.add_argument('--camera', type=Path, required=True)
    c.add_argument('--lot', type=Path, required=True); c.add_argument('--out', type=Path, required=True)
    c.add_argument('--planted', type=Path); c.add_argument('--plants', type=Path)
    pl = sub.add_parser('plant'); pl.add_argument('--marks', type=Path, required=True); pl.add_argument('--camera', type=Path, required=True)
    pl.add_argument('--lot', type=Path, required=True); pl.add_argument('--seed', type=int, default=1); pl.add_argument('--out', type=Path, required=True)
    pl.add_argument('--n', type=int, default=6)
    dg = sub.add_parser('diag'); dg.add_argument('--result', type=Path, required=True); dg.add_argument('--marks', type=Path, required=True)
    dg.add_argument('--camera', type=Path, required=True); dg.add_argument('--open', type=Path); dg.add_argument('--out', type=Path, required=True)
    kc = sub.add_parser('keycrops'); kc.add_argument('--spots', type=Path, required=True); kc.add_argument('--original', type=Path, required=True)
    kc.add_argument('--before', type=Path, required=True); kc.add_argument('--result', type=Path, required=True); kc.add_argument('--out', type=Path, required=True)
    sc = sub.add_parser('score'); sc.add_argument('--round', type=Path, required=True); sc.add_argument('--verdicts', type=Path, required=True)
    sc.add_argument('--marks', type=Path, help='marks the round planted into: fills photo_seg for plants made before it was stored')
    sc.add_argument('--camera', type=Path)
    a = p.parse_args(argv)
    from .render import read_mask
    if a.cmd == 'plant':
        from . import marks as mk
        g = Ground.load(a.camera); lot = read_mask(a.lot) > 0; regs = regions(lot)
        planted, plants = make_plants(mk.load(a.marks), regs, g, lot, a.seed, a.n)
        a.out.mkdir(parents=True, exist_ok=True)
        mk.save(a.out / 'planted_marks.json', planted, g, note='review plants: do not deliver')
        (a.out / 'plants.json').write_text(json.dumps(plants, indent=1)); print(json.dumps(plants)); return
    if a.cmd == 'crops':
        g = Ground.load(a.camera); lot = read_mask(a.lot) > 0; regs = regions(lot)
        res = cv.imread(str(a.result)); orig = cv.imread(str(a.original))
        rec = crops(res, orig, a.td, g, regs, a.out)
        extra = []
        if a.planted and a.plants:
            plants = json.loads(a.plants.read_text()); pim = cv.imread(str(a.planted))
            by = {r['id']: r for r in regs}; n0 = len(regs)
            for k, pl_ in enumerate(plants):
                lab = f'A{n0 + k + 1:02d}'; pl_['region_label'] = lab
                extra += crops(pim, orig, a.td, g, [dict(id=lab, box=by[pl_['region']]['box'], twin=pl_['region'])], a.out)
            (a.plants).write_text(json.dumps(plants, indent=1))
        (a.out / 'regions.json').write_text(json.dumps(dict(regions=rec + extra, checklist=CHECKLIST), indent=1))
        print(len(rec), 'regions +', len(extra), 'planted'); return
    if a.cmd == 'diag':
        from . import marks as mk
        img = diagnostic(cv.imread(str(a.result)), mk.load(a.marks), Ground.load(a.camera), json.loads(a.open.read_text()) if a.open else ())
        cv.imwrite(str(a.out), img, [cv.IMWRITE_JPEG_QUALITY, 90]); print('wrote', a.out); return
    if a.cmd == 'keycrops':
        f = keycrops(json.loads(a.spots.read_text()), cv.imread(str(a.original)), cv.imread(str(a.before)), cv.imread(str(a.result)), a.out)
        print(len(f), 'crops'); return
    if a.cmd == 'score':
        plants = json.loads((a.round / 'plants.json').read_text()); v = json.loads(a.verdicts.read_text())
        if a.marks and a.camera and any('photo_seg' not in q for q in plants):
            from . import marks as mk
            g = Ground.load(a.camera); by = {m['id']: m for m in mk.load(a.marks)}
            pm = a.round / 'planted_marks.json'
            by.update({m['id']: m for m in (mk.load(pm) if pm.exists() else []) if m['id'].endswith('/planted')})
            for q in (q for q in plants if q['type'] in LINE_PLANTS):
                m = by.get(q['mark'] + '/planted' if q['type'] == 'extra' else q['mark'])
                if 'photo_seg' not in q and m is not None and m.get('pts'): q['photo_seg'] = _photo_seg(g, m['pts'])
        res = score(plants, v); (a.round / 'plant_score.json').write_text(json.dumps(res, indent=1))
        print(f"caught {sum(r['caught'] for r in res)}/{len(res)} (along the planted line); "
              f"{sum(r['caught_midpoint'] for r in res)}/{len(res)} within {80} px of its midpoint")


if __name__ == '__main__':
    main()
