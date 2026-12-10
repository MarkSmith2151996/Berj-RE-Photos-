"""Trace a wedge / striped zone in a ground box, grade it against the photo's paint, fix and repeat.

  python -m pipeline.v3.lines.autotrace --box GX0 GY0 GX1 GY1 --photo original.jpg --camera loop.json \
      --map map.png --wires wires_layer.png --objects standing_objects_layer.png --lot lot.png \
      [--dividers marks.json] --out DIR [--rounds 8] [--name Z]

Writes DIR/trace.json (marks in ground feet with photo points, per-round self-grade, hidden flags) and the review
pictures. It never reads an answer key; use `python -m pipeline.v3.lines.autotrace.score` for that.
"""
import argparse
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np
from shapely.geometry import LineString, box as sbox

from ..natural.ground import Ground
from ..natural.render import read_map
from . import grade as gr, paint, shape as sh, trace as tr


def dividers_in_box(path, box, margin=2.):
    """Row dividers (ground segments) from a marks file that cross the box."""
    if not path: return []
    d = json.loads(Path(path).read_text()); bx = sbox(box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin)
    return [np.asarray(m['pts'], float) for m in d.get('marks', [])
            if m.get('type') == 'divider' and LineString(m['pts']).intersects(bx)]


def run(a, log=print):
    t0 = time.time()
    photo = cv.imread(str(a.photo)); ground = Ground.load(a.camera)
    cls_map = read_map(a.map) if a.map else None
    rd = lambda p: cv.imread(str(p), cv.IMREAD_UNCHANGED) if p else None
    wires, objects = rd(a.wires), rd(a.objects)
    box = tuple(a.box)
    roi = paint.roi_of_box(ground, box, photo.shape)
    blocked = paint.blocked_masks(roi, cls_map, wires, objects)
    lot_share = None
    if a.lot:   # reported only: lot outlines are often cut at photo edges, and paint there is still paint
        lot = rd(a.lot); lot = lot[..., -1] if lot.ndim == 3 else lot
        x0, y0, x1, y1 = roi; lot_share = float((lot[y0:y1, x0:x1] > 0).mean())
    det = paint.detect(photo, ground, roi, blocked)
    log(f'paint detected on photo ROI {roi} in {time.time() - t0:.1f}s')
    td = sh.TopDown(box, a.res)
    priors = dividers_in_box(a.dividers, box)
    results = {}
    for colour in ('yellow', 'blue'):
        L = sh.ground_layers(det, colour, ground, td, photo.shape)
        n_paint = int(sh.paint_px(L, a.bar, colour).sum())
        log(f'{colour} pass: {n_paint * a.res ** 2:.1f} ft2 of paint in the box')
        if n_paint * a.res ** 2 < 1.0: results[colour] = None; continue
        ref = sh.PhotoRefiner(det, colour, ground, z_min=a.low)
        best, r_best, hist = gr.loop(L, td, colour, priors, a.rounds, a.bar, a.low, log, ref)
        results[colour] = dict(trace=best, best_round=r_best, history=hist, layers=L)
    return dict(photo=photo, ground=ground, roi=roi, det=det, td=td, priors=priors, results=results, box=box, lot_share=lot_share,
                seconds=time.time() - t0)


def mark_json(m, ground):
    st = m['status']; n = len(st) - 1
    spans = []
    for lab, sel in (('paint', st >= 1), ('hidden', st == -1), ('out', st == -2), ('bare', st == 0)):
        for i0, i1 in sh.runs(sel):
            spans.append(dict(status=lab, t=[round(i0 / max(n, 1), 3), round(i1 / max(n, 1), 3)]))
    spans.sort(key=lambda s: s['t'][0])
    d = dict(kind=m['kind'], part=m['part'], pts=[m['a'].round(3).tolist(), m['b'].round(3).tolist()],
             photo=ground.to_photo([m['a'], m['b']]).round(1).tolist(), ends=m['ends'], spans=spans,
             length_ft=round(float(np.linalg.norm(m['b'] - m['a'])), 2),
             on_paint=round(float((st >= 1).sum() / max((st >= 0).sum(), 1)), 3))
    for k in ('decision', 'grid', 'box_limit', 'trimmed', 'line'):
        if k in m: d[k] = m[k]
    return d


def save(R, a, log=print):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    doc = dict(name=a.name, box=list(R['box']), photo=str(a.photo), camera=str(a.camera), roi=[int(v) for v in R['roi']],
               fixes=sorted(tr.FIXES), seconds=round(R.get('seconds', 0.), 1),
               res_ft=a.res, bars=dict(base=a.bar, lower=a.low), lot_share_of_roi=R.get('lot_share'), dividers_in=[p.round(3).tolist() for p in R['priors']],
               passes={})
    for colour, r in R['results'].items():
        if r is None: doc['passes'][colour] = None; continue
        t = r['trace']
        rounds = [{k: v for k, v in h.items() if k != '_marks'} for h in r['history']]
        for h, row in zip(r['history'], rounds):
            row['marks'] = [mark_json(m, R['ground']) for m in h['_marks'] if m['kind'] in gr.ZONE and gr.drawn(m)]
        doc['passes'][colour] = dict(
            best_round=r['best_round'], rounds=rounds, family_angle=t['family_angle'], junctions=t.get('junctions', []),
            parts=[dict(poly=np.asarray(p.exterior.coords).round(3).tolist(), area_ft2=round(p.area, 1)) for p in t['parts']],
            marks=[dict(mark_json(m, R['ground']), drawn=gr.drawn(m)) for m in t['marks']])
    (out / 'trace.json').write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    log(f'wrote {out / "trace.json"}')
    return doc


def main(argv=None):
    p = argparse.ArgumentParser(prog='autotrace', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--box', type=float, nargs=4, required=True, metavar=('GX0', 'GY0', 'GX1', 'GY1'), help='region box, ground feet')
    p.add_argument('--photo', type=Path, required=True); p.add_argument('--camera', type=Path, required=True)
    p.add_argument('--map', type=Path); p.add_argument('--wires', type=Path); p.add_argument('--objects', type=Path)
    p.add_argument('--lot', type=Path); p.add_argument('--dividers', type=Path, help='marks.json with row dividers')
    p.add_argument('--out', type=Path, required=True); p.add_argument('--name', default='zone')
    p.add_argument('--rounds', type=int, default=8); p.add_argument('--res', type=float, default=.05)
    p.add_argument('--bar', type=float, default=6.0, help='paint z bar'); p.add_argument('--low', type=float, default=3.5, help='lower bar when looking harder')
    p.add_argument('--no-pictures', action='store_true')
    p.add_argument('--fixes', default=','.join(tr.DEFAULT_FIXES),
                   help=f'RE-061 tracer fixes to use, comma list of {",".join(tr.ALL_FIXES)} (or "none")')
    a = p.parse_args(argv)
    tr.FIXES.clear(); tr.FIXES.update(f for f in a.fixes.split(',') if f in tr.ALL_FIXES)
    R = run(a); doc = save(R, a)
    if not a.no_pictures:
        from . import pictures
        pictures.write_all(R, doc, a.out, a.name)


if __name__ == '__main__':
    main()
