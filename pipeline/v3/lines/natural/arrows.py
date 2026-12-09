"""Arrows and other filled marks moved onto their own paint in the drone photo.

Command: python -m pipeline.v3.lines.natural arrows --marks marks.json --photo original.jpg --camera loop.json
           --map map.png --out marks_out.json [--report arrows.json] [--reach 60]
The layout places arrows from the overhead, often 15-50 px off the paint the photo shows. For each filled mark the
photo's paint likelihood (brighter and yellower than the pavement around it, vehicles left out) is correlated with
the mark's own shape over shifts within --reach px; the mark moves (as a whole, by the ground offset of the best
photo shift) only when its overlap with paint clearly improves. A mark with no paint near it stays and is reported.
"""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from . import marks as mk
from .ground import Ground
from .render import read_map

VEHICLE = (2, 3, 4)


def paint_likelihood(photo, cls_map=None, k=15):
    """0-1 map of old paint in the photo: white top-hat on brightness plus yellowness above its local median."""
    lum = cv.cvtColor(photo, cv.COLOR_BGR2GRAY)
    th = cv.morphologyEx(lum, cv.MORPH_TOPHAT, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))).astype(np.float32)
    o = photo.astype(np.float32); yel = (o[..., 1] + o[..., 2]) / 2 - o[..., 0]
    yb = cv.medianBlur(np.clip(yel + 128, 0, 255).astype(np.uint8), 31).astype(np.float32) - 128
    s = np.clip(th / 25., 0, 1) * .6 + np.clip((yel - yb - 4) / 20., 0, 1) * .6
    s = np.clip(s, 0, 1)
    if cls_map is not None: s[np.isin(cls_map, VEHICLE)] = 0
    return s


def fit_one(P, poly, reach=60, min_score=.25, gain=1.3, local=20):
    """Best photo shift (dx, dy) for the filled polygon (photo px) on paint likelihood P, or None."""
    q = np.asarray(poly, float); x0, y0 = np.floor(q.min(axis=0)).astype(int); x1, y1 = np.ceil(q.max(axis=0)).astype(int) + 1
    if x1 - x0 < 3 or y1 - y0 < 2: return None, dict(reason='too small in the photo')
    m = np.zeros((y1 - y0 + 2, x1 - x0 + 2), np.float32)
    cv.fillPoly(m, [np.round((q - [x0 - 1, y0 - 1]) * 4).astype(np.int32)], 1., lineType=cv.LINE_AA, shift=2)
    m = cv.dilate(m, np.ones((2, 2), np.uint8)); area = float(m.sum())
    if area < 4: return None, dict(reason='too small in the photo')
    X0, Y0 = x0 - 1 - reach, y0 - 1 - reach; X1, Y1 = X0 + m.shape[1] + 2 * reach, Y0 + m.shape[0] + 2 * reach
    if X0 < 0 or Y0 < 0 or X1 > P.shape[1] or Y1 > P.shape[0]: return None, dict(reason='near the photo edge')
    win = P[Y0:Y1, X0:X1]
    # paint inside the shape minus paint in a ring around it: a stall line or stripe runs on past the arrow's outline
    # and scores low; the arrow's own paint (an island of paint of that shape) scores high
    ring = cv.dilate(m, np.ones((9, 9), np.uint8)) - cv.dilate(m, np.ones((3, 3), np.uint8)); ra = max(float(ring.sum()), 1.)
    pad = 5
    winp = cv.copyMakeBorder(win, pad, pad, pad, pad, cv.BORDER_CONSTANT, value=0)
    mp = cv.copyMakeBorder(m, pad, pad, pad, pad, cv.BORDER_CONSTANT, value=0); rp = cv.copyMakeBorder(ring, pad, pad, pad, pad, cv.BORDER_CONSTANT, value=0)
    sc = cv.matchTemplate(winp, mp, cv.TM_CCORR) / area - cv.matchTemplate(winp, rp, cv.TM_CCORR) / ra
    s0 = float(sc[reach, reach]); iy, ix = np.unravel_index(np.argmax(sc), sc.shape); sb = float(sc[iy, ix])
    rec = dict(score_before=round(s0, 3), score_best=round(sb, 3), shift=[int(ix - reach), int(iy - reach)])
    # a good spot close by wins over a slightly better one far away (the far one is usually the next arrow or tick)
    lo_, hi_ = max(0, reach - local), reach + local + 1
    sub = sc[lo_:hi_, lo_:hi_]; ly, lx = np.unravel_index(np.argmax(sub), sub.shape); sl = float(sub[ly, lx])
    ly, lx = ly + lo_, lx + lo_
    if (lx, ly) != (reach, reach) and sl >= min_score and sl >= gain * max(s0, 0) + .08 and sl >= .8 * sb:
        return (lx - reach, ly - reach), dict(rec, score_best=round(sl, 3), shift=[int(lx - reach), int(ly - reach)], local=True)
    if max(abs(ix - reach), abs(iy - reach)) >= reach - 2: return None, dict(rec, reason='best spot at the search edge (other paint)')
    if sb < min_score or sb < gain * max(s0, 0) + .08 or (ix, iy) == (reach, reach): return None, dict(rec, reason='no clearly better spot')
    return (ix - reach, iy - reach), rec


def main(argv=None):
    p = argparse.ArgumentParser(prog='natural arrows', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--marks', type=Path, required=True); p.add_argument('--photo', type=Path, required=True)
    p.add_argument('--camera', type=Path, required=True); p.add_argument('--map', type=Path)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--report', type=Path)
    p.add_argument('--reach', type=int, default=60)
    p.add_argument('--lot', type=Path, help='lot mask: a filled mark off the lot (on a roof or facade) is dropped and listed; a move must land on it')
    p.add_argument('--far', type=float, default=25., help='moves longer than this (px) need --far-score')
    p.add_argument('--far-score', type=float, default=.45)
    a = p.parse_args(argv)
    g = Ground.load(a.camera); photo = cv.imread(str(a.photo)); P = paint_likelihood(photo, read_map(a.map) if a.map else None)
    doc = json.loads(a.marks.read_text()); rep = {}
    lot = None
    if a.lot:
        from .render import read_mask
        lot = read_mask(a.lot) > 0
    def on_lot(q):
        if lot is None: return True
        c = np.round(np.asarray(q, float).mean(axis=0)).astype(int)
        return 0 <= c[1] < lot.shape[0] and 0 <= c[0] < lot.shape[1] and bool(lot[c[1], c[0]])
    for e in doc['marks']:
        if e['kind'] != 'fill': continue
        q = g.to_photo(e['pts'])
        if not on_lot(q):
            e['kind'] = 'dropped'; rep[e['id']] = dict(reason='off the lot in the photo (roof, facade or outside): dropped'); continue
        sh, rec = fit_one(P, q, a.reach)
        rep[e['id']] = rec
        if sh is None: continue
        if np.hypot(*sh) > a.far and rec['score_best'] < a.far_score:
            rec['reason'] = f'far move ({np.hypot(*sh):.0f} px) without a strong match: kept'; continue
        if not on_lot(q + np.asarray(sh, float)): rec['reason'] = 'best spot is off the lot: kept'; continue
        c = q.mean(axis=0); dg = g.to_ground([c + np.asarray(sh, float)])[0] - g.to_ground([c])[0]
        e['pts'] = (np.asarray(e['pts'], float) + dg).tolist(); e['source'] = 'paint'; e['moved_px'] = [int(sh[0]), int(sh[1])]
        rec['moved'] = True
    doc['dropped'] = doc.get('dropped', []) + [dict(id=e['id'], type=e.get('type'), why=rep[e['id']]['reason']) for e in doc['marks'] if e['kind'] == 'dropped']
    doc['marks'] = [e for e in doc['marks'] if e['kind'] != 'dropped']
    a.out.write_text(json.dumps(doc, indent=1))
    if a.report: a.report.write_text(json.dumps(rep, indent=1))
    print(json.dumps(dict(fills=len(rep), moved=sum(1 for r in rep.values() if r.get('moved')), dropped=len(doc['dropped']),
                          kept={k: r.get('reason') for k, r in rep.items() if not r.get('moved')})))


if __name__ == '__main__':
    main()
