"""Review pictures for an autotrace run (JPG, native-crop scale plus an enlarged copy).

side_by_side.jpg   original crop | final trace over the original | top-down view with the trace
rounds.jpg         the self-grade numbers per round as a small table
Colours: red outline edge, green divider, blue stripe; thin dashes = hidden (flagged, not painted);
orange = drawn on bare asphalt; small circles = visible ends, crosses = hidden ends.
"""
from pathlib import Path

import cv2 as cv
import numpy as np

COL = {'edge': (0, 0, 255), 'divider': (0, 200, 0), 'stripe': (255, 150, 0)}


def _crop_box(doc, ground, shape, pad=14):
    pts = []
    for m in doc['passes']['yellow']['marks']:
        if m['kind'] in COL: pts += m['photo']
    pts = np.asarray(pts) if pts else ground.to_photo(np.asarray(doc['box']).reshape(2, 2))
    h, w = shape[:2]
    x0, y0 = np.floor(pts.min(axis=0)).astype(int) - pad; x1, y1 = np.ceil(pts.max(axis=0)).astype(int) + pad
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def draw_marks(img, marks, to_img, sc, thick=1):
    for m in marks:
        if m['kind'] not in COL or not m.get('drawn', True): continue
        a, b = np.asarray(m['photo_or_td'][0], float), np.asarray(m['photo_or_td'][1], float)
        for sp in m['spans']:
            p = a + (b - a) * sp['t'][0]; q = a + (b - a) * sp['t'][1]
            P, Q = to_img(p) * sc, to_img(q) * sc
            if sp['status'] == 'paint':
                cv.line(img, tuple(np.rint(P * 8).astype(int)), tuple(np.rint(Q * 8).astype(int)), COL[m['kind']], thick, cv.LINE_AA, 3)
            elif sp['status'] in ('hidden', 'out'):
                n = max(2, int(np.linalg.norm(Q - P) / 6))
                for i in range(0, n, 2):
                    u, v = P + (Q - P) * i / n, P + (Q - P) * min(i + 1, n) / n
                    cv.line(img, tuple(np.rint(u * 8).astype(int)), tuple(np.rint(v * 8).astype(int)), COL[m['kind']], 1, cv.LINE_AA, 3)
            else:
                cv.line(img, tuple(np.rint(P * 8).astype(int)), tuple(np.rint(Q * 8).astype(int)), (0, 140, 255), thick, cv.LINE_AA, 3)
        for e, st in zip((a, b), m['ends']):
            c = tuple(np.rint(to_img(e) * sc).astype(int))
            if st == 'visible': cv.circle(img, c, 2 + thick, (0, 255, 0), 1, cv.LINE_AA)
            else: cv.drawMarker(img, c, (0, 0, 255), cv.MARKER_TILTED_CROSS, 6 + 2 * thick, 1)


def write_all(R, doc, out, name='zone', scale=4):
    out = Path(out); photo, ground = R['photo'], R['ground']
    if not doc['passes'].get('yellow'): return
    marks = doc['passes']['yellow']['marks']
    x0, y0, x1, y1 = _crop_box(doc, ground, photo.shape)
    crop = photo[y0:y1, x0:x1]
    # top-down view of the same ground, oriented so it reads like the photo
    from ..natural.ground import Frame
    rot = Frame.photo_rotation(ground, photo.shape)
    corners = ground.to_ground([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ rot.T
    res = .05; lo = corners.min(axis=0) - 1; hi = corners.max(axis=0) + 1
    fr = Frame(lo, res, np.ceil((hi - lo) / res).astype(int) + 1, rot)
    if fr.w * fr.h > 6e6:
        res = float(np.sqrt((hi - lo).prod() / 6e6)); fr = Frame(lo, res, np.ceil((hi - lo) / res).astype(int) + 1, rot)
    td = fr.from_photo_img(photo, ground, cv.INTER_CUBIC)
    for sc_, tag in ((1, ''), (scale, f'_x{scale}')):
        a = cv.resize(crop, None, fx=sc_, fy=sc_, interpolation=cv.INTER_CUBIC) if sc_ > 1 else crop.copy()
        b = a.copy()
        for m in marks: m['photo_or_td'] = m['photo']
        draw_marks(b, marks, lambda p: np.asarray(p, float) - [x0, y0], sc_, 1 if sc_ == 1 else 2)
        # top-down panel scaled to the crop height
        t = td.copy(); k = a.shape[0] / t.shape[0]
        t = cv.resize(t, None, fx=k, fy=k, interpolation=cv.INTER_AREA if k < 1 else cv.INTER_CUBIC)
        for m in marks: m['photo_or_td'] = [ (fr.to_px([p])[0]).tolist() for p in m['pts']]
        draw_marks(t, marks, lambda p: np.asarray(p, float) * k, 1, 1 if sc_ == 1 else 2)
        gap = np.full((a.shape[0], 6), 255, np.uint8)[..., None].repeat(3, 2)
        sbs = np.hstack([a, gap, b, gap, t])
        if sc_ > 1:
            bar = np.full((34, sbs.shape[1], 3), 255, np.uint8)
            cv.putText(bar, f'{name}: original | trace over original | top-down with trace   (red edge, green divider, blue stripe, '
                       'dashed = hidden/flagged, orange = on bare asphalt)', (8, 23), cv.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1, cv.LINE_AA)
            sbs = np.vstack([bar, sbs])
        cv.imwrite(str(out / f'side_by_side{tag}.jpg'), sbs, [cv.IMWRITE_JPEG_QUALITY, 93])
    for m in marks: m.pop('photo_or_td', None)
    rounds_table(doc['passes']['yellow'], out / 'rounds.jpg')


def rounds_table(p, path):
    rows = p['rounds']
    head = ['round', 'self P', 'self R', 'self F', 'box zone R', 'marks', 'changes']
    lines = [head] + [[str(r['round']), f"{r['self_precision']:.3f}", f"{r['self_recall']:.3f}", f"{r['self_F']:.3f}",
                       f"{r['zone_recall']:.3f}", str(r['zone_marks']), str(len(r['changes']))] for r in rows]
    W = [70, 80, 80, 80, 110, 70, 80]; H = 30
    img = np.full((H * (len(lines) + 2), sum(W) + 20, 3), 255, np.uint8)
    for i, ln in enumerate(lines):
        x = 10
        for j, c in enumerate(ln):
            bold = i == 0 or (i > 0 and rows[i - 1]['round'] == p['best_round'])
            cv.putText(img, c, (x, H * (i + 1)), cv.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0) if not bold or i == 0 else (0, 110, 0),
                       2 if i == 0 else 1, cv.LINE_AA)
            x += W[j]
    cv.putText(img, f"best round kept: {p['best_round']} (green)", (10, H * (len(lines) + 1) + 8), cv.FONT_HERSHEY_SIMPLEX, .55,
               (0, 110, 0), 1, cv.LINE_AA)
    cv.imwrite(str(path), img, [cv.IMWRITE_JPEG_QUALITY, 95])
