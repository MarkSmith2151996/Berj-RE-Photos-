"""Review pictures for the whole-lot autotrace (RE-061).

lot_trace.jpg / lot_trace_2048.jpg   the trace over the original: kept zones green, flagged orange, hidden spans
                                     cyan dashes, aerial-only zones thin magenta outlines, sector squares faint grey
painted.jpg / painted_2048.jpg       the render
spots/<name>_x4.jpg                  original | trace | painted for each --spots entry, at 4x
compare (CLI)                        one zone before | after, each scored against an answer key:
  python -m pipeline.v3.lines.autotrace.lot_pictures compare --before A/trace.json --after B/trace.json \\
      --key Z2.json --photo original.jpg --camera loop.json --out z2_before_after.jpg [--scale 4]
"""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

KEPT, FLAG, HID, SECT, AER, KEY = (60, 220, 60), (0, 140, 255), (255, 255, 0), (170, 170, 170), (255, 0, 255), (255, 255, 255)


def _pt(p, sc=1., off=(0, 0)):
    return tuple(int(v) for v in np.rint((np.asarray(p, float) - off) * sc * 8))


def _line(img, p, q, col, th, sc=1., off=(0, 0), dashed=False):
    if not dashed:
        cv.line(img, _pt(p, sc, off), _pt(q, sc, off), col, th, cv.LINE_AA, 3); return
    p, q = np.asarray(p, float), np.asarray(q, float); n = max(2, int(np.linalg.norm(q - p) * sc / 6))
    for i in range(0, n, 2):
        cv.line(img, _pt(p + (q - p) * i / n, sc, off), _pt(p + (q - p) * min(i + 1, n) / n, sc, off), col, max(1, th - 1), cv.LINE_AA, 3)


def draw_mark(img, m, ground, col, th, sc=1., off=(0, 0), hidden_col=HID):
    """A trace mark (ground pts + spans) on a photo picture: painted/bare spans solid, hidden/out spans dashed."""
    a, b = np.asarray(m['pts'][0], float), np.asarray(m['pts'][1], float)
    for sp in m.get('spans', [dict(status='paint', t=[0, 1])]):
        p, q = ground.to_photo([a + (b - a) * sp['t'][0], a + (b - a) * sp['t'][1]])
        if sp['status'] in ('hidden', 'out'): _line(img, p, q, hidden_col, th, sc, off, dashed=True)
        else: _line(img, p, q, col, th, sc, off)


def _label(img, text, xy, scale=.6, col=(255, 255, 255)):
    x, y = int(xy[0]), int(xy[1])
    cv.putText(img, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(img, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv.LINE_AA)


def _poly_photo(ground, poly):
    return ground.to_photo(np.asarray(poly, float))


def overlay(photo, ground, plan_doc, join_doc, zones, th=2, sc=1., off=(0, 0), sectors=True, labels=True,
            aerial_check=None):
    img = photo.copy()
    if sectors:
        lay = img.copy()
        for s in plan_doc['sectors']:
            q = np.asarray(s['photo_quad'], float)
            cv.polylines(lay, [np.rint((q - off) * sc * 8).astype(np.int32)], True, SECT, 1, cv.LINE_AA, 3)
        img = cv.addWeighted(lay, .35, img, .65, 0)
    for r in (aerial_check or join_doc['aerial']):      # the final cross-check when refit has run
        if r['found_by'] != 'aerial_only': continue
        z = next(z for z in plan_doc['zones'] if z['id'] == r['id'])
        q = _poly_photo(ground, z['poly'])
        for i in range(len(q)):
            _line(img, q[i], q[(i + 1) % len(q)], AER, 1, sc, off, dashed=True)
        if labels: _label(img, f"{r['id']} (aerial only)", (q.mean(axis=0) - off) * sc, .5, AER)
    for z in zones or []:
        if z.get('decision') not in ('kept', 'flagged'): continue
        col = KEPT if z['decision'] == 'kept' else FLAG
        marks = [m for m in z.get('marks', []) if m['drawn']]
        for m in marks: draw_mark(img, m, ground, col, th, sc, off)
        if not marks:
            shp = next((s for s in join_doc['shapes'] if s['id'] == z.get('shape', z['id'])), None)
            for poly in (shp or {}).get('poly', []):
                q = _poly_photo(ground, poly)
                for i in range(len(q) - 1): _line(img, q[i], q[i + 1], col, 1, sc, off, dashed=True)
        if labels:
            pts = [p for m in marks for p in ground.to_photo(m['pts'])]
            if not pts:
                shp = next((s for s in join_doc['shapes'] if s['id'] == z.get('shape', z['id'])), None)
                pts = [p for poly in (shp or {}).get('poly', []) for p in _poly_photo(ground, poly)]
            if pts:
                name = '+'.join(z['aerial']) if z['aerial'] else z['id']
                f = f"{z['F']:.2f}" if z.get('F') is not None else '-'
                _label(img, f"{name} {z['decision']} F{f}", (np.mean(pts, axis=0) - off) * sc + [0, -6], .5, col)
    return img


def legend(img, lines, scale=.8):
    h = 34 * len(lines) + 16; bar = np.full((h, img.shape[1], 3), 255, np.uint8)
    for i, (txt, col) in enumerate(lines):
        cv.putText(bar, txt, (14, 30 + 34 * i), cv.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv.LINE_AA)
    return np.vstack([bar, img])


LEGEND = [('autotrace (RE-061): green = kept zone marks (self F >= keep line), orange = flagged zone, cyan dashes = hidden '
           '(under a vehicle, pole or wire, or out of frame; flagged, never painted)', (0, 0, 0)),
          ('magenta dashes = zone in the aerial trace that the scan did not find; faint grey squares = scan sectors', (0, 0, 0))]


def write_all(a, plan_doc, join_doc, zones, log=print):
    from ..natural.ground import Ground
    out = Path(a.out) / 'pictures'; out.mkdir(parents=True, exist_ok=True)
    photo = cv.imread(str(a.photo)); ground = Ground.load(a.camera)
    zf = Path(a.out) / 'zones.json'
    check = json.loads(zf.read_text()).get('aerial') if zf.exists() else None
    img = overlay(photo, ground, plan_doc, join_doc, zones, th=2, aerial_check=check)
    img = legend(img, LEGEND, 1.0)
    cv.imwrite(str(out / 'lot_trace.jpg'), img, [cv.IMWRITE_JPEG_QUALITY, 90])
    s = 2048 / img.shape[1]
    small = overlay(cv.resize(photo, None, fx=s, fy=s, interpolation=cv.INTER_AREA), ground, plan_doc, join_doc, zones,
                    th=1, sc=s, labels=True, aerial_check=check)
    cv.imwrite(str(out / 'lot_trace_2048.jpg'), legend(small, LEGEND, .45), [cv.IMWRITE_JPEG_QUALITY, 92])
    rend = Path(a.out) / 'render' / 'autotrace.png'
    painted = cv.imread(str(rend)) if rend.exists() else None
    if painted is not None:
        cv.imwrite(str(out / 'painted.jpg'), painted, [cv.IMWRITE_JPEG_QUALITY, 92])
        cv.imwrite(str(out / 'painted_2048.jpg'), cv.resize(painted, None, fx=s, fy=s, interpolation=cv.INTER_AREA),
                   [cv.IMWRITE_JPEG_QUALITY, 92])
    spots = [sp.split(',') for sp in a.spots.split(';') if sp.strip()]
    (out / 'spots').mkdir(exist_ok=True)
    H, W = photo.shape[:2]
    for ids in spots:
        zs = [z for z in plan_doc['zones'] if z['id'] in ids]
        if not zs: log(f'pictures: spot {ids} not in the trace'); continue
        q = np.vstack([_poly_photo(ground, z['poly']) for z in zs])
        pad = max(20., .25 * float(np.ptp(q, axis=0).max()))
        x0, y0 = np.floor(q.min(axis=0) - pad).astype(int); x1, y1 = np.ceil(q.max(axis=0) + pad).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 - x0 < 8 or y1 - y0 < 8: log(f'pictures: spot {ids} is out of frame'); continue
        sc = 4
        up = lambda im: cv.resize(im[y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv.INTER_CUBIC)
        orig = up(photo)
        tr = overlay(orig, ground, plan_doc, join_doc, zones, th=2, sc=sc, off=(x0, y0), sectors=False, labels=True,
                     aerial_check=check)
        panels = [orig, tr] + ([up(painted)] if painted is not None else [])
        gap = np.full((orig.shape[0], 8, 3), 255, np.uint8)
        row = np.hstack([p if i == 0 else np.hstack([gap, p]) for i, p in enumerate(panels)])
        name = '_'.join(ids)
        rel = [z for z in (zones or []) if set(z.get('aerial', [])) & set(ids) and z.get('decision') in ('kept', 'flagged')]
        status = '; '.join(f"{'+'.join(z['aerial'])}: {z['decision']} (self F {z['F']:.3f})" if z.get('F') is not None
                           else f"{'+'.join(z['aerial'])}: {z['decision']}" for z in rel) or 'not found by the scan'
        row = legend(row, [(f'{name}: original | autotrace over the original | painted (4x)', (0, 0, 0)), (status, (0, 0, 0)),
                           ('green kept, orange flagged, cyan dashes hidden, magenta dashes aerial only', (90, 90, 90))], .7)
        cv.imwrite(str(out / 'spots' / f'{name}_x4.jpg'), row, [cv.IMWRITE_JPEG_QUALITY, 92])
    log(f'pictures: written to {out}')


# ------------------------------------------------------------------ before / after for one zone

def compare(before, after, key, photo_path, camera, out, scale=4, colour='yellow'):
    from ..natural.ground import Ground
    from .score import OUTLINE, score
    photo = cv.imread(str(photo_path)); ground = Ground.load(camera); K = json.loads(Path(key).read_text())
    docs = [json.loads(Path(p).read_text()) for p in (before, after)]
    drawn = lambda d: [m for m in d['passes'][colour]['marks'] if m.get('drawn', m['kind'] in OUTLINE or m.get('decision') == 'drawn')]
    pts = np.vstack([np.asarray(m['photo']) for d in docs for m in drawn(d) if m['kind'] in ('edge', 'divider', 'stripe')]
                    + [np.asarray(it['photo']) for it in K['items']])
    H, W = photo.shape[:2]
    x0, y0 = np.floor(pts.min(axis=0) - 14).astype(int); x1, y1 = np.ceil(pts.max(axis=0) + 14).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    crop = cv.resize(photo[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
    COL = {'edge': (0, 0, 255), 'divider': (0, 200, 0), 'stripe': (255, 150, 0)}
    panels = []
    for tag, d in zip(('before (RE-059)', 'after (RE-061 fixes)'), docs):
        img = crop.copy()
        for it in K['items']:
            p, q = np.asarray(it['photo'], float)
            _line(img, p, q, KEY, 1, scale, (x0, y0), dashed=True)
        for m in drawn(d):
            if m['kind'] not in COL: continue
            draw_mark(img, m, ground, COL[m['kind']], 2, scale, (x0, y0), hidden_col=(200, 200, 200))
            for e, st in zip(ground.to_photo(m['pts']), m['ends']):
                c = _pt(e, scale, (x0, y0)); c = (c[0] // 8, c[1] // 8)
                if st == 'visible': cv.circle(img, c, 5, (0, 255, 0), 1, cv.LINE_AA)
                else: cv.drawMarker(img, c, (0, 0, 255), cv.MARKER_TILTED_CROSS, 10, 2)
        s = score(drawn(d), K)
        txt = (f"{tag}: {s['found']} of {s['visible_items']} key marks found, {s['false_marks']} false, end error median "
               f"{s['endpoint_err_in']['median']} in / max {s['endpoint_err_in']['max']} in, hidden ends flagged "
               f"{s['hidden_ends_flagged']} of {s['hidden_ends']}")
        panels.append(legend(img, [(txt, (0, 0, 0))], .6))
    gap = np.full((panels[0].shape[0], 10, 3), 255, np.uint8)
    row = np.hstack([panels[0], gap, panels[1]])
    row = legend(row, [('white dashes = answer key; red edge, green divider, blue stripe; grey dashes = hidden span; '
                        'green circle = visible end, red x = hidden end', (60, 60, 60))], .6)
    cv.imwrite(str(out), row, [cv.IMWRITE_JPEG_QUALITY, 93])
    return row


def main(argv=None):
    p = argparse.ArgumentParser(prog='autotrace.lot_pictures', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('compare')
    c.add_argument('--before', type=Path, required=True); c.add_argument('--after', type=Path, required=True)
    c.add_argument('--key', type=Path, required=True); c.add_argument('--photo', type=Path, required=True)
    c.add_argument('--camera', type=Path, required=True); c.add_argument('--out', type=Path, required=True)
    c.add_argument('--scale', type=int, default=4)
    a = p.parse_args(argv)
    if a.cmd == 'compare': compare(a.before, a.after, a.key, a.photo, a.camera, a.out, a.scale)


if __name__ == '__main__':
    main()
