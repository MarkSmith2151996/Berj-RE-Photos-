"""Marks drawn on a top-down ground sheet, worn in ground space, warped onto the photo with the camera map.

Width and stripe spacing shrink with distance because the sheet is warped, not because they are drawn smaller.
The warp is a mip blend: the sheet is reduced by 2, 4, 8 ... and each photo pixel takes the level whose sheet
pixel matches its own ground footprint, so far lines average instead of breaking up.
"""
import cv2 as cv
import numpy as np

from .marks import WIDTH_IN, wheelchair

SUB = 16   # cv drawing shift=4


def _p(frame, pts):
    return np.round(frame.to_px(pts) * SUB).astype(np.int32)


def _lw(frame, wft):
    return max(1, int(round(wft / frame.res)))


def _stroke(m, frame, pts, wft, ground=None, min_px=0., stats=None):
    """One open polyline `wft` ft wide; with `ground` and `min_px`, never under `min_px` photo px wide (RE-090):
    pieces of at most 1 ft, each at its own ground width, consecutive equal widths drawn as one polyline."""
    if not min_px or ground is None:
        cv.polylines(m, [_p(frame, pts)], False, 255, _lw(frame, wft), cv.LINE_AA, 4); return
    from .visibility import ground_widths
    pieces, widths = ground_widths(ground.h, pts, wft, min_px)
    if not pieces:
        return
    lws = [_lw(frame, w) for w in widths]
    if stats is not None:
        stats['pieces'] = stats.get('pieces', 0) + len(pieces)
        wide = widths > wft * (1 + 1e-6)
        stats['widened'] = stats.get('widened', 0) + int(wide.sum())
        stats['widened_ft'] = stats.get('widened_ft', 0.) + float(sum(np.linalg.norm(pieces[k][1] - pieces[k][0]) for k in np.flatnonzero(wide)))
        stats['max_width_in'] = max(stats.get('max_width_in', 0.), float(widths.max() * 12))
    k = 0
    while k < len(pieces):
        j = k
        while j + 1 < len(pieces) and lws[j + 1] == lws[k]:
            j += 1
        poly = np.vstack([pieces[k][0]] + [pieces[x][1] for x in range(k, j + 1)])
        cv.polylines(m, [_p(frame, poly)], False, 255, lws[k], cv.LINE_AA, 4)
        k = j + 1


def draw(frame, marks, colors=('yellow', 'blue'), ground=None, min_px=0., stats=None):
    """Coverage sheets (uint8 0-255) per colour in the frame. With `ground` and `min_px` (RE-090 visibility), lines,
    stripes, outline edges and symbol strokes are never under `min_px` photo px wide; fills and the symbol's head are
    areas and are drawn as they are."""
    sheets = {c: np.zeros((frame.h, frame.w), np.uint8) for c in colors}
    for e in marks:
        m = sheets[e['color']]
        wft = e.get('width_in', WIDTH_IN) / 12
        lw = max(1, int(round(e.get('width_in', WIDTH_IN) / 12 / frame.res)))
        if e['kind'] in ('line', 'stripe'):
            if min_px and ground is not None:
                _stroke(m, frame, e['pts'], wft, ground, min_px, stats)
            else:
                cv.polylines(m, [_p(frame, e['pts'])], False, 255, lw, cv.LINE_AA, 4)
        elif e['kind'] == 'outline':
            q = _p(frame, e['pts']); painted = e.get('painted') or [True] * len(q)
            g = np.asarray(e['pts'], float)
            for i in range(len(q)):
                if not painted[i]: continue
                if min_px and ground is not None:
                    _stroke(m, frame, [g[i], g[(i + 1) % len(g)]], wft, ground, min_px, stats)
                else:
                    cv.line(m, tuple(q[i]), tuple(q[(i + 1) % len(q)]), 255, lw, cv.LINE_AA, 4)
        elif e['kind'] == 'fill':
            cv.fillPoly(m, [_p(frame, e['pts'])], 255, cv.LINE_AA, 4)
        elif e['kind'] == 'symbol':
            strokes, circles = wheelchair(e['center'], e.get('heading_deg'), e.get('size_ft', 4.))
            for pts, w in strokes:
                if min_px and ground is not None:
                    _stroke(m, frame, pts, w, ground, min_px, stats)
                else:
                    cv.polylines(m, [_p(frame, pts)], False, 255, max(1, int(round(w / frame.res))), cv.LINE_AA, 4)
            for c, r in circles:
                cv.circle(m, tuple(_p(frame, [c])[0]), int(round(r / frame.res * SUB)), 255, -1, cv.LINE_AA, 4)
    return sheets


def wear(frame, seed=7, strength=.5, floor=.55):
    """Ground-locked light wear (fractal noise in sheet space, uint8 0-255), so it sticks to the ground."""
    rng = np.random.default_rng(seed); acc = np.zeros((frame.h, frame.w), np.float32)
    for cell_ft, amp in ((3.2, .5), (.8, .3), (.2, .2)):
        s = max(2, int(round(cell_ft / frame.res)))
        n = rng.random((frame.h // s + 2, frame.w // s + 2)).astype(np.float32)
        acc += amp * cv.resize(n, (frame.w, frame.h), interpolation=cv.INTER_CUBIC)
    acc = (acc - acc.mean()) / (acc.std() + 1e-6)
    out = np.clip(.88 + .3 * strength * acc, floor, 1.)
    return (out * 255).astype(np.uint8)


def to_photo(frame, ground, sheet, shape, ppf_geo, levels=5):
    """Warp one coverage sheet onto the photo (float32 0-1) with a mip blend chosen by ground footprint per pixel."""
    lev = np.clip(np.log2(1. / np.maximum(ppf_geo * frame.res, 1e-6)), 0, levels - 1)
    out = np.zeros(shape[:2], np.float32); m = 2 ** (levels - 1)
    src = cv.copyMakeBorder(cv.GaussianBlur(sheet, (0, 0), .7), 0, -sheet.shape[0] % m, 0, -sheet.shape[1] % m, cv.BORDER_CONSTANT, value=0)
    from .ground import Frame
    for k in range(levels):
        # a pixel of level k averages 2^k level-0 pixels: its centre sits (2^k - 1)/2 level-0 pixels in
        f = Frame(frame.g0 + (2 ** k - 1) / 2 * frame.res, frame.res * 2 ** k, (src.shape[1], src.shape[0]), frame.R)
        wgt = np.clip(1 - np.abs(lev - k), 0, 1)
        if k == levels - 1: wgt = np.where(lev >= k, 1., wgt)
        if k == 0: wgt = np.where(lev <= 0, 1., wgt)
        if wgt.max() > 0:
            out += wgt * f.to_photo_img(src, ground, shape).astype(np.float32) / 255.
        if k < levels - 1:
            src = cv.resize(src, (src.shape[1] // 2, src.shape[0] // 2), interpolation=cv.INTER_AREA)
    return out


def alphas(frame, ground, marks, shape, worn=True, seed=7, look=None, stats=None, min_px=None):
    """Per-colour paint coverage on the photo (float32 0-1), worn in ground space. `look` (visibility.Look) sets
    wear; with visibility on, `min_px` (photo px, or a function of ground resolution) is the minimum photo width.
    Without a look, `worn` picks the RE-087 worn or flat look."""
    if look is None:
        from .visibility import look as _look
        look = _look('worn' if worn else 'fresh', visibility=False)
    on = look.visibility and min_px is not None
    colors = ('yellow', 'blue', 'white') if any(m['color'] == 'white' for m in marks) else ('yellow', 'blue')
    sheets = draw(frame, marks, colors=colors, ground=ground if on else None, min_px=min_px if on else 0., stats=stats)
    if look.wear:
        wr = wear(frame, seed)
        for c in sheets: sheets[c] = (sheets[c].astype(np.uint16) * wr // 255).astype(np.uint8)
        del wr
    lo, hi = ground.ppf_map(shape)
    ppf = np.sqrt(lo * hi)
    return {c: to_photo(frame, ground, s, shape, ppf) for c, s in sheets.items() if s.any()}
