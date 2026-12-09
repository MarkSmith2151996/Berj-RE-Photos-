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


def draw(frame, marks, colors=('yellow', 'blue')):
    """Coverage sheets (uint8 0-255) per colour in the frame."""
    sheets = {c: np.zeros((frame.h, frame.w), np.uint8) for c in colors}
    for e in marks:
        m = sheets[e['color']]
        lw = max(1, int(round(e.get('width_in', WIDTH_IN) / 12 / frame.res)))
        if e['kind'] in ('line', 'stripe'):
            cv.polylines(m, [_p(frame, e['pts'])], False, 255, lw, cv.LINE_AA, 4)
        elif e['kind'] == 'outline':
            q = _p(frame, e['pts']); painted = e.get('painted') or [True] * len(q)
            for i in range(len(q)):
                if painted[i]: cv.line(m, tuple(q[i]), tuple(q[(i + 1) % len(q)]), 255, lw, cv.LINE_AA, 4)
        elif e['kind'] == 'fill':
            cv.fillPoly(m, [_p(frame, e['pts'])], 255, cv.LINE_AA, 4)
        elif e['kind'] == 'symbol':
            strokes, circles = wheelchair(e['center'], e.get('heading_deg'), e.get('size_ft', 4.))
            for pts, wft in strokes:
                cv.polylines(m, [_p(frame, pts)], False, 255, max(1, int(round(wft / frame.res))), cv.LINE_AA, 4)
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


def alphas(frame, ground, marks, shape, worn=True, seed=7):
    """Per-colour paint coverage on the photo (float32 0-1), worn in ground space."""
    sheets = draw(frame, marks)
    if worn:
        wr = wear(frame, seed)
        for c in sheets: sheets[c] = (sheets[c].astype(np.uint16) * wr // 255).astype(np.uint8)
        del wr
    lo, hi = ground.ppf_map(shape)
    ppf = np.sqrt(lo * hi)
    return {c: to_photo(frame, ground, s, shape, ppf) for c, s in sheets.items() if s.any()}
