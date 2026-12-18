"""Put the final (or a stage image) into the original's pixel frame.

Reuses ``pipeline/process_outputs.register`` (SIFT homography plus optical flow clamped to
6 px). Pipeline outputs are usually already in the original's frame; then resampling would only
soften detail, so a pair whose tiles agree to within ``aligned_shift_px`` is used as it is.
"""
from __future__ import annotations

from pathlib import Path

import cv2 as cv
import numpy as np

from .common import image, log_lum


def tile_shifts(a: np.ndarray, b: np.ndarray, n: int = 4) -> list[tuple[float, float, float]]:
    """Phase-correlation shift of b against a on an n x n grid of textured tiles."""
    la, lb = log_lum(a, 0.02), log_lum(b, 0.02)
    h, w = la.shape
    size = int(min(h, w) / (n + 1))
    size -= size % 2
    win = cv.createHanningWindow((size, size), cv.CV_32F)
    out = []
    for i in range(n):
        for j in range(n):
            y = int((i + 0.5) * (h - size) / n)
            x = int((j + 0.5) * (w - size) / n)
            ta = la[y:y + size, x:x + size]
            tb = lb[y:y + size, x:x + size]
            if ta.std() < 0.05 or tb.std() < 0.05:
                continue
            ta = ta - cv.GaussianBlur(ta, (0, 0), 8)
            tb = tb - cv.GaussianBlur(tb, (0, 0), 8)
            (dx, dy), resp = cv.phaseCorrelate(ta, tb, win)
            out.append((float(dx), float(dy), float(resp)))
    return out


def align(original: Path, other: Path, work: Path, settings: dict, name: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return the other image in the original's frame, the covered mask and a receipt."""
    O = image(original)
    X = image(other)
    info: dict = dict(source=str(other), source_shape=list(X.shape[:2]))
    if X.shape == O.shape:
        shifts = [s for s in tile_shifts(O, X) if s[2] > 0.05]
        if shifts:
            dx = float(np.median([s[0] for s in shifts]))
            dy = float(np.median([s[1] for s in shifts]))
            spread = float(np.median([np.hypot(s[0] - dx, s[1] - dy) for s in shifts]))
        else:
            dx = dy = spread = 0.0
        info.update(median_shift=[round(dx, 3), round(dy, 3)], shift_spread=round(spread, 3), tiles=len(shifts))
        if np.hypot(dx, dy) < settings['aligned_shift_px'] and spread < settings['aligned_shift_px']:
            info['method'] = 'as is (already in the original frame)'
            return X, np.ones(O.shape[:2], bool), info
    from pipeline.process_outputs import register
    work.mkdir(parents=True, exist_ok=True)
    dest = work / f'registered-{name}.png'
    receipt = register(Path(original), Path(other), dest, border_mode=cv.BORDER_CONSTANT)
    R = image(dest)
    valid = cv.erode((R.max(axis=2) > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    info.update(method='process_outputs.register', **receipt)
    return R, valid, info
