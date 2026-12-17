"""Standalone pole proposals from an existing standing-line seed raster."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Trace:
    mask: np.ndarray
    confidence: float
    unsure: tuple[str, ...]
    width: float = 0


def fit(photo: np.ndarray, seed: np.ndarray, prior: np.ndarray, bodies: np.ndarray) -> Trace:
    """Fit a constant-width rod in a native crop; suppress body edges, not the rod through them."""
    if photo.shape[:2] != seed.shape or seed.shape != prior.shape or seed.shape != bodies.shape:
        raise ValueError('inputs must be co-registered')
    seed, prior, bodies = (a != 0 for a in (seed, prior, bodies))
    y, x = np.nonzero(seed)
    rows = np.unique(y)
    if len(rows) < 8:
        return Trace(seed.copy(), 0, ('short_seed',))
    centers = np.array([np.median(x[y == r]) for r in rows])
    widths = np.array([np.count_nonzero(y == r) for r in rows])
    width = np.median(widths)
    clear = ~bodies[rows, np.rint(centers).astype(int)] & (widths <= 1.7 * width + 1)
    if clear.sum() < 6:
        return Trace(seed.copy(), 0, ('insufficient_clear_rows',))

    def axis(xs, ys):
        vx, vy, cx, cy = cv.fitLine(np.column_stack((xs, ys)).astype('float32'), cv.DIST_WELSCH, 0, .01, .01).ravel()
        slope = float(vx / vy) if abs(vy) > .01 else 0.
        return float(cx) + slope * (rows - float(cy))

    center = axis(centers[clear], rows[clear])
    # Seek paired, oppositely directed horizontal gradients near the prior shaft.
    lab = cv.cvtColor(photo, cv.COLOR_BGR2LAB).astype('float32')
    smooth = cv.GaussianBlur(lab, (3, 3), .6)
    gx = cv.Sobel(smooth, cv.CV_32F, 1, 0, ksize=3, scale=.125)
    pairs = []
    for i in np.flatnonzero(clear):
        r, c = int(rows[i]), center[i]
        lo, hi = max(0, int(c - width - 4)), min(seed.shape[1], int(c + width + 5))
        left, right = np.triu_indices(hi - lo, 2) if hi > lo else (np.array([], int),) * 2
        left, right = left + lo, right + lo
        span = right - left
        mid = (left + right) / 2
        ok = ((abs(mid - c) <= max(2, width * .33)) & (span <= 1.7 * width + 3)
              & (span >= .45 * width) & ~bodies[r, left] & ~bodies[r, right])
        if not ok.any():
            continue
        left, right, mid, span = left[ok], right[ok], mid[ok], span[ok]
        a, b = gx[r, left], gx[r, right]
        strength = np.minimum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
        score = strength / (1 + abs(mid - c) / 3 + abs(span - width) / max(4, width))
        score[np.sum(a * b, axis=1) >= 0] = 0
        j = int(score.argmax())
        if score[j] >= 2.5:
            pairs.append((r, mid[j], span[j]))
    unsure = []
    confidence = 0.
    if len(pairs) >= 6:
        ey, ex, ew = np.array(pairs).T
        proposed = axis(ex, ey)
        resid = abs(ex - proposed[np.searchsorted(rows, ey)])
        confidence = float((resid <= 1.5).sum() / len(rows))
        if confidence >= .32 and np.ptp(ey) >= .35 * np.ptp(rows) and np.max(abs(center - proposed)) <= max(3, width / 2):
            center, width = proposed, np.median(ew[resid <= 1.5])
        else:
            unsure.append('weak_edges')
    else:
        unsure.append('weak_edges')
    yy, xx = np.ogrid[:seed.shape[0], :seed.shape[1]]
    slope = (center[-1] - center[0]) / (rows[-1] - rows[0])
    line = center[0] + slope * (yy - rows[0])
    rod = abs(xx - line) < max(1., width / 2)
    # Only extend ends where the existing map continuously supports the same axis.
    supported = np.count_nonzero(prior & rod, axis=1) >= max(1, width / 3)
    ends = [int(rows[0]), int(rows[-1])]
    for idx, step in enumerate((-1, 1)):
        for r in range(ends[idx] + step, -1 if step < 0 else len(yy), step):
            if supported[r]:
                ends[idx] = r
            elif abs(r - ends[idx]) > max(2, width / 2):
                break
    mask = (yy >= ends[0]) & (yy <= ends[1]) & rod
    # Wide connected support is a prompt candidate, never automatically absorbed.
    if np.any(np.count_nonzero(prior & ~mask, axis=1) >= max(4, width)):
        unsure.append('wide_support')
    return Trace(mask, confidence, tuple(unsure), float(width))


def accept_part(proposal: np.ndarray, shaft: np.ndarray, bodies: np.ndarray,
                paint: np.ndarray, max_pixels: int, *, reach: int = 3) -> np.ndarray:
    """Keep only a bounded, shaft-connected addition, after excluding other masks."""
    part = proposal.astype(bool) & ~(bodies.astype(bool) | paint.astype(bool) | shaft.astype(bool))
    _, labels, stats, _ = cv.connectedComponentsWithStats(part.astype('uint8'), connectivity=8)
    nearby = cv.dilate(shaft.astype('uint8'), cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * reach + 1,) * 2)) != 0
    ids = np.unique(labels[nearby & part])
    result = np.isin(labels, ids)
    return result if stats[ids, cv.CC_STAT_AREA].sum() <= max_pixels else np.zeros_like(part)


def point_part(photo: np.ndarray, points: list, radius: int = 3) -> np.ndarray:
    """Snap a crop-local polygon to nearby image edges or reject it (empty proposal)."""
    empty = np.zeros(photo.shape[:2], bool)
    try:
        p = np.asarray(points, dtype=float)
    except (ValueError, TypeError):
        return empty
    h, w = empty.shape
    if p.ndim != 2 or p.shape[1] != 2 or not 3 <= len(p) <= 24 or not np.isfinite(p).all():
        return empty
    if np.any(p < 0) or np.any(p >= (w, h)):
        return empty
    gray = cv.cvtColor(photo, cv.COLOR_BGR2GRAY)
    ey, ex = np.nonzero(cv.Canny(gray, 28, 70))
    snapped, hits = [], 0
    for x, y in p:
        d = (ex - x)**2 + (ey - y)**2
        j = int(d.argmin()) if d.size else -1
        hit = j >= 0 and d[j] <= radius**2
        hits += hit
        snapped.append((ex[j], ey[j]) if hit else (round(x), round(y)))
    if hits < max(3, len(p) * .6):
        return empty
    poly = np.asarray(snapped, np.int32)
    if cv.contourArea(poly) < 2:
        return empty
    out = cv.fillPoly(empty.astype('uint8'), [poly], 1).astype(bool)
    return out
