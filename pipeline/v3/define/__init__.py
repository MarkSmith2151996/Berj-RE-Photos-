"""Standalone CPU segmentation of one native, half-open scene box."""

from dataclasses import dataclass
from operator import index

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Outline:
    box: tuple[int, int, int, int]
    mask: np.ndarray  # bool; local to box, not a full-frame allocation
    confidence: float  # uncalibrated geometric evidence, not a probability
    removed_body_px: int  # predicted foreground withheld inside body
    removed_margin_px: int  # further predicted foreground withheld within 3 px


METHODS = ('grabcut', 'lab-grow')


def strong_edges(bgr: np.ndarray) -> np.ndarray:
    """The same grayscale Canny thresholds as the slab fixture baseline."""
    return cv.Canny(cv.cvtColor(bgr, cv.COLOR_BGR2GRAY), 32, 90) > 0


def grow_body(body: np.ndarray) -> np.ndarray:
    """Euclidean 3 native px, including the body itself."""
    y, x = np.ogrid[-3:4, -3:4]
    return cv.dilate((body != 0).astype(np.uint8), (x*x + y*y <= 9).astype(np.uint8)) > 0


def _grabcut(bgr: np.ndarray, rect: tuple[int, int, int, int], valid: np.ndarray) -> np.ndarray:
    x, y, w, h = rect
    region = np.zeros(bgr.shape[:2], np.uint8)
    region[y:y+h, x:x+w] = cv.GC_PR_BGD
    inside = region[y:y+h, x:x+w]
    inside[valid] = cv.GC_PR_FGD
    if np.count_nonzero(valid) < 5 or np.count_nonzero(region == cv.GC_BGD) < 5:
        return np.zeros_like(valid)
    # All in-box seeds are probable, not hard FG: even the box center may be
    # a hole or may be occluded.
    cv.setRNGSeed(0)
    cv.grabCut(bgr, region, None, None, None, 2, cv.GC_INIT_WITH_MASK)
    return (inside & 1) != 0


def _lab_grow(bgr: np.ndarray, rect: tuple[int, int, int, int], valid: np.ndarray) -> np.ndarray:
    x, y, w, h = rect
    lab = cv.cvtColor(bgr, cv.COLOR_BGR2LAB).astype(np.float32)
    piece = lab[y:y+h, x:x+w]
    ring = np.ones(lab.shape[:2], bool)
    ring[y:y+h, x:x+w] = False
    if not ring.any() or not valid.any():
        return np.zeros_like(valid)
    bg = np.median(lab[ring], axis=0)
    contrast = np.linalg.norm(piece-bg, axis=2)
    floor = max(10, float(np.percentile(np.linalg.norm(lab[ring]-bg, axis=1), 75)))
    yy, xx = np.ogrid[:h, :w]
    centered = ((xx+.5)/w-.5)**2 + ((yy+.5)/h-.5)**2 <= .16
    high = valid & centered & (contrast >= floor*1.5)
    if not high.any():
        return np.zeros_like(valid)
    fg = np.median(piece[high], axis=0)
    delta = np.linalg.norm(piece-fg, axis=2)
    admissible = valid & (contrast >= floor) & (delta <= np.minimum(36, contrast))
    _, ids = cv.connectedComponents(admissible.astype(np.uint8), connectivity=8)
    return np.isin(ids, np.unique(ids[high & admissible])) & (ids != 0)


def boundary(mask: np.ndarray) -> np.ndarray:
    """Inner outline, including a contour when it reaches the crop edge."""
    return mask & ~cv.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                            borderType=cv.BORDER_CONSTANT, borderValue=0).astype(bool)


def outline(box: tuple[int, int, int, int], daylight: np.ndarray,
            removed: np.ndarray, *, method: str = 'grabcut') -> Outline:
    """Segment BGR uint8 daylight, clipping to image and withholding body + 3 px.

    Exclusion counts compare the proposed mask before and after subtraction.
    They are withheld proposals, not a claim about hidden object area.
    """
    if daylight.dtype != np.uint8 or daylight.ndim != 3 or daylight.shape[2] != 3:
        raise ValueError('daylight must be a uint8 BGR image')
    if removed.shape != daylight.shape[:2]:
        raise ValueError('removed body raster must match daylight')
    if method not in METHODS:
        raise ValueError(f'Unknown outlining method: {method}')
    H, W = removed.shape
    x, y, r, b = map(index, box)
    x, y, r, b = max(0, x), max(0, y), min(W, r), min(H, b)
    if x >= r or y >= b:
        raise ValueError('box has no visible area')
    w, h = r-x, b-y
    pad = max(4, round(min(w, h) * .18))
    left, top, right, bottom = max(0, x-pad), max(0, y-pad), min(W, r+pad), min(H, b+pad)
    roi = np.s_[top:bottom, left:right]
    image = np.ascontiguousarray(daylight[roi])
    ix, iy = x-left, y-top
    inner = np.s_[iy:iy+h, ix:ix+w]
    body = removed[y:b, x:r] != 0
    forbidden = grow_body(removed[roi])[inner]
    # Classify once without an occlusion prior, then subtract. This avoids
    # training the foreground model to mistake occluded pixels for the item.
    candidate = (_grabcut if method == 'grabcut' else _lab_grow)(
        image, (ix, iy, w, h), np.ones((h, w), bool))
    result = candidate & ~forbidden
    edges = cv.dilate(strong_edges(image).astype(np.uint8),
                      cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))[inner] > 0
    contour = boundary(result)
    support = float(np.mean(edges[contour])) if contour.any() else 0.0
    confidence = support * (int(result.sum()) / max(1, int(candidate.sum())))
    return Outline((x, y, r, b), result, confidence, int((candidate & body).sum()),
                   int((candidate & forbidden & ~body).sum()))
