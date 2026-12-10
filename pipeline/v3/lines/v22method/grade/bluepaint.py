"""Faint blue paint and occluders (cars, their shadows) on the county aerial, for the handicap scores.

``views.paint_masks()['blue']`` needs a strong, thin blue signal; on the Fraser aerial the handicap
paint is faded to a pale blue cast over the aisle and triangle surface, so that mask stays almost
empty inside the handicap groups and mostly fires on blue/teal cars. This detector instead compares
B-R with its own local background and removes everything that is a car or a shadow:

- occluders: pixels far from the local pavement colour (Lab distance to a 25 ft median background,
  not counting shifts toward blue, so blue paint itself is never taken for a car; a light-blue car of
  pavement lightness is therefore missed),
  opened so thin paint lines drop out, closed and hole-filled to whole car bodies, kept from 15 ft^2,
  grown 1 ft; plus clearly darker-than-pavement blobs (shadows) from 4 ft^2, grown 0.5 ft.
- faint blue: (B-R lightly smoothed) minus its 25 ft median background, above median + 2.5 MAD of the
  unoccluded footprint, not occluded and not much darker than the pavement, specks removed.

Sizes are in feet (turned into pixels with the overhead's ft/px).
"""
from __future__ import annotations

import cv2 as cv
import numpy as np

from .. import views

BACKGROUND_FT = 25.        # median window for the local pavement colour / B-R background
CAR_K = 6.                 # Lab distance above median + K MAD -> candidate car pixel
CAR_OPEN_FT = .6           # opening radius: removes paint lines (about 0.33 ft wide)
CAR_CLOSE_FT = 1.          # closing radius: joins a car body
CAR_MIN_FT2 = 15.          # smallest car blob
CAR_GROW_FT = 1.           # grown by this (edges, mirrors)
SHADOW_K = 4.              # darker than the background by median + K MAD -> shadow
SHADOW_MIN_FT2 = 4.
SHADOW_GROW_FT = .5
BLUE_K = 2.5               # B-R residual above median + K MAD -> faint blue
BLUE_SMOOTH_FT = .25


def _disc(r_ft: float, pixel_ft: float) -> np.ndarray:
    r = max(1, int(round(r_ft / pixel_ft)))
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def local_median(a: np.ndarray, win_ft: float, pixel_ft: float, lo: float, hi: float, shrink: int = 4) -> np.ndarray:
    """Median of ``a`` over a ``win_ft`` window (computed on a 1/shrink copy quantised to [lo, hi])."""
    k = max(3, int(round(win_ft / pixel_ft / shrink)) | 1)
    small = cv.resize(a.astype(np.float32), None, fx=1. / shrink, fy=1. / shrink, interpolation=cv.INTER_AREA)
    u = np.clip((small - lo) * 255. / (hi - lo), 0, 255).astype(np.uint8)
    m = cv.medianBlur(u, k).astype(np.float32) * (hi - lo) / 255. + lo
    return cv.resize(m, (a.shape[1], a.shape[0]), interpolation=cv.INTER_LINEAR)


def _fill_holes(m: np.ndarray) -> np.ndarray:
    ff = np.pad(m.astype(np.uint8) * 255, 1)
    h, w = ff.shape
    cv.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    return m | (ff[1:-1, 1:-1] == 0)


def _min_area(m: np.ndarray, min_ft2: float, pixel_ft: float) -> np.ndarray:
    n, lab, st, _ = cv.connectedComponentsWithStats(m.astype(np.uint8))
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, 4] * pixel_ft * pixel_ft >= min_ft2
    return keep[lab]


def detect(bgr: np.ndarray, pixel_ft: float, valid: np.ndarray | None = None) -> dict:
    """Occluder and faint-blue masks of an aerial crop (see module docstring)."""
    valid = np.ones(bgr.shape[:2], bool) if valid is None else valid.astype(bool)
    lab = cv.cvtColor(bgr, cv.COLOR_BGR2LAB).astype(np.float32)
    bg = [local_median(lab[..., 0], BACKGROUND_FT, pixel_ft, 0, 255),
          local_median(lab[..., 1], BACKGROUND_FT, pixel_ft, 100, 156),
          local_median(lab[..., 2], BACKGROUND_FT, pixel_ft, 100, 156)]
    dL = lab[..., 0] - bg[0]
    # colour distance from the pavement, ignoring shifts toward blue (b* down): blue paint must not
    # become a 'car'; dark blue cars still differ strongly in lightness
    dE = np.sqrt(dL ** 2 + 4 * (lab[..., 1] - bg[1]) ** 2 + 4 * np.maximum(lab[..., 2] - bg[2], 0) ** 2)
    raw = (dE > views.robust_cut(dE, valid, CAR_K)).astype(np.uint8)
    car = cv.morphologyEx(cv.morphologyEx(raw, cv.MORPH_OPEN, _disc(CAR_OPEN_FT, pixel_ft)),
                          cv.MORPH_CLOSE, _disc(CAR_CLOSE_FT, pixel_ft)).astype(bool)
    car = _min_area(_fill_holes(car), CAR_MIN_FT2, pixel_ft)
    car = cv.dilate(car.astype(np.uint8), _disc(CAR_GROW_FT, pixel_ft)).astype(bool)
    shadow_cut = views.robust_cut(-dL, valid, SHADOW_K)
    shadow = cv.morphologyEx((-dL > shadow_cut).astype(np.uint8), cv.MORPH_OPEN, _disc(.5, pixel_ft)).astype(bool)
    shadow = cv.dilate(_min_area(shadow, SHADOW_MIN_FT2, pixel_ft).astype(np.uint8),
                       _disc(SHADOW_GROW_FT, pixel_ft)).astype(bool)
    occluded = (car | shadow) & valid
    b, r = bgr[..., 0].astype(np.float32), bgr[..., 2].astype(np.float32)
    d = cv.GaussianBlur(b - r, (0, 0), max(.5, BLUE_SMOOTH_FT / pixel_ft))
    res = d - local_median(d, BACKGROUND_FT, pixel_ft, -60, 60)
    clear = valid & ~occluded
    cut = views.robust_cut(res, clear, BLUE_K)
    blue = (res > cut) & clear & (dL > -shadow_cut / 2)
    blue = cv.morphologyEx(blue.astype(np.uint8), cv.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
    return dict(faint_blue=blue, occluded=occluded, residual_cut=float(cut),
                occluded_share=float(occluded[valid].mean()) if valid.any() else None)
