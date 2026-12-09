"""Automatic lot and vehicle masks for a photo that arrives without reviewed ones.

Both are unreviewed candidates: the report lists them as open gaps until a reviewed mask
is supplied with --lot / --cars.
"""
from pathlib import Path

import cv2 as cv
import numpy as np


def pavement(image, horizon_y):
    """Largest connected grey, low-saturation, smooth surface below the horizon."""
    h, w = image.shape[:2]; f = max(1, w // 1320)
    small = cv.resize(image, (w // f, h // f), interpolation=cv.INTER_AREA)
    hsv = cv.cvtColor(small, cv.COLOR_BGR2HSV).astype(np.float32)
    sat, val = hsv[..., 1], hsv[..., 2]
    # seed statistics from the low-saturation pixels of the lower image
    y0 = int(np.clip(horizon_y / f, 0, small.shape[0] - 8))
    below = np.zeros(sat.shape, bool); below[y0:] = True
    cand = below & (sat < np.percentile(sat[below], 45))
    v0 = np.median(val[cand]); vm = np.median(np.abs(val[cand] - v0)) * 1.4826 + 4
    s0 = np.median(sat[cand]); sm = np.median(np.abs(sat[cand] - s0)) * 1.4826 + 4
    mask = below & (np.abs(val - v0) < 3.5 * vm) & (sat < s0 + 3.5 * sm)
    k = np.ones((5, 5), np.uint8)
    mask = cv.morphologyEx(cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_CLOSE, k, iterations=3), cv.MORPH_OPEN, k, iterations=2)
    n, lab, st, _ = cv.connectedComponentsWithStats(mask)
    if n < 2:
        raise ValueError('no pavement-like surface found')
    keep = st[:, cv.CC_STAT_AREA] >= .25 * st[1:, cv.CC_STAT_AREA].max(); keep[0] = False
    return cv.resize(keep[lab].astype(np.uint8), (w, h), interpolation=cv.INTER_NEAREST) > 0


def build(site, name, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    shape = site.base.shape
    if name == 'lot':
        f = site.cam['focal_px']
        horizon = shape[0] / 2 - f * np.tan(np.deg2rad(abs(site.cam['pitch_deg'])))
        mask = pavement(site.base, max(0, horizon + .03 * shape[0]))
    elif name == 'cars':
        from ...lane1.models import detector
        weights = Path(__file__).resolve().parents[4] / '.deps/yolo11m-seg.pt'
        if not weights.is_file():
            raise ValueError('no local vehicle weights (.deps/yolo11m-seg.pt); pass --cars')
        det = detector(site.base, 'coco', np.ones(shape[:2], bool), weights=weights, vehicle_masks=True)
        mask = np.zeros(shape[:2], np.uint8)
        for obj in det['rows']:
            if 'polygon' in obj:
                cv.fillPoly(mask, [np.asarray(obj['polygon'], np.int32)], 1)
            else:
                a, b, c, d = obj['bbox']; mask[b:d, a:c] = 1
        mask = mask > 0
    else:
        raise ValueError(name)
    if not cv.imwrite(str(path), mask.astype(np.uint8) * 255):
        raise OSError(f'cannot write {path}')
