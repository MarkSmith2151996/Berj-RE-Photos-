"""Native-scale CPU fills. BGR8 in/out; callers authorize the binary edit mask."""
from functools import lru_cache
import os
from pathlib import Path

import cv2 as cv
import numpy as np


class FillBlocked(ValueError):
    """There is no safe local reference for this mask."""


def validate(base, mask):
    if base.dtype != np.uint8 or base.ndim != 3 or base.shape[2] != 3:
        raise ValueError('expected BGR8 image')
    if mask.dtype != np.uint8 or mask.shape != base.shape[:2] or np.any((mask != 0) & (mask != 255)):
        raise ValueError('expected aligned 0/255 uint8 mask')


def crop_box(mask, pad):
    x, y, w, h = cv.boundingRect(mask)
    H, W = mask.shape
    return (max(0, x-pad), max(0, y-pad), min(W, x+w+pad), min(H, y+h+pad))


def plane(image, support, domain):
    """Fit a clipped local color trend, excluding luminance/color outliers."""
    y, x = np.nonzero(support)
    stride = max(1, len(y)//5000)
    y, x = y[::stride], x[::stride]
    values = image[y, x].astype(np.float32)
    h, w = domain.shape
    d = np.column_stack((np.ones(len(x)), x/w-.5, y/h-.5))
    chosen = np.ones(len(x), bool)
    for _ in range(3):
        coef = np.linalg.lstsq(d[chosen], values[chosen], rcond=None)[0]
        error = np.linalg.norm(values-d@coef, axis=1)
        chosen = error <= max(4., float(np.quantile(error, .75)))
    center = np.median(values, axis=0)
    yy, xx = np.ogrid[:h, :w]
    coef[1:] = np.clip(coef[1:], -18, 18)
    p = coef[0] + (xx[..., None]/w-.5)*coef[1] + (yy[..., None]/h-.5)*coef[2]
    return np.clip(p, center-15, center+15).astype(np.float32)


class Pavement:
    """Reusable source index; pass verified road and all known protected/occupied pixels."""
    def __init__(self, base, road, excluded):
        gray = cv.cvtColor(base, cv.COLOR_BGR2GRAY)
        broad = cv.GaussianBlur(gray, (0, 0), 12).astype(np.int16) - gray
        grad = cv.morphologyEx(gray, cv.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
        valid = (road != 0) & (excluded == 0) & (np.abs(broad) < 13) & (grad < 24)
        self.valid = cv.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8))
        self.base = base

    def tiles(self, box, mask, target):
        """Rank real, overlapping Berj-style tiles by depth, tone and grain."""
        x, y, u, v = box
        cy = y + cv.boundingRect(mask)[1] + cv.boundingRect(mask)[3] / 2
        band = max(90, round(self.base.shape[0]*.05))
        top, bottom = max(0, int(cy-band)), min(len(self.valid), int(cy+band)+1)
        valid = self.valid[top:bottom].copy()
        valid[max(y-top, 0):min(v-top, len(valid)), x:u] &= np.uint8(
            mask[max(top-y, 0):min(bottom-y, len(mask))] == 0)
        dist = cv.distanceTransform(np.pad(valid, 1), cv.DIST_L2, cv.DIST_MASK_PRECISE)[1:-1, 1:-1]
        mean = np.median(target, axis=0)
        grain = np.median(np.abs(target-mean))
        for side in (96, 64, 48, 32, 24, 16):
            yy, xx = np.nonzero(dist[::8, ::8] >= side*.71)
            yy, xx = yy*8+top, xx*8
            order = np.argsort((xx-(x+u)*.5)**2 + ((yy-cy)*3)**2)[:600]
            ranked = []
            for i in order:
                a, b = int(xx[i]-side//2), int(yy[i]-side//2)
                if a < 0 or b < top or a+side > self.valid.shape[1] or b+side > bottom:
                    continue
                if not valid[b-top:b-top+side, a:a+side].all():
                    continue
                tile = self.base[b:b+side, a:a+side].astype(np.float32)
                median = np.median(tile, axis=(0, 1))
                if np.max(np.abs(median-mean)) > 28:
                    continue
                score = (np.linalg.norm(median-mean) + .055*abs(yy[i]-cy)
                         + abs(np.median(np.abs(tile-median))-grain))
                ranked.append((score, a, b, tile))
            selected = []
            for _, a, b, tile in sorted(ranked, key=lambda r: r[0]):
                if all(abs(a-c)+abs(b-d) >= side*.65 for c, d, _ in selected):
                    selected.append((a, b, tile))
                if len(selected) == 12:
                    break
            if selected:
                return selected
        raise FillBlocked('no clean same-depth asphalt exemplar matches the ring')


def quilt(tiles, shape, sigma):
    h, w = shape
    side = tiles[0][2].shape[0]
    step = max(8, round(side*.66))
    window = np.maximum(.02, np.outer(np.hanning(side+2)[1:-1], np.hanning(side+2)[1:-1])).astype(np.float32)
    canvas, weights = np.zeros((h, w, 3), np.float32), np.zeros(shape, np.float32)
    sources = [t-cv.GaussianBlur(t, (0, 0), sigma) for _, _, t in tiles]
    rng = np.random.default_rng(714)
    for y in range(0, h, step):
        for x in range(0, w, step):
            a, b = min(h-y, side), min(w-x, side)
            k = window[:a, :b]
            tile = sources[rng.integers(len(sources))]
            if rng.integers(2):
                tile = tile[:, ::-1]
            canvas[y:y+a, x:x+b] += tile[:a, :b]*k[..., None]
            weights[y:y+a, x:x+b] += k
    return canvas/weights[..., None]


@lru_cache(maxsize=1)
def cpu_lama():
    import torch
    path = Path(os.environ.get('LAMA_MODEL') or Path(torch.hub.get_dir())/'checkpoints/big-lama.pt')
    if not path.is_file():
        raise FillBlocked(f'local LaMa checkpoint missing: {path}')
    model = torch.jit.load(str(path), map_location='cpu').eval()
    return model


def native_lama(image, mask):
    import torch
    h, w = mask.shape
    pad = ((0, (-h)%8), (0, (-w)%8))
    rgb = np.pad(image[..., ::-1], (*pad, (0, 0)), mode='edge')
    binary = np.pad(mask, pad, mode='edge')
    with torch.inference_mode():
        raw = cpu_lama()(torch.from_numpy(rgb).permute(2, 0, 1)[None].float()/255,
                         torch.from_numpy(binary)[None, None].float()/255)
    return raw[0, [2, 1, 0], :h, :w].permute(1, 2, 0).numpy()*255


def _fill(base, mask, pavement, method):
    validate(base, mask)
    if not mask.any():
        return base.copy(), {}
    if pavement is None:
        pavement = Pavement(base, np.full(mask.shape, 255, np.uint8), mask)
    elif pavement.base is not base:
        raise ValueError('pavement index must use the immutable input image')
    box = crop_box(mask, 64)
    x, y, u, v = box
    src, region = base[y:v, x:u], mask[y:v, x:u]
    inside = region != 0
    dist_out = cv.distanceTransform((~inside).astype(np.uint8), cv.DIST_L2, 5)
    ring = (dist_out >= 6) & (dist_out <= 36) & (pavement.valid[y:v, x:u] != 0)
    if ring.sum() < 60:
        raise FillBlocked('fewer than 60 clean road ring pixels')
    trend = plane(src, ring, region)
    tiles = pavement.tiles(box, region, src[ring])
    grain = quilt(tiles, region.shape, 2 if method == 'lama' else 5)
    if method == 'lama':
        pred = native_lama(src, region)
        # Use only mask-supported prediction to avoid blurring dark rim pixels into the fill.
        weights = cv.GaussianBlur(inside.astype(np.float32), (0, 0), 2)
        tone = cv.GaussianBlur(pred*inside[..., None], (0, 0), 2)/np.maximum(weights[..., None], 1e-6)
        inner = cv.distanceTransform(inside.astype(np.uint8), cv.DIST_L2, 5) >= 5
        baseline = np.median((tone-trend)[inner if inner.any() else inside], axis=0)
        # Suppress hallucinated broad shadows while retaining modest LaMa variation.
        trend += .7*np.clip(tone-trend-baseline, -10, 10)
    distance = cv.distanceTransform(inside.astype(np.uint8), cv.DIST_L2, 5)
    alpha = np.clip(distance/5, 0, 1)[..., None]
    output = base.copy()
    output[y:v, x:u][inside] = np.uint8(np.clip(np.rint((src*(1-alpha)+(trend+grain)*alpha)[inside]), 0, 255))
    return output, {'ring_pixels': int(ring.sum()), 'bbox': list(box), 'exemplars': [
        [a, b, a+t.shape[1], b+t.shape[0]] for a, b, t in tiles]}


def fill_lama(base: np.ndarray, mask: np.ndarray, *, pavement: Pavement | None = None) -> np.ndarray:
    """Fill the authorized mask with native-resolution CPU LaMa and real grain."""
    return _fill(base, mask, pavement, 'lama')[0]


def fill_patch(base: np.ndarray, mask: np.ndarray, *, pavement: Pavement | None = None) -> np.ndarray:
    """Quilt same-depth asphalt onto a robust ring color/luminance plane."""
    return _fill(base, mask, pavement, 'patch')[0]
