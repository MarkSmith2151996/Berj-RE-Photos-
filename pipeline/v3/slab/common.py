"""Shared helpers for the clean-slab tool.

Every length is expressed in per-mille of the image width (`Units.pm`) and every
contrast threshold in units of the local pavement noise, so nothing here is tied
to one photo's pixel counts.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np

# Class codes written to map.png. Order is the legend order.
CLASSES = (
    (0, 'outside', 'outside the lot outline', (0, 0, 0)),
    (1, 'pavement', 'open pavement', (120, 120, 120)),
    (2, 'vehicle', 'temporary: vehicle or person', (255, 0, 255)),
    (3, 'shadow', 'temporary: shadow of a removed object', (140, 0, 140)),
    (4, 'temporary', 'temporary: trash, carts, water, unidentified object', (255, 140, 200)),
    (5, 'paint', 'old paint marking', (255, 230, 0)),
    (6, 'crack', 'condition: crack or joint', (0, 255, 255)),
    (7, 'patch', 'condition: patch', (0, 90, 255)),
    (8, 'stain', 'condition: stain', (0, 170, 110)),
    (9, 'ground_fixture', 'ground fixture: manhole, pad, grate, drain', (255, 255, 255)),
    (10, 'fixture', 'kept fixture: pole, base, corral, curb, bollard, island, sign', (255, 60, 30)),
    (11, 'wire', 'kept fixture: overhead wire', (255, 150, 60)),
)
CODE = {name: code for code, name, _, _ in CLASSES}
NAME = {code: name for code, name, _, _ in CLASSES}
TEMPORARY = (CODE['vehicle'], CODE['shadow'], CODE['temporary'])
CONDITION = (CODE['crack'], CODE['patch'], CODE['stain'])
KEPT = (CODE['fixture'], CODE['wire'])


class Units:
    """Lengths as per-mille of the image width (1 pm = 5.28 px on a 5280 px frame)."""

    def __init__(self, width: int, scale: float = 1.0):
        self.width = int(width)
        self.scale = float(scale)

    def pm(self, value: float, minimum: int = 1) -> int:
        return max(minimum, int(round(value * self.scale * self.width / 1000.0)))

    def area(self, value: float, minimum: int = 1) -> int:
        """Area given in square per-mille of the width."""
        return max(minimum, int(round(value * (self.scale * self.width / 1000.0) ** 2)))

    def odd(self, value: float) -> int:
        return self.pm(value) | 1


def read(path, flags=cv.IMREAD_COLOR) -> np.ndarray:
    pixels = cv.imread(str(path), flags)
    if pixels is None:
        raise FileNotFoundError(str(path))
    return pixels


def read_mask(path, shape=None) -> np.ndarray:
    m = read(path, cv.IMREAD_UNCHANGED)
    if m.ndim == 3:
        m = m[..., -1] if m.shape[2] == 4 else m.max(axis=2)
    m = m > 0
    if shape is not None and m.shape != tuple(shape[:2]):
        raise ValueError(f'{path}: mask {m.shape} does not match frame {tuple(shape[:2])}')
    return m


def write(path, pixels, params=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(path), pixels, params or []):
        raise OSError(str(path))


def write_mask(path, mask) -> None:
    write(path, mask.astype(np.uint8) * 255)


def write_jpeg(path, pixels, quality=92) -> None:
    write(path, pixels, [cv.IMWRITE_JPEG_QUALITY, quality])


def dump(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, allow_nan=False, default=_plain) + '\n')


def load(path):
    return json.loads(Path(path).read_text())


def _plain(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def sha(path) -> str:
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def u8(pixels) -> np.ndarray:
    return np.rint(np.clip(pixels, 0, 255)).astype(np.uint8)


def ellipse(r: int) -> np.ndarray:
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate(mask, r: int) -> np.ndarray:
    """Radius dilation by distance transform (cost independent of the radius)."""
    if r <= 0:
        return mask.astype(bool)
    if not mask.any():
        return np.zeros(mask.shape, bool)
    return cv.distanceTransform((~mask.astype(bool)).astype(np.uint8), cv.DIST_L2, 5) <= r


def erode(mask, r: int) -> np.ndarray:
    if r <= 0:
        return mask.astype(bool)
    return cv.distanceTransform(mask.astype(np.uint8), cv.DIST_L2, 5) > r


def inward(mask, radius: int) -> np.ndarray:
    """0..255 alpha that reaches full strength `radius` px inside the mask edge."""
    d = cv.distanceTransform(mask.astype(np.uint8), cv.DIST_L2, 5)
    t = np.clip(d / max(1, radius), 0, 1)
    return u8(255 * t * t * (3 - 2 * t))


def blend(dst, src, alpha) -> np.ndarray:
    """Exact integer normal blend, identical to the PSD recompose arithmetic."""
    a = alpha[..., None].astype(np.uint16)
    return ((dst.astype(np.uint16) * (255 - a) + src.astype(np.uint16) * a + 127) // 255).astype(np.uint8)


def bbox(mask, pad: int = 0):
    ys, xs = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
    if not len(ys):
        return None
    h, w = mask.shape
    return (max(0, int(xs[0]) - pad), max(0, int(ys[0]) - pad),
            min(w, int(xs[-1]) + 1 + pad), min(h, int(ys[-1]) + 1 + pad))


def sl(box):
    x, y, r, b = box
    return np.s_[y:b, x:r]


def components(mask, minimum: int = 1):
    """Yield (box, local_mask, area) for 8-connected components of at least `minimum` px."""
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < minimum:
            continue
        yield (x, y, x + w, y + h), labels[y:y + h, x:x + w] == i, area


def remove_small(mask, minimum: int) -> np.ndarray:
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv.CC_STAT_AREA] >= minimum
    keep[0] = False
    return keep[labels]


def masked_blur(values, valid, sigma: float, floor: float = 0.02):
    """Gaussian mean of `values` over `valid` only, computed on a reduced grid for broad sigmas."""
    v = valid.astype(np.float32)
    step = 1
    while sigma / step > 6 and step < 16:
        step *= 2
    if step > 1:
        h, w = values.shape[:2]
        small = (max(1, w // step), max(1, h // step))
        num = cv.resize(values * v, small, interpolation=cv.INTER_AREA)
        den = cv.resize(v, small, interpolation=cv.INTER_AREA)
        num = cv.GaussianBlur(num, (0, 0), sigma / step)
        den = cv.GaussianBlur(den, (0, 0), sigma / step)
        mean = num / np.maximum(den, 1e-4)
        return (cv.resize(mean, (w, h), interpolation=cv.INTER_LINEAR),
                cv.resize(den, (w, h), interpolation=cv.INTER_LINEAR))
    num = cv.GaussianBlur(values * v, (0, 0), sigma)
    den = cv.GaussianBlur(v, (0, 0), sigma)
    return num / np.maximum(den, 1e-4), den


class Pavement:
    """Local pavement appearance of one image inside a region.

    `tone` is the local pavement colour (Lab), `noise` the local grain sigma of
    the lightness channel, `z` the signed lightness deviation in noise units and
    `chroma` the colour deviation from the local pavement colour in noise units.
    """

    def __init__(self, bgr, region, units: Units, exclude=None, rounds: int = 3):
        lab = cv.cvtColor(bgr, cv.COLOR_BGR2LAB).astype(np.float32)
        self.L, self.a, self.b = lab[..., 0], lab[..., 1], lab[..., 2]
        sigma = units.pm(5.0)
        valid = region.copy()
        if exclude is not None:
            valid &= ~exclude
        for _ in range(rounds):
            tone, weight = masked_blur(self.L, valid, sigma)
            r = self.L - tone
            spread = 1.4826 * float(np.median(np.abs(r[valid]))) if valid.any() else 4.0
            spread = max(spread, 1.0)
            outlier = np.abs(r) > 3.0 * spread
            valid = region & ~dilate(outlier & region, units.pm(0.6))
            if exclude is not None:
                valid &= ~exclude
        self.valid = valid
        self.support = weight
        self.tone = tone
        self.residual = self.L - tone
        mean_abs, _ = masked_blur(np.minimum(np.abs(self.residual), 3.0 * spread), valid, units.pm(12.0))
        self.global_noise = spread
        self.noise = np.clip(1.2533 * mean_abs, 0.6 * spread, 1.8 * spread)
        self.z = self.residual / self.noise
        ta, _ = masked_blur(self.a, valid, sigma)
        tb, _ = masked_blur(self.b, valid, sigma)
        self.da, self.db = self.a - ta, self.b - tb
        cs = 1.4826 * float(np.median(np.hypot(self.da[valid], self.db[valid]))) if valid.any() else 2.0
        self.chroma_noise = max(cs, 0.8)
        self.chroma = np.hypot(self.da, self.db) / self.chroma_noise


class Progress:
    """Tiny progress file so a detached stage can be watched and resumed."""

    def __init__(self, path):
        self.path = Path(path)
        self.state = load(self.path) if self.path.exists() else {'stages': {}}

    def done(self, stage: str) -> bool:
        return self.state['stages'].get(stage, {}).get('status') == 'done'

    def _fresh(self) -> None:
        """Another process (a stage run again by the check) may have written since this one last read."""
        if self.path.exists():
            self.state = load(self.path)

    def mark(self, stage: str, status: str, **extra) -> None:
        self._fresh()
        row = self.state['stages'].setdefault(stage, {})
        row.update(status=status, at=time.strftime('%Y-%m-%dT%H:%M:%S'), **extra)
        dump(self.path, self.state)

    def note(self, stage: str, message: str) -> None:
        self._fresh()
        row = self.state['stages'].setdefault(stage, {})
        row.update(note=message, at=time.strftime('%Y-%m-%dT%H:%M:%S'))
        dump(self.path, self.state)


def colourise(class_map) -> np.ndarray:
    lut = np.zeros((256, 3), np.uint8)
    for code, _, _, rgb in CLASSES:
        lut[code] = rgb[::-1]
    return lut[class_map]


def write_class_map(path, class_map) -> None:
    """Palette PNG: pixel values are the class codes, colours are the legend colours."""
    from PIL import Image
    im = Image.fromarray(class_map.astype(np.uint8), mode='P')
    palette = [0] * 768
    for code, _, _, rgb in CLASSES:
        palette[3 * code:3 * code + 3] = list(rgb)
    im.putpalette(palette)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    im.save(path, optimize=False)


def read_class_map(path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(path))


def legend(path_json, path_png, class_map) -> dict:
    counts = np.bincount(class_map.ravel(), minlength=len(CLASSES))
    rows = [dict(code=code, name=name, meaning=meaning, rgb=list(rgb), pixels=int(counts[code]))
            for code, name, meaning, rgb in CLASSES]
    dump(path_json, rows)
    line, width = 30, 760
    card = np.full((line * len(rows) + 12, width, 3), 24, np.uint8)
    for i, row in enumerate(rows):
        y = 6 + i * line
        cv.rectangle(card, (8, y + 3), (44, y + line - 5), row['rgb'][::-1], -1)
        cv.rectangle(card, (8, y + 3), (44, y + line - 5), (200, 200, 200), 1)
        text = f"{row['code']:>2}  {row['name']}: {row['meaning']}  ({row['pixels']:,} px)"
        cv.putText(card, text, (54, y + 21), cv.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv.LINE_AA)
    write(path_png, card)
    return {row['name']: row['pixels'] for row in rows}
