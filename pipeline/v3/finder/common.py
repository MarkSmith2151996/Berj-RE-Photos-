"""Small shared helpers: image I/O, JSON, scale unit and photometric transforms.

``image``/``write``/``dump``/``load``/``sha`` are small copies of the helpers in
``pipeline/v3/front/common.py`` (that folder is being changed by other tasks, so the finder
keeps its own copy instead of importing it).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

REFERENCE_LONG_SIDE = 2048  # one "unit" is one pixel of a photo whose long side is 2048 px


def sha(path: Path) -> str:
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path: Path):
    return json.loads(Path(path).read_text())


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return round(v, 5) if np.isfinite(v) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def dump(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(_clean(value), indent=1) + '\n')
    tmp.replace(path)


def image(path: Path, flags: int = cv.IMREAD_COLOR) -> np.ndarray:
    pixels = cv.imread(str(path), flags)
    if pixels is None:
        raise FileNotFoundError(path)
    return pixels


def write(path: Path, pixels: np.ndarray, quality: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params = [cv.IMWRITE_JPEG_QUALITY, quality or 88] if path.suffix.lower() in ('.jpg', '.jpeg') else [cv.IMWRITE_PNG_COMPRESSION, 3]
    if not cv.imwrite(str(path), pixels, params):
        raise OSError(path)


def unit(shape: tuple[int, ...]) -> float:
    """Pixels per unit: every spatial setting is in units, so it means the same on every photo."""
    return max(shape[0], shape[1]) / REFERENCE_LONG_SIDE


def upx(n: float, u: float, minimum: int = 1) -> int:
    return max(minimum, int(round(n * u)))


def odd(n: float) -> int:
    k = max(1, int(round(n)))
    return k if k % 2 else k + 1


def linear(bgr: np.ndarray) -> np.ndarray:
    """sRGB (uint8 BGR) to linear light, float32 0..1."""
    s = bgr.astype(np.float32) / 255.0
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4).astype(np.float32)


def log_lum(bgr: np.ndarray, floor: float) -> np.ndarray:
    """Log of linear luminance. Illumination multiplies reflectance, so in this domain a smooth
    relighting adds a smooth offset and band-pass detail stays put; ``floor`` tames dark noise."""
    lin = linear(bgr)
    y = 0.0722 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.2126 * lin[..., 2]
    return np.log(y + floor).astype(np.float32)


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return a
    return cv.GaussianBlur(a, (0, 0), sigma, borderType=cv.BORDER_REFLECT)


def hsv(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hue in degrees 0..360, saturation and value 0..1."""
    h = cv.cvtColor(bgr, cv.COLOR_BGR2HSV_FULL).astype(np.float32)
    return h[..., 0] * (360.0 / 256.0), h[..., 1] / 255.0, h[..., 2] / 255.0


def disk(r: int) -> np.ndarray:
    r = max(1, int(r))
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate(m: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return m.astype(bool)
    return cv.dilate(m.astype(np.uint8), disk(r)) > 0


def erode(m: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return m.astype(bool)
    return cv.erode(m.astype(np.uint8), disk(r)) > 0


def clip_box(box, shape) -> list[int]:
    h, w = shape[:2]
    x0, y0, x1, y1 = box
    return [int(max(0, min(w, x0))), int(max(0, min(h, y0))), int(max(0, min(w, x1))), int(max(0, min(h, y1)))]


def grow_box(box, pad: float, shape, square_min: float = 0) -> list[int]:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw = max((x1 - x0) / 2 + pad, square_min / 2)
    hh = max((y1 - y0) / 2 + pad, square_min / 2)
    return clip_box([cx - hw, cy - hh, cx + hw, cy + hh], shape)


def box_iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def box_overlap(a, b) -> int:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def box_area(b) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def box_gap(a, b) -> float:
    dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    return float(np.hypot(dx, dy))


def union_box(boxes) -> list[int]:
    boxes = list(boxes)
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def mask_box(m: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
