"""Ground plane <-> photo through the camera map, and the top-down ground frames built on it.

The camera map is a plane homography from ground feet to photo pixels (`loop.json` ->
`placement.ground_to_photo`). A frame is a regular grid on the ground: `res` feet per pixel,
origin `g0` (feet), size (w, h). Every top-down picture (marks sheet, drone view, masks) uses one.
"""
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def apply(h, pts):
    p = np.asarray(pts, float).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(h, float).T
    return q[:, :2] / q[:, 2:3]


class Ground:
    """Camera map: ground feet -> photo px (`h`) and back."""

    def __init__(self, h):
        self.h = np.asarray(h, float); self.hi = np.linalg.inv(self.h)

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        for key in ('placement', 'camera'):
            if isinstance(d.get(key), dict) and 'ground_to_photo' in d[key]: d = d[key]
        return cls(d['ground_to_photo'])

    def to_photo(self, g): return apply(self.h, g)

    def to_ground(self, p): return apply(self.hi, p)

    def ppf(self, p):
        """Photo px per ground foot at photo points: (smaller axis, larger axis)."""
        g = self.to_ground(p)
        a = np.linalg.norm(self.to_photo(g + [.5, 0]) - self.to_photo(g - [.5, 0]), axis=1)
        b = np.linalg.norm(self.to_photo(g + [0, .5]) - self.to_photo(g - [0, .5]), axis=1)
        return np.minimum(a, b), np.maximum(a, b)

    def ppf_map(self, shape, step=16):
        """Per-pixel (min, max) photo px per foot over the photo, interpolated from a coarse grid."""
        h, w = shape[:2]; ys, xs = np.mgrid[0:h + step:step, 0:w + step:step]
        lo, hi = self.ppf(np.c_[xs.ravel(), ys.ravel()])
        up = lambda v: cv.resize(v.reshape(xs.shape).astype(np.float32), (w, h), interpolation=cv.INTER_LINEAR)
        return up(lo), up(hi)


class Frame:
    """A top-down grid on the ground: frame px = (R @ ground_ft - o) / res, size (w, h) px.

    R is orthonormal (it may reflect): `oriented` picks it so the photo's forward direction points up and the
    photo's right points right, so a top-down view reads like the photo and is never mirrored.
    """

    def __init__(self, g0, res, size, rot=None):
        self.R = np.eye(2) if rot is None else np.asarray(rot, float)
        self.g0 = np.asarray(g0, float); self.res = float(res); self.w, self.h = int(size[0]), int(size[1])
        a = np.eye(3); a[:2, :2] = self.R
        self.s = np.array([[1 / res, 0, -self.g0[0] / res], [0, 1 / res, -self.g0[1] / res], [0, 0, 1]]) @ a  # ground -> px

    @staticmethod
    def photo_rotation(ground, shape):
        """R mapping the photo's forward ground direction to frame up and photo right to frame right."""
        h, w = shape[:2]
        f = ground.to_ground([[w / 2, .62 * h]])[0] - ground.to_ground([[w / 2, .95 * h]])[0]; f /= np.linalg.norm(f)
        r = ground.to_ground([[.6 * w, .8 * h]])[0] - ground.to_ground([[.4 * w, .8 * h]])[0]
        r = r - (r @ f) * f; r /= np.linalg.norm(r)
        return np.array([r, -f])

    @classmethod
    def around(cls, ground, mask, res, margin=5., step=8, max_side=16000, oriented=False):
        """Frame covering the ground under the photo pixels of `mask` (the lot), plus a margin in feet."""
        rot = cls.photo_rotation(ground, mask.shape) if oriented else np.eye(2)
        ys, xs = np.where(mask[::step, ::step]); g = ground.to_ground(np.c_[xs * step, ys * step]) @ rot.T
        lo = np.percentile(g, .2, axis=0) - margin; hi = np.percentile(g, 99.8, axis=0) + margin
        res = max(res, float((hi - lo).max()) / max_side)
        return cls(lo, res, np.ceil((hi - lo) / res).astype(int) + 1, rot)

    def meta(self):
        return dict(g0=self.g0.tolist(), res=self.res, size=[self.w, self.h], rot=self.R.tolist())

    @classmethod
    def from_meta(cls, m):
        return cls(m['g0'], m['res'], m['size'], m.get('rot'))

    def to_px(self, g): return apply(self.s, g)

    def to_ground(self, px): return apply(np.linalg.inv(self.s), px)

    def photo_to_frame(self, ground):
        """Homography photo px -> frame px (for warping frame pictures onto the photo with WARP_INVERSE_MAP)."""
        return self.s @ ground.hi

    def frame_to_photo(self, ground):
        return ground.h @ np.linalg.inv(self.s)

    def to_photo_img(self, img, ground, shape, interp=cv.INTER_LINEAR, border=0):
        """Warp a frame picture onto the photo (dst = photo)."""
        return cv.warpPerspective(img, self.photo_to_frame(ground), (shape[1], shape[0]),
                                  flags=interp | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_CONSTANT, borderValue=border)

    def from_photo_img(self, img, ground, interp=cv.INTER_LINEAR, border=0):
        """Warp a photo picture into this frame (dst = frame)."""
        return cv.warpPerspective(img, self.frame_to_photo(ground), (self.w, self.h),
                                  flags=interp | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_CONSTANT, borderValue=border)


def boost(img, sat=1.9, gain=1.15):
    """Colour-boosted copy (faint blue and yellow paint stand out) for picking points and for reviewers."""
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 255); hsv[..., 2] = np.clip(hsv[..., 2] * gain, 0, 255)
    out = cv.cvtColor(hsv.astype(np.uint8), cv.COLOR_HSV2BGR)
    lab = cv.cvtColor(out, cv.COLOR_BGR2LAB); clahe = cv.createCLAHE(2.0, (16, 16))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv.cvtColor(lab, cv.COLOR_LAB2BGR)


def ticks(img, x0, y0, scale, step, color=(255, 0, 255), label=(0, 255, 255), unit=''):
    """Coordinate ticks and labels along the top and left edges of a zoomed crop (ChatGPT's tracing method).

    (x0, y0) is the source coordinate of the crop's top-left pixel; `scale` crop px per source unit.
    """
    h, w = img.shape[:2]
    xa = np.arange(np.ceil(x0 / step) * step, x0 + w / scale, step)
    ya = np.arange(np.ceil(y0 / step) * step, y0 + h / scale, step)
    for x in xa:
        u = int(round((x - x0) * scale)); cv.line(img, (u, 0), (u, h), color, 1)
        cv.putText(img, f'{x:g}{unit}', (u + 2, 14), cv.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 3, cv.LINE_AA)
        cv.putText(img, f'{x:g}{unit}', (u + 2, 14), cv.FONT_HERSHEY_SIMPLEX, .42, label, 1, cv.LINE_AA)
    for y in ya:
        v = int(round((y - y0) * scale)); cv.line(img, (0, v), (w, v), color, 1)
        cv.putText(img, f'{y:g}{unit}', (2, v - 3), cv.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 3, cv.LINE_AA)
        cv.putText(img, f'{y:g}{unit}', (2, v - 3), cv.FONT_HERSHEY_SIMPLEX, .42, label, 1, cv.LINE_AA)
    return img
