"""The drone photo as stripe evidence, in overhead coordinates.

An aerial can show WHERE a blue structure is and still not resolve its hatch (block-compressed
colour, 4 in stripes a pixel or two wide). The drone photo usually does. This module maps the photo
onto the overhead frame with a ground-plane homography fitted from the tracer's own photo matches
(``layout.json`` ``matches``: ``aerial_px`` <-> ``photo_px``), resamples a patch of the photo into
the overhead pixel grid, and corrects that patch's remaining local shift against the aerial by
phase correlation of thin bright marks (the stall lines both images show). Everything is measured
from the two images and the matches; nothing here knows any particular lot.
"""
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .views import PAINT_WIDTH_FT, px

MIN_MATCHES = 8            # a ground homography needs at least this many photo matches
RANSAC_FRAC = .004         # RANSAC reprojection threshold as a share of the photo's longer side
OVERSAMPLE = 4             # photo resampled this many times finer, then area-averaged to the grid
MAX_SHIFT_FT = 4.          # a local shift larger than this is not trusted
MIN_SHIFT_RESPONSE = .05   # phase-correlation peak needed before a shift is applied
MIN_PHOTO_SCALE = .35      # photo px per overhead px (smaller singular value) below this is too coarse


@dataclass
class PhotoEvidence:
    photo: np.ndarray       # BGR drone photo
    H: np.ndarray           # overhead px -> photo px
    inliers: int
    err_px: float           # median reprojection error of the inlier matches, photo px

    def info(self):
        return dict(source='drone photo via ground homography', matches_used=self.inliers,
                    match_err_photo_px=round(self.err_px, 2))

    def patch(self, x0, y0, x1, y1, scale=1):
        """(bgr, valid, photo_scale): the photo resampled onto overhead pixels [x0,x1) x [y0,y1), at
        `scale` output pixels per overhead pixel; output pixel (u, v) is centred on overhead point
        (x0 + u / scale, y0 + v / scale)."""
        F = max(1, int(scale))
        w, h = int(x1 - x0) * F, int(y1 - y0) * F
        k = OVERSAMPLE
        c = (k - 1) / (2. * k * F)          # area-averaging k x k fine pixels centres them on (u, v)
        T = np.array([[1. / (k * F), 0, x0 - c], [0, 1. / (k * F), y0 - c], [0, 0, 1]])
        big = cv.warpPerspective(self.photo, self.H @ T, (w * k, h * k),
                                 flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_CONSTANT)
        ones = np.full(self.photo.shape[:2], 255, np.uint8)
        vbig = cv.warpPerspective(ones, self.H @ T, (w * k, h * k), flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP)
        bgr = cv.resize(big, (w, h), interpolation=cv.INTER_AREA)
        valid = cv.resize(vbig, (w, h), interpolation=cv.INTER_AREA) > 250
        return bgr, valid, self.scale((x0 + x1) / 2., (y0 + y1) / 2.)

    def scale(self, x, y):
        """Photo px per overhead px near (x, y): the smaller singular value of the local Jacobian."""
        p = np.array([[[x, y], [x + 1., y], [x, y + 1.]]])
        q = cv.perspectiveTransform(p, self.H)[0]
        J = np.c_[q[1] - q[0], q[2] - q[0]]
        return float(np.linalg.svd(J, compute_uv=False).min())


def evidence(layout, photo):
    """A PhotoEvidence from the layout's photo matches, or None when there are too few."""
    if photo is None:
        return None
    M = [m for m in layout.get('matches', []) if m.get('aerial_px') and m.get('photo_px')]
    if len(M) < MIN_MATCHES:
        return None
    A = np.array([m['aerial_px'] for m in M], float)
    P = np.array([m['photo_px'] for m in M], float)
    thr = RANSAC_FRAC * max(photo.shape[:2])
    H, inl = cv.findHomography(A, P, cv.RANSAC, thr)
    if H is None or inl is None or int(inl.sum()) < MIN_MATCHES:
        return None
    inl = inl.ravel() > 0
    e = np.hypot(*(cv.perspectiveTransform(A[inl][None], H)[0] - P[inl]).T)
    return PhotoEvidence(photo, H, int(inl.sum()), float(np.median(e)))


def _thin_bright(bgr, pixel_ft):
    k = max(3, int(round(px(4 * PAINT_WIDTH_FT, pixel_ft))) | 1)
    lum = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY).astype(np.float32)
    th = lum - cv.morphologyEx(lum, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k)))
    return th / (float(np.percentile(th, 99)) + 1e-6)


def local_shift(aerial_bgr, photo_bgr, valid, pixel_ft):
    """(dx, dy, response): shift that moves the photo patch onto the aerial patch, from the thin
    bright marks both show. (0, 0, r) when the peak is weak or the shift is implausibly large."""
    a = _thin_bright(aerial_bgr, pixel_ft)
    b = _thin_bright(photo_bgr, pixel_ft) * valid
    a = a * valid
    win = cv.createHanningWindow(a.shape[::-1], cv.CV_32F)
    (dx, dy), r = cv.phaseCorrelate(b.astype(np.float32), a.astype(np.float32), win)
    if r < MIN_SHIFT_RESPONSE or np.hypot(dx, dy) * pixel_ft > MAX_SHIFT_FT:
        return 0., 0., float(r)
    return float(dx), float(dy), float(r)


def aligned_patch(ev, aerial_crop, x0, y0, pixel_ft):
    """The photo patch for an aerial crop whose top-left is (x0, y0), shifted onto the aerial.
    Returns (bgr, valid, info) or (None, None, info) where the photo is missing or too coarse."""
    h, w = aerial_crop.shape[:2]
    bgr, valid, scale = ev.patch(x0, y0, x0 + w, y0 + h)
    info = dict(ev.info(), photo_px_per_overhead_px=round(scale, 2))
    if scale < MIN_PHOTO_SCALE or valid.mean() < .5:
        info['used'] = False
        info['why'] = 'photo too coarse here' if scale < MIN_PHOTO_SCALE else 'patch mostly outside the photo'
        return None, None, info
    dx, dy, r = local_shift(aerial_crop, bgr, valid, pixel_ft)
    if dx or dy:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        bgr = cv.warpAffine(bgr, M, (w, h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        valid = cv.warpAffine(valid.astype(np.uint8), M, (w, h), flags=cv.INTER_NEAREST) > 0
    info.update(used=True, shift_ft=[round(dx * pixel_ft, 2), round(dy * pixel_ft, 2)], shift_response=round(r, 3))
    return bgr, valid, info
