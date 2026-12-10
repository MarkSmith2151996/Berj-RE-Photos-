"""Colour boosts that make faint paint visible, and the paint masks the checks and scores use.

The method's three boosts (spec v2.2 as summarised in RE-060):
- blue excess  B - (R+G)/2, stretched on the lot's own percentiles;
- saturation x2.6 then contrast x1.35;
- a local B-R Gaussian residual: (B-R) smoothed a little, minus its own local mean.

Every size is in feet and turned into pixels with the overhead's own ft/px, so nothing here
depends on one photo.
"""
import cv2 as cv
import numpy as np
from PIL import Image, ImageEnhance

SAT_GAIN = 2.6
CONTRAST_GAIN = 1.35
RESIDUAL_SIGMA_FT = 0.95     # the method's 2.2 px residual sigma, expressed in ground feet
NOISE_SIGMA_FT = 0.25
PAINT_WIDTH_FT = 0.33        # a painted line is about 4 in wide


def px(ft, pixel_ft):
    """Feet to pixels for this overhead."""
    return float(ft) / float(pixel_ft)


def _stretch(a, lo=1., hi=99.5, mask=None):
    v = a[mask] if mask is not None and mask.any() else a.reshape(-1)
    p0, p1 = np.percentile(v, [lo, hi])
    return np.clip((a - p0) * 255. / max(p1 - p0, 1e-6), 0, 255).astype(np.uint8)


def blue_excess(bgr):
    """B - (R+G)/2 as float (positive where paint is bluer than grey pavement)."""
    b, g, r = [bgr[..., i].astype(np.float32) for i in range(3)]
    return b - (r + g) / 2.


def yellow_excess(bgr):
    """(R+G)/2 - B as float (positive on yellow paint)."""
    b, g, r = [bgr[..., i].astype(np.float32) for i in range(3)]
    return (r + g) / 2. - b


def br_residual(bgr, pixel_ft, sigma_ft=RESIDUAL_SIGMA_FT):
    """Local B-R residual: (B-R) lightly smoothed minus its Gaussian local mean."""
    b, r = bgr[..., 0].astype(np.float32), bgr[..., 2].astype(np.float32)
    d = b - r
    s0 = max(.5, px(NOISE_SIGMA_FT, pixel_ft))
    s1 = max(1., px(sigma_ft, pixel_ft))
    return cv.GaussianBlur(d, (0, 0), s0) - cv.GaussianBlur(d, (0, 0), s1 * 2.)


def white_tophat(bgr, pixel_ft, width_ft=PAINT_WIDTH_FT):
    """Bright thin marks: luminance minus its opening with a disc a few line widths across."""
    lum = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY).astype(np.float32)
    k = max(3, int(round(px(width_ft * 4, pixel_ft))) | 1)
    se = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
    return lum - cv.morphologyEx(lum, cv.MORPH_OPEN, se)


def saturation_boost(bgr):
    """Saturation x2.6 then contrast x1.35 (PIL enhancers), returned as BGR."""
    im = Image.fromarray(cv.cvtColor(bgr, cv.COLOR_BGR2RGB))
    im = ImageEnhance.Contrast(ImageEnhance.Color(im).enhance(SAT_GAIN)).enhance(CONTRAST_GAIN)
    return cv.cvtColor(np.asarray(im), cv.COLOR_RGB2BGR)


def view(bgr, mode, pixel_ft):
    """One display view of a crop: raw | blue | sat | resid | white | yellow (all BGR uint8)."""
    if mode == 'raw':
        return bgr.copy()
    if mode == 'sat':
        return saturation_boost(bgr)
    if mode == 'blue':
        g = _stretch(blue_excess(bgr), 50, 99.7)
        return cv.applyColorMap(g, cv.COLORMAP_INFERNO)
    if mode == 'resid':
        g = _stretch(br_residual(bgr, pixel_ft), 50, 99.7)
        return cv.applyColorMap(g, cv.COLORMAP_INFERNO)
    if mode == 'white':
        g = _stretch(white_tophat(bgr, pixel_ft), 50, 99.7)
        return cv.cvtColor(g, cv.COLOR_GRAY2BGR)
    if mode == 'yellow':
        g = _stretch(yellow_excess(bgr), 50, 99.7)
        return cv.applyColorMap(g, cv.COLORMAP_INFERNO)
    raise ValueError(f'unknown view {mode}')


def robust_cut(a, mask=None, k=4.):
    """median + k * MAD of `a` inside `mask` (the threshold for 'clearly above pavement')."""
    v = a[mask] if mask is not None and mask.any() else a.reshape(-1)
    v = v[np.isfinite(v)]
    med = float(np.median(v)); mad = float(np.median(np.abs(v - med))) * 1.4826 + 1e-6
    return med + k * mad


def paint_masks(bgr, pixel_ft, valid=None, k=4.):
    """Boolean masks of likely paint: white (bright thin), blue (B-R residual or blue excess), yellow.

    Thin-mark filters keep car bodies out mostly; car edges still leak in, which is why the
    tracer never uses these masks alone to draw anything (they only score and snap).
    """
    th = white_tophat(bgr, pixel_ft)
    rs = br_residual(bgr, pixel_ft)
    be = blue_excess(bgr) - cv.GaussianBlur(blue_excess(bgr), (0, 0), max(2., px(3., pixel_ft)))
    ye = yellow_excess(bgr) - cv.GaussianBlur(yellow_excess(bgr), (0, 0), max(2., px(3., pixel_ft)))
    white = th > robust_cut(th, valid, k)
    blue = (rs > robust_cut(rs, valid, k)) & (be > robust_cut(be, valid, k - 1))
    yellow = (ye > robust_cut(ye, valid, k)) & (th > robust_cut(th, valid, 1.))
    if valid is not None:
        white &= valid; blue &= valid; yellow &= valid
    return dict(white=white, blue=blue, yellow=yellow, any=white | blue | yellow)
