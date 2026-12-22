"""Paint lit by the slab, and the layer stack slab -> paint -> standing objects -> wires.

The paint colour is a fixed palette (sunlit yellow, blue). On the photo it takes the slab's medium-scale light
(shadows darken paint too), the asphalt's fine texture, and dark cracks and specks show through it. Standing
objects and wires are the slab's own pixels kept on top: where their alpha is 1 the paint is hidden.
"""
import cv2 as cv
import numpy as np

from .marks import NEUTRAL_BGR, PALETTE_BGR

GAMMA = 2.2
OPACITY = .92


def light_maps(slab, pavement):
    """(light, texture, through): medium-scale light vs sunlit asphalt, fine texture, crack see-through (float32)."""
    lin = (slab.astype(np.float32) / 255.) ** GAMMA
    lum = lin @ np.array([.114, .587, .299], np.float32)
    ref = float(np.percentile(lum[pavement], 70)) if pavement.any() else float(lum.mean())
    med = cv.GaussianBlur(lum, (0, 0), 3)
    light = np.clip(med / ref, .15, 1.6)
    tex = np.clip(lum / (med + 1e-4), .7, 1.3)
    m4 = cv.GaussianBlur(lum, (0, 0), 4)
    dark = np.clip((m4 - lum) / (.35 * m4 + 1e-4), 0, 1)
    through = 1 - np.clip(dark * 1.6, 0, .9)
    return light, tex, through


def compose(slab, alphas, keep, pavement, layers=None, opacity=OPACITY, gain=None):
    """Final picture (uint8) and the paint layer (BGRA uint8) from per-colour coverage on the photo.

    keep: float32 0-1, where paint may show (pavement x (1 - standing objects) x (1 - wires)).
    gain: float32 per-pixel contrast lift (RE-090 visibility): the paint's shading moves away from the local pavement
    (the slab blurred at the light map's scale) by this share, so its texture and crack shading scale with it.
    None (RE-087) leaves the paint as it is.
    """
    light, tex, through = light_maps(slab, pavement)
    lin = (slab.astype(np.float32) / 255.) ** GAMMA
    local = cv.GaussianBlur(lin, (0, 0), 3) if gain is not None else None
    out = lin.copy(); total = np.zeros(slab.shape[:2], np.float32)
    paint_rgb = np.zeros_like(lin)
    for c, a in alphas.items():
        a = np.clip(a, 0, 1) * opacity * keep * through
        col = (np.array(NEUTRAL_BGR if c == 'white' else PALETTE_BGR[c], np.float32) / 255.) ** GAMMA
        shade = col[None, None, :] * (light * tex)[..., None]
        if gain is not None:
            shade = np.clip(shade + gain[..., None] * (shade - local), 0, 1)
        out = out * (1 - a[..., None]) + shade * a[..., None]
        paint_rgb = paint_rgb * (1 - a[..., None]) + shade * a[..., None]
        total = total + a * (1 - total)
    res = (np.clip(out, 0, 1) ** (1 / GAMMA) * 255).round().astype(np.uint8)
    lay = np.zeros(slab.shape[:2] + (4,), np.uint8)
    nz = total > 1e-3
    lay[..., :3][nz] = (np.clip(paint_rgb[nz] / total[nz, None], 0, 1) ** (1 / GAMMA) * 255).round().astype(np.uint8)
    lay[..., 3] = (np.clip(total, 0, 1) * 255).round().astype(np.uint8)
    return res, lay


def wire_alpha(slab, hint, pavement, grow=3, thr=10.):
    """Soft alpha of overhead wires (and their thin shadows) on the pavement: dark thin ridges near the hint mask."""
    lum = cv.cvtColor(slab, cv.COLOR_BGR2GRAY).astype(np.float32)
    bh = cv.morphologyEx(lum, cv.MORPH_BLACKHAT, cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9)))
    near = cv.dilate(hint.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) > 0
    a = np.clip((bh - thr * .5) / thr, 0, 1) * near
    return cv.GaussianBlur(a.astype(np.float32), (0, 0), .6) * pavement
