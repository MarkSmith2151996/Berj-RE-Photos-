"""Real paint from the measured marks: a fresh restriped version and a slightly worn one.

Every mark is drawn at its own ground width (a 4 inch stripe seen at that spot's scale) in its own
colour: the colour measured in the photo where the mark is in view, the traced colour where it is
hidden. Colours are sampled from the photo's own paint by the existing painter, which also carries
the slab's local brightness into the paint, so a stripe over a light concrete pad comes out a little
lighter than the same stripe over asphalt. Nothing is painted outside the lot or on a kept object.
"""
import cv2 as cv
import numpy as np

from .. import aerial_paint
from ..loop.site import tf
from . import marks as mk

STRIPE_FT = .34           # a standard 4 inch stripe
SHIFT = 4                 # sub-pixel bits for drawing


def local_scale(hm, p_ft):
    """Geometric-mean pixels per foot at a ground point."""
    p = np.asarray(p_ft, float)
    j = np.array([tf(hm, [p + [1, 0]])[0] - tf(hm, [p])[0], tf(hm, [p + [0, 1]])[0] - tf(hm, [p])[0]])
    return float(np.sqrt(abs(np.linalg.det(j))))


def width_px(sc, pts, factor=1.):
    """Stripe width in pixels at a photo position (from the ground map), never thinner than the photo can show."""
    c = np.asarray(pts, float).reshape(-1, 2).mean(axis=0)
    ft = tf(np.linalg.inv(sc.state.hg), [c])[0]
    if not np.isfinite(ft).all(): return 2.
    return float(np.clip(STRIPE_FT * local_scale(sc.state.hg, ft) * factor, 1.3, sc.w * .004))


def _stroke(alpha, a, b, w):
    a = np.asarray(a, float); b = np.asarray(b, float); d = b - a; n = np.linalg.norm(d)
    if n < .5 or not np.isfinite([a, b]).all(): return
    nrm = np.array([-d[1], d[0]]) / n * w / 2
    quad = np.array([a + nrm, b + nrm, b - nrm, a - nrm]) * (1 << SHIFT)
    cv.fillPoly(alpha, [np.rint(quad).astype(np.int32)], 255, cv.LINE_AA, SHIFT)


def coverage(sc, marks, factor=1.):
    """Per-colour paint coverage (uint8 alpha) for the live marks."""
    maps = {c: np.zeros((sc.h, sc.w), np.uint8) for c in ('white', 'yellow', 'blue')}
    for m in marks:
        if m.get('dropped'): continue
        col = m.get('color_measured') or m.get('color') or 'white'
        if col not in maps: col = 'white'
        a = maps[col]
        if m['kind'] == 'line':
            _stroke(a, m['ends'][0], m['ends'][1], width_px(sc, m['ends'], factor))
        elif m['kind'] == 'wedge':
            for p in m.get('pieces', []):
                ring = np.asarray(p['outline'], float)
                if len(ring) < 3: continue
                w = width_px(sc, ring, factor)
                for k in range(len(ring)): _stroke(a, ring[k], ring[(k + 1) % len(ring)], w)
                for s in p.get('stripes', []):
                    s = np.asarray(s, float)
                    for k in range(len(s) - 1): _stroke(a, s[k], s[k + 1], w)
        elif 'outline' in m:
            pts = np.asarray(m['outline'], float)
            if len(pts) >= 3 and np.isfinite(pts).all():
                cv.fillPoly(a, [np.rint(pts * (1 << SHIFT)).astype(np.int32)], 255, cv.LINE_AA, SHIFT)
        elif 'path' in m:
            pts = np.asarray(m['path'], float); w = width_px(sc, pts, factor)
            for k in range(len(pts) - 1): _stroke(a, pts[k], pts[k + 1], w)
    return maps


def render(sc, marks, *, factor=1., opacity=.97, soften=0., pads=None, pad_lift=1.06, tone=1.):
    """(fresh image, worn image, info). `pads` is an optional mask of concrete pads for a small extra lift."""
    permit = sc.allowed
    maps = coverage(sc, marks, factor)
    if soften > 0:
        maps = {k: cv.GaussianBlur(v, (0, 0), soften) for k, v in maps.items()}
    colors, info = aerial_paint.sample_colors(sc.base, maps, sc.vis > 0, True)
    slab_mean = float(np.median(cv.cvtColor(sc.slab, cv.COLOR_BGR2GRAY)[permit])) if permit.any() else 128.
    for k in colors:      # paint is never darker than the pavement it sits on, and never blown out
        c = np.asarray(colors[k], float) * tone
        if c.mean() < slab_mean + 25: c = c * ((slab_mean + 25) / max(c.mean(), 1.))
        colors[k] = np.clip(c, 0, 250); info[k]['used_bgr'] = [round(float(v), 1) for v in colors[k]]
    out = {}
    for name, worn in (('fresh', False), ('worn', True)):
        layer = aerial_paint.paint_layer(sc.slab, permit, maps, colors, worn, opacity=opacity if not worn else opacity * .9, wear=.75 if worn else 0.)
        if worn:      # worn paint: thin patches along the stripes, as tyres leave them
            rng = np.random.default_rng(11)
            noise = cv.GaussianBlur(rng.standard_normal((sc.h // 4 + 1, sc.w // 4 + 1)).astype(np.float32), (0, 0), 2.2)
            noise = cv.resize(noise, (sc.w, sc.h), interpolation=cv.INTER_LINEAR); noise /= max(float(noise.std()), 1e-6)
            fade = np.clip(1. - .28 * np.clip(noise - .2, 0, 2.5), .35, 1.)
            layer[..., 3] = np.rint(layer[..., 3] * fade).astype(np.uint8)
        if pads is not None and pads.any():
            m = pads & (layer[..., 3] > 0)
            layer[m, :3] = np.clip(layer[m, :3].astype(np.float32) * pad_lift, 0, 255).astype(np.uint8)
        img = aerial_paint.composite(sc.slab, layer)
        img[~permit] = sc.slab[~permit]
        out[name] = (img, layer)
    info['painted_px'] = {k: int((v > 0).sum()) for k, v in maps.items()}
    info['outside_permit_px'] = int(sum(((v > 0) & ~permit).sum() for v in maps.values()))      # asked for, never painted
    info['settings'] = dict(width_factor=factor, opacity=opacity, soften=soften, tone=tone, pad_lift=pad_lift if pads is not None else None)
    return out['fresh'], out['worn'], info
