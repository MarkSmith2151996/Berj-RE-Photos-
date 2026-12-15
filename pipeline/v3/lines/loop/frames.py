"""Plan screenshot-sized overhead frames that cover a lot outline at a target scale.

A tracer works best on one screenshot of a fixed pixel size, scale and orientation. A large
lot does not fit one such screenshot, so this helper tiles the lot outline (in metric ground
feet) with the fewest overlapping frames of that size, and cuts each frame from a larger
georeferenced overhead.

The frame's pixel axes are given by `axes`, the 2x2 linear part of a pixel -> ground map
(feet per pixel along x and along y). North-up at `pixel_ft` is `[[s, 0], [0, -s]]`; a
reference screenshot's own map gives its rotation and scale (`axes_of`).
"""
import math

import cv2 as cv
import numpy as np
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, box
from shapely.ops import unary_union


def north_up(pixel_ft):
    return np.array([[pixel_ft, 0.], [0., -pixel_ft]])


def axes_of(to_feet, at=(0., 0.)):
    """Local 2x2 pixel -> feet Jacobian of a 3x3 map at pixel `at` (exact for an affine map)."""
    m = np.asarray(to_feet, float)
    x, y = at
    w = m[2] @ [x, y, 1.]
    p = (m[:2] @ [x, y, 1.]) / w
    return np.array([(m[:2, 0] - p * m[2, 0]) / w, (m[:2, 1] - p * m[2, 1]) / w]).T


def scale_of(axes):
    return float(np.sqrt(abs(np.linalg.det(np.asarray(axes, float)))))


def _pieces(geom):
    return [p for p in getattr(geom, 'geoms', [geom]) if p.geom_type == 'Polygon' and not p.is_empty]


def target_area(outline, covered=None, overlap_ft=0., min_piece_ft2=0.):
    """The ground area frames must show: the outline minus what is already covered.

    With `covered`, a strip `overlap_ft` wide inside the covered area stays in the target so new
    frames can be checked against the old one. Uncovered slivers under `min_piece_ft2` are ignored."""
    area = unary_union(outline) if isinstance(outline, (list, tuple)) else outline
    area = area.buffer(0)
    if covered is not None:
        rest = area.difference(covered)
        kept = [p for p in _pieces(rest) if p.area >= min_piece_ft2]
        if not kept:
            return Polygon()
        # The overlap strip is taken only next to the pieces that are kept.
        strip = area.intersection(covered).difference(covered.buffer(-overlap_ft))
        near = unary_union(kept).buffer(overlap_ft)
        area = unary_union(kept + [strip.intersection(near)])
    return area.buffer(0)


def _tiles(span, size, overlap):
    lo, hi = span
    step = size - overlap
    if step <= 0:
        raise ValueError('overlap must be smaller than a frame')
    n = max(1, math.ceil((hi - lo - overlap) / step))
    if n == 1:
        return [(lo + hi) / 2 - size / 2]
    return list(np.linspace(lo, hi - size, n))


def plan_frames(area, axes, size_px, *, overlap_ft=20., min_share=.002, transpose=False):
    """Return the fewest frames of `size_px` (width, height) along `axes` that cover `area`.

    `area` is a shapely polygon in ground feet (see `target_area`). With `transpose` the frame may
    also be turned a quarter turn if that needs fewer frames. Frames that add less than `min_share`
    of the area are dropped. Each frame records its footprint and its exact pixel -> feet matrix.
    """
    if area.is_empty:
        return []
    A = np.asarray(axes, float)
    pixel_ft = scale_of(A)
    inv = np.linalg.inv(A)
    # Work in the frame's own pixel lattice: canvas pixel p maps to ground A @ p.
    px = affine_transform(area, [*inv[0], *inv[1], 0., 0.])
    x0, y0, x1, y1 = px.bounds
    overlap = overlap_ft / pixel_ft
    best = None
    sizes = [tuple(size_px)] + ([tuple(size_px[::-1])] if transpose and size_px[0] != size_px[1] else [])
    for w, h in sizes:
        windows = [(x, y) for y in _tiles((y0, y1), h, overlap) for x in _tiles((x0, x1), w, overlap)]
        rects = [box(x, y, x + w, y + h) for x, y in windows]
        kept = [i for i, r in enumerate(rects) if r.intersects(px)]
        for i in sorted(kept, key=lambda k: rects[k].intersection(px).area):
            others = unary_union([rects[j] for j in kept if j != i])
            if len(kept) > 1 and rects[i].intersection(px).difference(others).area < min_share * px.area:
                kept.remove(i)
        missed = px.difference(unary_union([rects[i] for i in kept])).area
        key = (missed > 1e-6 * px.area, len(kept), missed)
        if best is None or key < best[0]:
            best = (key, [(windows[i], (w, h)) for i in kept])
    frames = []
    for k, ((x, y), (w, h)) in enumerate(best[1]):
        # Frame pixel centre (i, j) is canvas point (x + i + .5, y + j + .5).
        to_feet = np.eye(3)
        to_feet[:2, :2] = A
        to_feet[:2, 2] = A @ [x + .5, y + .5]
        corners = A @ np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float).T
        frames.append(dict(id=f'frame-{k}', size_px=[int(round(w)), int(round(h))], pixel_ft=pixel_ft,
                           footprint_ft=corners.T.tolist(), to_feet=to_feet.tolist()))
    return frames


def cut(image, to_feet, frame):
    """Resample a frame from a larger overhead whose pixel -> feet matrix is `to_feet`.

    A large reduction first averages exact integer pixel blocks (so it does not alias), then an
    exact projective warp lands on the frame grid. Returns the image and its covered share."""
    src = np.asarray(to_feet, float)
    dst = np.asarray(frame['to_feet'], float)
    step = max(1, int(math.floor(frame['pixel_ft'] / scale_of(axes_of(src)))))
    if step > 1:
        h, w = image.shape[:2]
        image = cv.resize(image[:h // step * step, :w // step * step], (w // step, h // step), interpolation=cv.INTER_AREA)
        # Block-averaged pixel i is centred on original pixel step*i + (step-1)/2.
        src = src @ np.array([[step, 0, (step - 1) / 2], [0, step, (step - 1) / 2], [0, 0, 1.]])
    m = np.linalg.inv(src) @ dst          # frame px -> source px
    w, h = frame['size_px']
    out = cv.warpPerspective(image, m, (w, h), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderValue=0)
    valid = cv.warpPerspective(np.full(image.shape[:2], 255, np.uint8), m, (w, h),
                               flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP, borderValue=0)
    return out, float((valid > 0).mean())


def outline_from_mask(mask, to_ground):
    """Ground-feet polygons of a binary lot mask, given a pixel -> ground callable or 3x3 matrix."""
    contours, _ = cv.findContours(mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    polygons = []
    for c in contours:
        if len(c) < 3:
            continue
        p = c[:, 0, :].astype(float)
        if callable(to_ground):
            q = to_ground(p)
        else:
            q = np.c_[p, np.ones(len(p))] @ np.asarray(to_ground, float).T
            q = q[:, :2] / q[:, 2:3]
        poly = Polygon(q[np.isfinite(q).all(axis=1)]).buffer(0)
        if poly.area > 0:
            polygons.append(poly)
    return unary_union(polygons)


def bounds_with_margin(frames, margin_ft=0.):
    """Ground bounding box (east/north extent) of all frame footprints plus a margin, as
    (size_ft, centre_ft), the request shape of the overhead capture functions."""
    p = np.vstack([f['footprint_ft'] for f in frames])
    lo, hi = p.min(axis=0) - margin_ft, p.max(axis=0) + margin_ft
    return (hi - lo).tolist(), ((hi + lo) / 2).tolist()
