"""Paint on the full-size photo: a strip about 4 in wide with two edges and one colour along its length.

The detector is an oriented two-sided strip filter. For each direction it compares the mean along a short piece of
line (centre) with the means on both sides at the expected half-width plus a margin: response = min(centre - left,
centre - right). A crack (darker than both sides) is negative, a one-edged pad border or shadow edge is near zero on
one side, and a wide pad is flat across both offsets, so only narrow bright strips respond. The expected width in
photo pixels comes from the camera map for each direction, so the same paint width is asked for everywhere.

One pass per colour: the yellow pass works on brightness plus yellowness and requires the strip to be no bluer than
its sides; the blue pass works on blueness. Wires, standing objects and vehicles are blocked; their pixels are never
paint and are reported separately so the shape stage can flag hidden parts instead of filling them.
"""
import cv2 as cv
import numpy as np

PAINT_FT = 4 / 12            # nominal strip width
BLUE_SPLIT = 6.0             # blueness contrast (grey levels) that separates the blue pass from the yellow pass
VEHICLE_RGB = (255, 0, 255)  # RE-056 class map colour for class 2 (vehicle)


def roi_of_box(ground, box, shape, pad=24):
    """Photo bounding box (x0, y0, x1, y1) of a ground box (gx0, gy0, gx1, gy1), padded and clipped."""
    gx0, gy0, gx1, gy1 = box
    c = ground.to_photo([[gx0, gy0], [gx1, gy0], [gx1, gy1], [gx0, gy1]])
    h, w = shape[:2]
    x0, y0 = np.floor(c.min(axis=0)).astype(int) - pad; x1, y1 = np.ceil(c.max(axis=0)).astype(int) + pad
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


CLASS_BLOCK = {'vehicle': 2, 'fixture': 10, 'wire': 11}   # RE-056 class codes that hide the ground


def blocked_masks(roi, cls_map=None, wires=None, objects=None, grow_px=2):
    """Per-cause blocked masks on the ROI: vehicle / fixture / wire classes of the class map, the wire layer and the
    standing-object layer (alpha > 8%). A class map read as RGB is matched by its legend colour for vehicles only."""
    x0, y0, x1, y1 = roi; out = {}
    k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * grow_px + 1,) * 2)
    if cls_map is not None:
        m = cls_map[y0:y1, x0:x1]
        if m.ndim == 3:
            out['vehicle'] = cv.dilate(np.all(m[..., :3] == VEHICLE_RGB, axis=-1).astype(np.uint8), k) > 0
        else:
            for name, code in CLASS_BLOCK.items():
                out[name] = cv.dilate((m == code).astype(np.uint8), k) > 0
    for name, lay in (('wire', wires), ('object', objects)):
        if lay is None: continue
        a = lay[y0:y1, x0:x1]; a = a[..., -1] if a.ndim == 3 else a
        lay_m = cv.dilate((a > 20).astype(np.uint8), k) > 0
        out[name] = out[name] | lay_m if name in out else lay_m
    return out


BLUR_PX = 1.6   # optical blur of a thin line in the photo (FWHM, photo px), added to the geometric width


def _kernels(theta, half_w, side_gap, along=10.0):
    """Centre and two side kernels for a strip at direction theta (radians), in (upsampled) pixels."""
    r = int(np.ceil(max(along / 2, half_w + side_gap + 2))) + 1
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    a = xx * np.cos(theta) + yy * np.sin(theta); b = -xx * np.sin(theta) + yy * np.cos(theta)
    run = np.clip(along / 2 + .5 - np.abs(a), 0, 1)
    tri = lambda x, s: np.clip(1 - np.abs(x) / s, 0, 1)
    c = run * tri(b, max(.75, half_w * .8)); off = half_w + side_gap
    sp = run * tri(b - off, 1.0); sm = run * tri(b + off, 1.0)
    return [k / k.sum() for k in (c, sp, sm)]


def expected_width_px(ground, centre_xy, n_dir=16, up=2):
    """Expected strip width (upsampled px) per photo direction, from the camera map at the ROI centre."""
    c = np.asarray(centre_xy, float); g0 = ground.to_ground([c])[0]
    out = []
    for th in np.arange(n_dir) * np.pi / n_dir:
        nrm = np.array([-np.sin(th), np.cos(th)])
        ft_per_px = np.linalg.norm(ground.to_ground([c + nrm])[0] - g0)
        geo = PAINT_FT / max(ft_per_px, 1e-6)
        out.append((th, float(np.hypot(geo, BLUR_PX)) * up))
    return out


def channels(img):
    f = img.astype(np.float32); B, G, R = f[..., 0], f[..., 1], f[..., 2]
    L = .299 * R + .587 * G + .114 * B; yel = (R + G) / 2 - B; blu = B - (R + G) / 2
    return L, yel, blu


def background(sig, blocked, size):
    """Local pavement level: median of `sig` over a `size` window (blocked pixels replaced by the global median)."""
    s = sig.copy(); s[blocked] = np.median(sig[~blocked]) if (~blocked).any() else 0
    lo, hi = np.percentile(s, [.5, 99.5]); q = np.clip((s - lo) / max(hi - lo, 1e-3) * 255, 0, 255).astype(np.uint8)
    k = int(size) | 1
    while k > 255: q = cv.resize(q, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA); k = (k // 2) | 1
    b = cv.medianBlur(q, k)
    b = cv.resize(b, (sig.shape[1], sig.shape[0]), interpolation=cv.INTER_LINEAR) if b.shape != sig.shape else b
    return b.astype(np.float32) / 255 * (hi - lo) + lo


def strip_response(sig, widths, bg=None, side_gap=1.6, dark_side=6.0, soft_near=None):
    """(response, direction index, soft response) of the two-sided strip filter on `sig` (float32 image).

    response = min(centre - left, centre - right), and, when the pavement level `bg` is given, also capped by
    centre - bg (the strip must stand above the pavement) and refused where one side is darker than the pavement by
    more than `dark_side` (the bright fringe next to a dark wire or crack is not paint).

    soft response (RE-061): where a strip was refused only because one side is dark and that side lies on a wire
    (`soft_near`: pixels within a side offset of a wire), the two-sided test is made on the side away from the wire
    and against the pavement: min(centre - brighter side, centre - bg). It is kept apart from the response and used
    only along lines the tracer already predicts (an extended outline side or a stripe line)."""
    best = np.full(sig.shape, -1e9, np.float32); arg = np.zeros(sig.shape, np.uint8)
    soft = np.full(sig.shape, -1e9, np.float32) if soft_near is not None else None
    sarg = np.zeros(sig.shape, np.uint8)
    for i, (th, wpx) in enumerate(widths):
        hw = max(1.0, wpx / 2)
        kc, kp, km = _kernels(th, hw, side_gap + .25 * hw)
        c = cv.filter2D(sig, cv.CV_32F, kc); p = cv.filter2D(sig, cv.CV_32F, kp); m = cv.filter2D(sig, cv.CV_32F, km)
        r = np.minimum(c - p, c - m)
        if bg is not None:
            r = np.minimum(r, c - bg)
            dark = np.minimum(p, m) < bg - dark_side
            if soft is not None:
                # the dark side is the wire; the far side must still be a full two-sided step down from the strip
                s = np.minimum(c - np.maximum(p, m), c - bg)
                s = np.where(dark & soft_near & (np.maximum(p, m) >= bg - dark_side), s, -1e9)
                sb = s > soft; soft[sb] = s[sb]; sarg[sb] = i
            r[dark] = -1e3
        better = r > best; best[better] = r[better]; arg[better] = i
    if soft is not None:            # refused pixels take the direction of their soft strip
        ref = best <= -500; arg[ref] = sarg[ref]
    return best, arg, soft


def dark_lines(sig, widths, bg, dark_side=6.0, min_px=12):
    """Thin dark lines (wires seen from above, their shadows): darker than both sides at the strip width by more than
    `dark_side` and darker than the pavement level `bg` by more than `dark_side`; specks under `min_px` dropped."""
    best = np.full(sig.shape, -1e9, np.float32)
    for th, wpx in widths:
        hw = max(1.0, wpx / 2); kc, kp, km = _kernels(th, hw, 1.6 + .25 * hw)
        c = cv.filter2D(sig, cv.CV_32F, kc); p = cv.filter2D(sig, cv.CV_32F, kp); m = cv.filter2D(sig, cv.CV_32F, km)
        np.maximum(best, np.minimum(np.minimum(p - c, m - c), bg - c), out=best)
    msk = (best > dark_side).astype(np.uint8)
    n, lab, st, _ = cv.connectedComponentsWithStats(msk, 8)
    keep = st[:, cv.CC_STAT_AREA] >= min_px; keep[0] = False
    return keep[lab]


def detect(photo, ground, roi, blocked, up=2, n_dir=16, soft_wires=True):
    """Paint on the photo ROI, one pass per colour.

    Returns dict with, per colour ('yellow', 'blue'): `resp` (strip response, z-scored against the ROI's own
    unblocked pixels), `theta` (photo direction of the strip, radians), `resp_soft` (the soft response next to wires,
    z-scored with the same noise level; 0 elsewhere), all on the ROI upsampled by `up`; plus `blocked` (any cause,
    upsampled), `blocked_cause` (per cause, upsampled) and `up`.
    """
    x0, y0, x1, y1 = roi
    img = cv.resize(photo[y0:y1, x0:x1], None, fx=up, fy=up, interpolation=cv.INTER_CUBIC)
    L, yel, blu = channels(img)
    blk = np.zeros(img.shape[:2], bool); cause = {}
    for nm, m in blocked.items():
        cause[nm] = cv.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv.INTER_NEAREST) > 0
        blk |= cause[nm]
    widths = expected_width_px(ground, [(x0 + x1) / 2, (y0 + y1) / 2], n_dir, up)
    ths = np.array([w[0] for w in widths])
    soft_near = None
    if soft_wires:
        # wires for the soft check: the wire layer / class, plus thin dark lines in the photo itself (overhead wires
        # and their shadows that the layer misses): darker than both sides at the strip width and than the pavement
        wire = cause.get('wire', np.zeros(img.shape[:2], bool)) | dark_lines(L, widths, background(L, blk, 40 * up))
        reach = int(np.ceil(max(wp / 2 + 1.6 + .25 * wp / 2 for _, wp in widths))) + 2   # widest side offset + 2 px
        soft_near = cv.dilate(wire.astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * reach + 1,) * 2)) > 0
        out_wire = wire
    else:
        out_wire = None
    # filter responses within a kernel radius of the photo border are not trusted (reflected border = false strips)
    h, w = photo.shape[:2]; rad = int(np.ceil(max(wp for _, wp in widths))) + 6
    edge = np.zeros(img.shape[:2], bool)
    if x0 == 0: edge[:, :rad] = True
    if y0 == 0: edge[:rad, :] = True
    if x1 == w: edge[:, -rad:] = True
    if y1 == h: edge[-rad:, :] = True
    out = dict(up=up, roi=roi, blocked=blk, blocked_cause=cause, widths=widths, border=edge, wire_soft=out_wire)
    bg_px = 40 * up      # pavement level window (photo px)
    for name, sig, gate in (('yellow', L + 1.0 * yel, -blu), ('blue', 2.0 * blu + .25 * L, blu)):
        r, a, rs = strip_response(sig, widths, background(sig, blk, bg_px), soft_near=soft_near)
        # colour gate: the strip must carry its colour against both sides (same direction and width)
        g = np.zeros_like(r)
        for i, (th, wpx) in enumerate(widths):
            sel = a == i
            if not sel.any(): continue
            hw = max(1.0, wpx / 2); kc, kp, km = _kernels(th, hw, 1.6 + .25 * hw)
            c = cv.filter2D(gate, cv.CV_32F, kc); p = cv.filter2D(gate, cv.CV_32F, kp); m = cv.filter2D(gate, cv.CV_32F, km)
            g[sel] = (c - (p + m) / 2)[sel]
        ok = ~blk & (r > -500)          # refused pixels (dark side) do not enter the noise estimate
        med = float(np.median(r[ok])) if ok.any() else 0.; mad = float(np.median(np.abs(r[ok] - med))) + 1e-3 if ok.any() else 1.
        z = (r - med) / (1.4826 * mad)
        z[blk | (r <= -500) | edge] = 0
        zs = np.zeros_like(z)
        if rs is not None:
            sel = (r <= -500) & (rs > -1e8) & ~blk & ~edge
            zs[sel] = ((rs[sel] - med) / (1.4826 * mad)).clip(0, None)
        out[name] = dict(resp=z.astype(np.float32), theta=ths[a].astype(np.float32), gate=g.astype(np.float32), raw=r,
                         resp_soft=zs.astype(np.float32))
    return out


def paint_mask(det, colour, z_thr, gate_min=None, min_px=6):
    """Binary paint mask (upsampled ROI) at a z threshold; small specks removed."""
    d = det[colour]
    # yellow/white pass: the strip must not be clearly bluer than its sides; blue pass: it must be clearly bluer
    if gate_min is None: gate_min = -BLUE_SPLIT if colour == 'yellow' else BLUE_SPLIT
    m = (d['resp'] > z_thr) & (d['gate'] > gate_min) & ~det['blocked']
    n, lab, st, _ = cv.connectedComponentsWithStats(m.astype(np.uint8), 8)
    keep = st[:, cv.CC_STAT_AREA] >= min_px; keep[0] = False
    return keep[lab]
