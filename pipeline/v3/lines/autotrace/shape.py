"""Shape rules on the ground: lines from the photo paint, the outline as striped faces, evenly spaced stripes.

Everything here is in ground feet on a top-down grid over the region box. Paint found on the full-size photo is
warped onto the grid; nothing is drawn where the photo shows no paint. Steps:

1. Lines: straight paint runs (Hough on the top-down paint), merged into infinite lines with their painted spans.
2. Stripe family: the direction shared by the most parallel lines (at least 3), evenly spaced 2-6 ft apart.
3. Outline: every other line with enough paint, plus the row dividers given as input (snapped to paint), is
   extended across the box; the faces of that arrangement that carry stripe-family paint are the zone. Neighbouring
   zone faces whose shared side has no paint are one part; a painted shared side (the divider) splits parts.
4. Stripes: per part, the stripe direction, spacing and phase that best explain the part's stripe paint (comb fit on
   the paint profile across the stripes), each grid line clipped to the part.

Every mark carries per-sample status along its length: paint, weak (paint only at the lower bar), hidden (blocked:
vehicle, wire, standing object, or a dark wire shadow across the paint), out (outside the photo) or bare.
"""
import cv2 as cv
import numpy as np
from shapely import contains_xy
from shapely.geometry import LineString, Polygon, box as sbox
from shapely.ops import polygonize, unary_union

BAND_FT = .3          # half-width of the band in which a mark finds its paint
STEP_FT = .1          # sampling step along marks


class TopDown:
    """Top-down grid over a ground box: px = (ground - g0) / res (no rotation; internal working frame)."""

    def __init__(self, box, res=.05):
        self.box = tuple(map(float, box)); self.res = float(res)
        gx0, gy0, gx1, gy1 = self.box
        self.w = int(np.ceil((gx1 - gx0) / res)); self.h = int(np.ceil((gy1 - gy0) / res))
        self.F = np.array([[res, 0, gx0], [0, res, gy0], [0, 0, 1]], float)

    def to_px(self, g):
        g = np.asarray(g, float).reshape(-1, 2); return (g - [self.box[0], self.box[1]]) / self.res

    def to_ground(self, p):
        p = np.asarray(p, float).reshape(-1, 2); return p * self.res + [self.box[0], self.box[1]]

    def warp(self, img, ground, roi, up, interp=cv.INTER_LINEAR, border=0):
        """Warp an (upsampled) photo-ROI image onto this grid."""
        x0, y0 = roi[:2]
        T = np.array([[up, 0, -x0 * up], [0, up, -y0 * up], [0, 0, 1]], float)
        M = T @ ground.h @ self.F          # grid px -> ROI px
        return cv.warpPerspective(img, M, (self.w, self.h), flags=interp | cv.WARP_INVERSE_MAP,
                                  borderMode=cv.BORDER_CONSTANT, borderValue=border)


def ground_layers(det, colour, ground, td, photo_shape):
    """Top-down layers for one colour: z (strip response), shade (dark-side refusal), blocked, out (not in photo)."""
    up, roi = det['up'], det['roi']; d = det[colour]
    k = np.ones((3, 3), np.uint8)
    z = td.warp(cv.dilate(d['resp'], k), ground, roi, up)
    zs = d.get('resp_soft')
    z_soft = td.warp(cv.dilate(zs, k), ground, roi, up) if zs is not None else np.zeros_like(z)
    gate = td.warp(d['gate'], ground, roi, up)
    shade = td.warp(((d['raw'] <= -500) & ~det['blocked']).astype(np.uint8) * 255, ground, roi, up, cv.INTER_NEAREST) > 0
    blk = td.warp(det['blocked'].astype(np.uint8) * 255, ground, roi, up, cv.INTER_NEAREST) > 0
    inside = td.warp((~det['border']).astype(np.uint8) * 255, ground, roi, up, cv.INTER_NEAREST, 0) > 0
    # the ROI is clipped to the photo, so `inside` is also "inside the photo"
    # what hides the ground, per cause (pole and other standing objects, wires, vehicles), for the hidden-end rule
    cause = {nm: td.warp(m.astype(np.uint8) * 255, ground, roi, up, cv.INTER_NEAREST) > 0
             for nm, m in det.get('blocked_cause', {}).items()}
    return dict(z=z, z_soft=z_soft, gate=gate, shade=shade & ~blk, blocked=blk, out=~inside, cause=cause)


def paint_px(L, bar, colour):
    gmin = -6.0 if colour == 'yellow' else 6.0
    return (L['z'] > bar) & (L['gate'] > gmin) & ~L['blocked'] & ~L['out']


# ---------------------------------------------------------------- lines

class Line:
    """Infinite ground line p + t d (unit d) with the span of its member segments."""

    def __init__(self, p, d, t0, t1, src='paint'):
        self.p = np.asarray(p, float); d = np.asarray(d, float); self.d = d / np.linalg.norm(d)
        if self.d[0] < 0 or (self.d[0] == 0 and self.d[1] < 0): self.d = -self.d; t0, t1 = -t1, -t0
        self.t0, self.t1 = float(min(t0, t1)), float(max(t0, t1)); self.src = src; self.segs = []

    @property
    def n(self): return np.array([-self.d[1], self.d[0]])

    @property
    def angle(self): return float(np.degrees(np.arctan2(self.d[1], self.d[0])) % 180)

    def offset(self): return float(self.p @ self.n)

    def at(self, t): return self.p + np.outer(np.atleast_1d(t), self.d)

    def ends(self): return self.at([self.t0, self.t1])

    def length(self): return self.t1 - self.t0


def adiff(a, b):
    x = abs(a - b) % 180; return min(x, 180 - x)


def hough_lines(mask, td, min_len_ft=1.5, gap_ft=.5):
    m = cv.dilate(mask.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    L = int(round(min_len_ft / td.res))
    s = cv.HoughLinesP(m, 1, np.pi / 360, threshold=max(8, L // 2), minLineLength=L, maxLineGap=int(round(gap_ft / td.res)))
    return [] if s is None else [td.to_ground(x.reshape(2, 2)) for x in np.asarray(s, float).reshape(-1, 4)]


def merge_segments(segs, ang_tol=3.5, off_tol=.3, max_gap=1.5):
    """Greedy merge of ground segments into lines (longest first); each line refit by total least squares. A segment
    joins a line only if it is collinear and overlaps or continues it within `max_gap` feet (collinear pieces of
    separate marks further apart stay separate lines)."""
    segs = sorted(segs, key=lambda s: -np.linalg.norm(s[1] - s[0])); lines = []
    for s in segs:
        d = s[1] - s[0]; ang = np.degrees(np.arctan2(d[1], d[0])) % 180; hit = None
        for ln in lines:
            if adiff(ang, ln.angle) > ang_tol: continue
            tt = (s - ln.p) @ ln.d
            if tt.min() > ln.t1 + max_gap or tt.max() < ln.t0 - max_gap: continue
            if max(abs((s[0] - ln.p) @ ln.n), abs((s[1] - ln.p) @ ln.n)) <= off_tol: hit = ln; break
        if hit is None:
            ln = Line(s[0], d, 0, np.linalg.norm(d)); ln.segs.append(s); lines.append(ln)
        else:
            hit.segs.append(s); refit(hit)
    return lines


def refit(ln):
    pts = np.vstack([np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / .1))) for a, b in ln.segs])
    c = pts.mean(axis=0); u = np.linalg.svd(pts - c)[2][0]
    ln.p = c; ln.d = u if (u[0] > 0 or (u[0] == 0 and u[1] > 0)) else -u
    t = (pts - c) @ ln.d; ln.t0, ln.t1 = float(t.min()), float(t.max())


def paint_points(P, L, td):
    """Ground points and weights (strip response) of the paint pixels."""
    ys, xs = np.nonzero(P)
    return td.to_ground(np.c_[xs, ys].astype(float)), L['z'][ys, xs].astype(float)


def refine_line(ln, pts, wts, band=.3, pad=0., iters=3):
    """Refit a line on its own paint: response-weighted total least squares over the paint pixels within `band`
    of the line and within its span (plus `pad`). The span keeps its ends (projected onto the refit line): a refit
    never grows a line along neighbouring paint."""
    e0 = ln.ends()
    for _ in range(iters):
        q = pts - ln.p; t = q @ ln.d; o = q @ ln.n
        sel = (np.abs(o) <= band) & (t >= ln.t0 - pad) & (t <= ln.t1 + pad)
        if sel.sum() < 8: return ln
        w = wts[sel]; x = pts[sel]; c = (w[:, None] * x).sum(0) / w.sum()
        cov = ((x - c) * w[:, None]).T @ (x - c) / w.sum()
        u = np.linalg.eigh(cov)[1][:, -1]
        if u @ ln.d < 0: u = -u
        ln.p = c; ln.d = u / np.linalg.norm(u)
        if ln.d[0] < 0 or (ln.d[0] == 0 and ln.d[1] < 0): ln.d = -ln.d
        tt = (e0 - c) @ ln.d; ln.t0, ln.t1 = float(tt.min()), float(tt.max())
        ln.npx = int(sel.sum())
    return ln


class PhotoRefiner:
    """Localise ground lines on the full-size photo: the strip response is sampled across the line every pixel, the
    peak is found to sub-pixel, and a line is fitted to the peaks in photo space (where a 4 in strip is 2-3 px
    wide), then mapped back to the ground. The top-down grid smears lines that run across the photo, so positions
    are always measured here."""

    def __init__(self, det, colour, ground, reach_px=5.0, z_min=3.5):
        self.z = det[colour]['resp']; self.th = det[colour]['theta']; self.up = det['up']; self.roi = det['roi']; self.g = ground
        zs = det[colour].get('resp_soft')
        self.z_soft = np.maximum(self.z, zs) if zs is not None else self.z
        self.reach = reach_px * self.up; self.z_min = z_min
        # strip width (upsampled photo px) in the widest direction: two strips closer than this are one blob
        self.strip_px = float(max(w for _, w in det.get('widths', [(0, 2. * self.up)])))

    def to_img(self, gpts):
        p = self.g.to_photo(gpts); return (p - [self.roi[0], self.roi[1]]) * self.up

    def to_ground(self, ipts):
        return self.g.to_ground(np.asarray(ipts, float) / self.up + [self.roi[0], self.roi[1]])

    def peaks(self, a, b, gate=False, soft=False, others=()):
        """Sub-pixel peak points (image px) and their response along ground segment a-b.

        soft: the line is predicted, so the soft response next to wires counts (RE-061).
        others: ground segments of lines meeting this one at an acute angle (RE-061). Where another such line runs
        within a strip width plus the search reach, the two strips merge into one blob; there a sample counts for this
        line only when its strip direction is closer to this line's direction than to the other line's."""
        pa, pb = self.to_img([a, b]); L_ = np.linalg.norm(pb - pa)
        if L_ < 4: return np.zeros((0, 2)), np.zeros(0)
        d = (pb - pa) / L_; n = np.array([-d[1], d[0]])
        t = np.arange(0, L_ + 1e-9, 1.0); o = np.arange(-self.reach, self.reach + 1e-9, .5)
        P = pa + t[:, None, None] * d + o[None, :, None] * n
        mx, my = P[..., 0].astype(np.float32), P[..., 1].astype(np.float32)
        v = cv.remap(self.z_soft if soft else self.z, mx, my, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0)
        # only strips running along the line count (a stripe crossing an edge is not the edge)
        th = cv.remap(self.th, mx, my, cv.INTER_NEAREST, borderMode=cv.BORDER_CONSTANT, borderValue=0)
        lt = np.arctan2(d[1], d[0])
        if gate:
            v = np.where(np.abs(np.cos(th - lt)) >= np.cos(np.radians(22)), v, 0)
        for oa, ob in others:
            qa, qb = self.to_img([oa, ob]); lq = np.linalg.norm(qb - qa)
            if lq < 1e-6: continue
            e = (qb - qa) / lq; en = np.array([-e[1], e[0]])
            dist = np.abs((P - qa) @ en)                                 # sample distance to the other line
            near = dist <= self.strip_px + self.reach
            mine = np.abs(np.cos(th - lt)) > np.abs(np.cos(th - np.arctan2(e[1], e[0])))
            v = np.where(near & ~mine, 0, v)
        j = np.argmax(v, axis=1); vm = v[np.arange(len(t)), j]
        jj = np.clip(j, 1, len(o) - 2); y0, y1, y2 = v[np.arange(len(t)), jj - 1], v[np.arange(len(t)), jj], v[np.arange(len(t)), jj + 1]
        den = y0 - 2 * y1 + y2; sub = (.5 * (y0 - y2) / np.where(np.abs(den) > 1e-6, den, 1.)).clip(-1, 1) * (np.abs(den) > 1e-6)
        off = o[jj] + sub * .5
        ok = (vm > self.z_min) & (j > 0) & (j < len(o) - 1)
        return (pa + t[:, None] * d + off[:, None] * n)[ok], vm[ok]

    def refine(self, ln, iters=2, z_min=None, gate=False, soft=False, others=()):
        """`gate`: only strips running along the line count (a stripe crossing an edge is not the edge). `soft`,
        `others`: see `peaks`."""
        a, b = ln.ends(); zm0 = self.z_min
        if z_min is not None: self.z_min = z_min
        try:
            return self._refine(ln, a, b, iters, gate, soft, others)
        finally:
            self.z_min = zm0

    def _refine(self, ln, a, b, iters, gate=False, soft=False, others=()):
        for _ in range(iters):
            q, w = self.peaks(a, b, gate, soft, others)
            if len(q) < 6: return ln
            for _k in range(2):                       # robust: drop peaks off the fitted line
                c = (w[:, None] * q).sum(0) / w.sum(); cov = ((q - c) * w[:, None]).T @ (q - c) / w.sum()
                u = np.linalg.eigh(cov)[1][:, -1]; nr = np.array([-u[1], u[0]]); r = np.abs((q - c) @ nr)
                keep = r <= max(1.5 * self.up / 2, 2.5 * np.median(r) + .5)
                if keep.all() or keep.sum() < 6: break
                q, w = q[keep], w[keep]
            ia, ib = self.to_img([a, b]); ta, tb = (ia - c) @ u, (ib - c) @ u
            ga, gb = self.to_ground([c + ta * u, c + tb * u]); a, b = ga, gb
        nl = Line(a, b - a, 0, np.linalg.norm(b - a), ln.src); nl.segs = ln.segs; nl.photo_peaks = len(q)
        ln.p, ln.d, ln.t0, ln.t1 = nl.p, nl.d, nl.t0, nl.t1; ln.photo_peaks = len(q)
        return ln


def own_offset(ln, other, pts, band=.35):
    """Mean distance from `ln`'s own paint pixels to `other` (inf when it has none)."""
    q = pts - ln.p; t = q @ ln.d; o = q @ ln.n
    sel = (np.abs(o) <= band) & (t >= ln.t0) & (t <= ln.t1)
    if not sel.any(): return np.inf
    return float(np.abs((pts[sel] - other.p) @ other.n).mean())


# ---------------------------------------------------------------- sampling marks against the layers

def sample_status(L, td, a, b, bar, low, colour, band=BAND_FT, soft=False, with_blocked=False):
    """Per-sample status along segment a-b: 2 paint, 1 weak (lower bar only), 0 bare, -1 hidden, -2 out.

    soft: the segment is a predicted line (an extended outline side or a stripe line), so paint next to a wire counts
    when its own strip test passes on the side away from the wire (RE-061). with_blocked: also return, per sample,
    whether a standing object, wire or vehicle covers the centre line (the hidden-end rule)."""
    a = np.asarray(a, float); b = np.asarray(b, float); ln = np.linalg.norm(b - a)
    n = max(2, int(np.ceil(ln / STEP_FT)) + 1); t = np.linspace(0, 1, n)
    pts = a + np.outer(t, b - a); d = (b - a) / max(ln, 1e-9); nr = np.array([-d[1], d[0]])
    offs = np.arange(-band, band + 1e-9, td.res)
    q = (pts[:, None, :] + offs[None, :, None] * nr).reshape(-1, 2)
    px = np.rint(td.to_px(q)).astype(int)
    okp = (px[:, 0] >= 0) & (px[:, 0] < td.w) & (px[:, 1] >= 0) & (px[:, 1] < td.h)
    pc = np.clip(px, 0, [td.w - 1, td.h - 1])
    get = lambda img: np.where(okp, img[pc[:, 1], pc[:, 0]], 0).reshape(n, len(offs))
    gmin = -6.0 if colour == 'yellow' else 6.0
    zl = get(L['z'])
    if soft and 'z_soft' in L: zl = np.maximum(zl, get(L['z_soft']))
    z = zl * (get(L['gate']) > gmin)
    zc = z.max(axis=1)
    # hidden / out are judged on the centre line (a narrow blocker such as a wire hides only where it crosses)
    mid = len(offs) // 2
    blk = get(L['blocked'])[:, mid].astype(bool)
    hid = blk | get(L['shade'])[:, mid].astype(bool)
    out = get(L['out'])[:, mid].astype(bool) | ~okp.reshape(n, len(offs))[:, mid]
    st = np.where(zc > bar, 2, np.where(zc > low, 1, 0))
    st = np.where(hid & (st < 2), -1, st); st = np.where(out, -2, st)
    if with_blocked: return pts, st, blk
    return pts, st


def runs(mask):
    """[(i0, i1)] index runs where mask is True (inclusive)."""
    m = np.r_[False, mask, False].astype(int); d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


# ---------------------------------------------------------------- stripe family, outline, parts

def stripe_family(lines, min_n=3, tol=5.0, sp=(2., 6.)):
    """(angle, members) of the stripe family: the direction with the most distinct parallel lines (at least
    `min_n`; collinear pieces of one mark count once) whose median spacing is 2-6 ft."""
    best = None
    for ln in lines:
        mem = [m for m in lines if adiff(m.angle, ln.angle) <= tol]
        offs = np.sort([m.offset() for m in mem])
        distinct = offs[np.r_[True, np.diff(offs) > .6]] if len(offs) else offs
        if len(distinct) < min_n: continue
        gaps = np.diff(distinct)
        if not len(gaps) or not (sp[0] * .8 <= np.median(gaps) <= sp[1] * 1.2): continue
        key = (len(distinct), -np.median([m.length() for m in mem]))
        if best is None or key > best[0]:
            best = (key, float(np.degrees(np.arctan2(*np.mean([m.d * np.sign(m.d @ ln.d) for m in mem], axis=0)[::-1])) % 180), mem)
    return (None, []) if best is None else (best[1], best[2])


def snap_prior(prior, lines, ang_tol=6., off_tol=1., box=None):
    """Row-divider prior (ground segment) snapped to a detected paint line, else kept as a prior line. Only the part
    of the prior inside the box is compared."""
    a, b = np.asarray(prior, float)
    if box is not None:
        c = LineString([a, b]).intersection(sbox(*box))
        if not c.is_empty and c.length > .5: a, b = np.asarray(c.coords)[[0, -1]]
    d = b - a; ang = np.degrees(np.arctan2(d[1], d[0])) % 180
    best = None
    for ln in lines:
        if adiff(ln.angle, ang) > ang_tol: continue
        e = ln.ends(); u = d / np.linalg.norm(d); nr = np.array([-u[1], u[0]])
        off = float(np.abs((e - a) @ nr).mean())          # the detected line's own span against the prior
        pl = getattr(ln, 'painted', ln.length())
        if off <= off_tol and (best is None or pl > best[0]): best = (pl, ln)
    if best: best[1].src = 'divider'; return best[1]
    ln = Line(a, d, 0, np.linalg.norm(d), src='divider_prior'); ln.segs.append(np.array([a, b])); return ln


def faces(outline, td):
    bx = sbox(*td.box)
    geoms = [bx.exterior]
    big = 4 * max(td.box[2] - td.box[0], td.box[3] - td.box[1])
    for ln in outline:
        s = LineString(ln.at([-big, big])).intersection(bx)
        if not s.is_empty: geoms.append(s)
    return [f for f in polygonize(unary_union(geoms)) if f.area > .5]


def face_raster(poly, td):
    m = np.zeros((td.h, td.w), np.uint8)
    cv.fillPoly(m, [np.rint(td.to_px(np.asarray(poly.exterior.coords)) * 4).astype(np.int32)], 1, cv.LINE_8, 2)
    return m > 0
