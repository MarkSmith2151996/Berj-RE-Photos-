"""The handicap subroutine (spec v2.2 s15-17 as summarised in RE-060), as general code.

For one accessible group the model gives a rough box, the row it belongs to and its read of the
structure (aisle / accessible stall / end triangle polygons). The code then:
1. builds the row frame from the row's own clear stall lines (stall lines vertical in the frame);
2. finds the blue band from local profiles of the B-R residual in that frame;
3. compares at least two structure hypotheses (the model's read, its aisle/stall swaps, a
   data-only partition, and the read without its triangle) on pixel support;
4. fits ONE stripe grid for the whole group by a periodic complex fit over exposed striped
   paint, with the stripe direction kept across the aisle (never along the stall-line edges).
   An aerial often shows where the blue is without resolving its hatch, so the model may add a
   read of ONE visible stripe (its two ends and a point on the next stripe, read off top-down
   drone-photo cards, photoview.py): the fit then searches near that read, and the read itself
   gives the grid when the aerial's repeat is too weak to measure;
5. clips the stripes to the union of striped parts minus the accessible stall(s).

Ported from the v2.2 method's real sources (RE-060 amendment 2; spec s15.1, s16, s17.3-17.7,
refine_accessible_geometry_v3.py, right_accessible_refinement.py, unify_left_hatch_grid.py,
parking_inspection_tools.py):
- the row profiles are robust per-station medians with sample counts, measured for the two halves
  of the row (either side of its spine) as well as pooled; band limits sit at the measured
  rise/fall (half-way between the band's level and the pavement's), not at a threshold crossing;
- a data hypothesis per half of the row (a striped band across the row with a cap on one side and
  an open accessible bay on the other is the method's own structure);
- the hatch fit is the method's least-squares shared-phase fit (hatchfit.py) on the signed B-R
  residual with per-station medians removed, and on the thin-mark weight. It compares distinct
  optima on held-out halves and tests aliases. Stripe centres must land on paint;
- the hatch evidence can come from several sources (sources.py: the overhead, Google satellite
  and the drone photo). The method's own checks rate each one, and the strongest is kept and
  recorded per group;
- stripes are clipped by their full painted width, not just the centreline. Each stripe keeps its
  grid index k, and the parts hidden under occluders are kept but marked hidden.
Nothing here knows any particular lot.
"""
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from shapely.geometry import Polygon

from . import geom, hatchfit
from .sources import overhead_source
from .views import PAINT_WIDTH_FT, blue_excess, px, view

MIN_ACROSS_DEG = 20.      # stripes must cross the aisle: at least this far from the stall-line direction
PITCH_FT = (1.5, 5.0)     # hatch pitch search range, feet
EDGE_MARGIN_FT = 0.6      # pixels this close to a part edge belong to its outline stroke, not the hatch
STEP_FT = 0.25            # row-frame sampling step
SNAP_FT = 1.2             # a read cell edge moves to a measured blue line within this distance
READ_MARGIN = .02         # another hypothesis replaces the model's read only when it scores this much higher
SUPPORT_TAU = .06         # phase-locked stripe support that separates a striped part from an unstriped one
GUARD_SHARE = .1          # striped area a structure change removes or adds, as a share of the read's, that must be justified
READ_ANGLE_DEG = 10.      # with a read stripe, the fit searches this far either side of its direction
READ_PITCH = (.8, 1.25)   # ... and this share of its pitch
FIT_CONTRAST = 1.5        # a fit must explain this many times more than the best fit at directions far
                          # from it (the same pixels' background repeat: noise, blocks, cracks)
COARSE_ANGLE_DEG = 3.     # broad search angle step (spec s17.4: ~2-5 deg, then distinct optima refined)
SPINE_MAD = 3.            # a spine is a thin line along the row standing this many MADs above its profile
CHANNELS = ('br', 'thin') # hatch signals compared per source: signed B-R residual, thin-mark weight


def exposure_mask(bgr, pixel_ft, occluders=(), offset=(0, 0)):
    """True where the pavement is exposed: large SOLID blobs far from the pavement tone are vehicles,
    shadows or fixtures and do not count as paint evidence; the model's occluder boxes too.
    An opening with a disc wider than a painted line runs first, so dense stripes and lines (thin
    marks, however many) are never taken for a car."""
    lum = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY).astype(np.float32)
    med = float(np.median(lum)); mad = float(np.median(np.abs(lum - med))) * 1.4826 + 1.
    sat = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)[..., 1].astype(np.float32)
    odd = ((np.abs(lum - med) > 3.5 * mad) | (sat > np.percentile(sat, 99.5))).astype(np.uint8)
    k = max(3, int(round(px(1.5, pixel_ft))) | 1)
    w = max(3, int(round(px(4 * PAINT_WIDTH_FT, pixel_ft))) | 1)
    odd = cv.morphologyEx(odd, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (w, w)))
    odd = cv.morphologyEx(odd, cv.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv.connectedComponentsWithStats(odd, connectivity=8)
    big = st[:, cv.CC_STAT_AREA] * pixel_ft ** 2 > 25.
    big[0] = False
    blocked = big[lab]
    blocked = cv.dilate(blocked.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    for x0, y0, x1, y1 in occluders:
        x0, x1 = int(x0 - offset[0]), int(x1 - offset[0]); y0, y1 = int(y0 - offset[1]), int(y1 - offset[1])
        blocked[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    return ~blocked


def _norm(a):
    """Scale a response by its robust spread so two channels can be added fairly."""
    med = float(np.median(a)); mad = float(np.median(np.abs(a - med))) * 1.4826 + 1e-6
    return (a - med) / mad


def blueness(bgr, pixel_ft):
    """Coarse blue identity: B-(R+G)/2 above its local (6 ft) level. Aerial JPEGs carry colour at
    a few feet per block, so this finds WHERE blue paint is, not its individual stripes."""
    be = blue_excess(bgr)
    return np.maximum(0., be - cv.GaussianBlur(be, (0, 0), max(2., px(6., pixel_ft))))


def blue_weight(bgr, pixel_ft):
    """Stripe evidence for the periodic fit: thin marks in brightness (lighter OR darker than the
    pavement: worn blue paint is lighter than asphalt and darker than concrete) plus thin marks in
    B-(R+G)/2, each scaled by its own robust spread. Brightness keeps the full resolution where
    colour is block-compressed; colour keeps blue structure where brightness is flat."""
    k = max(3, int(round(px(4 * PAINT_WIDTH_FT, pixel_ft))) | 1)
    se = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
    lum = cv.GaussianBlur(cv.cvtColor(bgr, cv.COLOR_BGR2GRAY).astype(np.float32), (0, 0), .7)
    thin = np.maximum(lum - cv.morphologyEx(lum, cv.MORPH_OPEN, se), cv.morphologyEx(lum, cv.MORPH_CLOSE, se) - lum)
    be = cv.GaussianBlur(blue_excess(bgr), (0, 0), .7)
    thb = be - cv.morphologyEx(be, cv.MORPH_OPEN, se)
    return np.maximum(0., _norm(thin)) + np.maximum(0., _norm(thb))


def _runs(mask, min_len=1):
    """Contiguous True runs of a 1-D mask as (start, stop) index pairs."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(a, b) for a, b in zip(s, e) if b - a >= min_len]


def _robust(v):
    med = float(np.median(v)); mad = float(np.median(np.abs(v - med))) * 1.4826 + 1e-6
    return med, mad


class Source:
    """One evidence source's per-pixel hatch signals on its own grid (sources.Evidence)."""

    def __init__(self, ev, pixel_ft, occluders, sigma_px):
        self.ev, self.name, self.F = ev, ev.name, int(ev.scale)
        ft = float(pixel_ft) / self.F
        occ = [((o[0] - ev.x0) * self.F, (o[1] - ev.y0) * self.F, (o[2] - ev.x0) * self.F, (o[3] - ev.y0) * self.F)
               for o in occluders]
        self.exposed = exposure_mask(ev.bgr, ft, occ) & ev.valid
        self.thin = blue_weight(ev.bgr, ft)
        self.br = hatchfit.br_local(ev.bgr, sigma_px * self.F)
        self.br_ok = self.exposed & ~hatchfit.bright_neutral(ev.bgr, self.exposed)

    def values(self, channel):
        return (self.br, self.br_ok) if channel == 'br' else (self.thin, self.exposed)

    def at_overhead_scale(self, shape):
        """This source's picture on the overhead crop grid (for the row-frame diagnostic)."""
        if self.F == 1:
            return self.ev.bgr
        return cv.resize(self.ev.bgr, (shape[1], shape[0]), interpolation=cv.INTER_AREA)


class Group:
    """One accessible group measured in its row frame."""

    def __init__(self, image, pixel_ft, row_lines, box, read, occluders=(), gid='H', stripe=None, sources=None):
        self.id = gid
        self.pixel_ft = float(pixel_ft)
        x0, y0, x1, y1 = [float(v) for v in box]
        pad = px(12., pixel_ft)
        H, W = image.shape[:2]
        self.cx0, self.cy0 = max(0, int(x0 - pad)), max(0, int(y0 - pad))
        self.cx1, self.cy1 = min(W, int(x1 + pad)), min(H, int(y1 + pad))
        self.crop = np.ascontiguousarray(image[self.cy0:self.cy1, self.cx0:self.cx1])
        self.box = [x0, y0, x1, y1]
        self.read = [r for r in read if r.get('polygon') and len(r['polygon']) >= 3]
        centre = [(x0 + x1) / 2, (y0 + y1) / 2]
        self.frame = geom.row_frame(row_lines, near=centre)
        self.row_lines = np.asarray(row_lines, float)
        self.weight = blue_weight(self.crop, pixel_ft)
        self.blue = blueness(self.crop, pixel_ft)
        self.occluders = [[float(v) for v in o] for o in occluders if len(o) == 4]
        self.exposed = exposure_mask(self.crop, pixel_ft, self.occluders, (self.cx0, self.cy0))
        self.flags = []
        self.view_crop = self.crop
        self.stripe_read = self._stripe_read(stripe)
        expected = (self.stripe_read or {}).get('pitch_px') or px(float(np.sqrt(PITCH_FT[0] * PITCH_FT[1])), pixel_ft)
        self.sigma_px = hatchfit.RESID_PITCH_SHARE * expected
        self.strip_px = 2. * expected      # held-out patches for structure choice: alternate strips along the row
        evs = [overhead_source(image, self.cx0, self.cy0, self.cx1, self.cy1)]
        self.source_notes = {}
        if sources is not None:
            extra, self.source_notes = sources(self.cx0, self.cy0, self.cx1, self.cy1)
            evs += list(extra)
        self.sources = [Source(e, self.pixel_ft, self.occluders, self.sigma_px) for e in evs]
        self.src, self.channel = self.sources[0], 'thin'
        self.evidence = None

    # ---- frame sampling -------------------------------------------------------------------
    def window(self):
        corners = np.array([[self.box[0], self.box[1]], [self.box[2], self.box[1]],
                            [self.box[2], self.box[3]], [self.box[0], self.box[3]]])
        st = self.frame.to_frame(corners)
        pad = px(2., self.pixel_ft)
        return st[:, 0].min() - pad, st[:, 0].max() + pad, st[:, 1].min() - pad, st[:, 1].max() + pad

    def rectify(self, img, step=None):
        """Resample a crop-sized image into the row frame; returns (rect, s_axis, t_axis)."""
        step = step or px(STEP_FT, self.pixel_ft)
        s0, s1, t0, t1 = self.window()
        S, T = np.meshgrid(np.arange(s0, s1, step), np.arange(t0, t1, step))
        f = self.frame
        X = (f.origin[0] + S * f.a[0] + T * f.b[0] - self.cx0).astype(np.float32)
        Y = (f.origin[1] + S * f.a[1] + T * f.b[1] - self.cy0).astype(np.float32)
        rect = cv.remap(img, X, Y, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0)
        return rect, S[0], T[:, 0]

    # ---- band, lines and cells ------------------------------------------------------------
    def stall_depth(self):
        """t-range of the row's stall lines near the group (where the stalls are)."""
        st = self.frame.to_frame(self.row_lines.reshape(-1, 2)).reshape(-1, 2, 2)
        s0, s1, _, _ = self.window()
        near = (st[:, :, 0].mean(1) > s0 - 3 * self.frame.pitch) & (st[:, :, 0].mean(1) < s1 + 3 * self.frame.pitch)
        st = st[near] if near.any() else st
        return float(st[:, :, 1].min()), float(st[:, :, 1].max())

    def profiles(self, which='blue', t_range=None):
        """Row-frame profile along the row: per station (s), the robust median over the exposed
        pixels of the stall depth (or `t_range`), with the sample count and spread (spec s15.1).
        'blue' = coarse blue identity (the band), 'thin' = thin-mark strength (cell edges).
        Returns P, s_ax, t_ax, rect, ok, (t0, t1), counts, spread."""
        src = self.blue if which == 'blue' else self.weight
        vals = np.where(self.exposed, src, np.nan).astype(np.float32)
        rect, s_ax, t_ax = self.rectify_nearest(vals)
        ok = np.isfinite(rect)
        td0, td1 = t_range if t_range is not None else self.stall_depth()
        rows = (t_ax >= td0) & (t_ax <= td1)
        if rows.sum() < 3:
            rows = np.ones_like(t_ax, bool)
        sub = rect[rows]
        counts = np.isfinite(sub).sum(0)
        with np.errstate(all='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                P = np.nanmedian(sub, axis=0)
                spread = np.nanmedian(np.abs(sub - P[None]), axis=0) * 1.4826
        P[counts < .2 * rows.sum()] = np.nan
        return P, s_ax, t_ax, np.nan_to_num(rect, nan=0.), ok.astype(np.float32), (td0, td1), counts, spread

    def rectify_nearest(self, img):
        """Row-frame resampling without interpolation (a warp is not new evidence; NaN stays NaN)."""
        step = px(STEP_FT, self.pixel_ft)
        s0, s1, t0, t1 = self.window()
        S, T = np.meshgrid(np.arange(s0, s1, step), np.arange(t0, t1, step))
        f = self.frame
        X = (f.origin[0] + S * f.a[0] + T * f.b[0] - self.cx0).astype(np.float32)
        Y = (f.origin[1] + S * f.a[1] + T * f.b[1] - self.cy0).astype(np.float32)
        rect = cv.remap(img, X, Y, cv.INTER_NEAREST, borderMode=cv.BORDER_CONSTANT, borderValue=float('nan'))
        return rect, S[0], T[:, 0]

    def spine(self):
        """t of the row's spine: the strongest thin line along the row in the middle of the stall
        depth (measured), else the middle of the depth. Returns (t, measured)."""
        td0, td1 = self.stall_depth()
        vals = np.where(self.exposed, self.weight, np.nan).astype(np.float32)
        rect, s_ax, t_ax = self.rectify_nearest(vals)
        with np.errstate(all='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                Q = np.nanmedian(rect, axis=1)
        Q = np.nan_to_num(Q, nan=float(np.nanmedian(Q)) if np.isfinite(Q).any() else 0.)
        k = max(3, int(round(2.0 / STEP_FT)) | 1)
        hp = Q - np.convolve(Q, np.ones(k) / k, mode='same')
        depth = (t_ax >= td0) & (t_ax <= td1)
        mid = (t_ax >= td0 + .2 * (td1 - td0)) & (t_ax <= td1 - .2 * (td1 - td0))
        if mid.sum() >= 3 and depth.sum() >= 5:
            med, mad = _robust(hp[depth])
            i = int(np.flatnonzero(mid)[np.argmax(hp[mid])])
            if hp[i] > med + SPINE_MAD * mad:
                return float(t_ax[i]), True
        return (td0 + td1) / 2., False

    @staticmethod
    def _smooth(P):
        Pf = np.nan_to_num(P, nan=np.nanmedian(P) if np.isfinite(P).any() else 0.)
        k = max(1, int(round(1.0 / STEP_FT)))
        return np.convolve(Pf, np.ones(k) / k, mode='same')

    @staticmethod
    def _merged_runs(Ps, thr):
        runs = _runs(Ps > thr, min_len=max(2, int(round(1.5 / STEP_FT))))
        gap = int(round(1.5 / STEP_FT))
        merged = []
        for a, b in runs:
            if merged and a - merged[-1][1] <= gap:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        return merged

    @staticmethod
    def _edges(Ps, s_ax, a, b, base):
        """Rise and fall of a run [a, b): where the profile crosses half-way between the run's own
        level and the pavement's (the method's 'rises at ... falls at ...'), interpolated."""
        mid = (float(np.median(Ps[a:b])) + base) / 2.
        def cross(i, step):
            while 0 <= i + step < len(Ps) and Ps[i + step] >= mid:
                i += step
            j = i + step
            if not 0 <= j < len(Ps):
                return float(s_ax[i])
            f = (Ps[i] - mid) / (Ps[i] - Ps[j] + 1e-9)
            return float(s_ax[i] + np.clip(f, 0., 1.) * (s_ax[j] - s_ax[i]))
        return cross(a, -1), cross(b - 1, 1)

    def band(self):
        """Blue band along the row: the s-run whose blue profile stands above the window's own level,
        pooled over the stall depth and for each half of the row (either side of its spine)."""
        P, s_ax, t_ax, rect, ok, depth, counts, spread = self.profiles()
        Ps = self._smooth(P)
        med, mad = _robust(Ps)
        thr = med + 1.5 * mad
        merged = self._merged_runs(Ps, thr)
        read_s = self._read_s_range()
        def overlap(r):
            if read_s is None:
                return Ps[r[0]:r[1]].sum()
            lo, hi = s_ax[r[0]], s_ax[r[1] - 1]
            return max(0., min(hi, read_s[1]) - max(lo, read_s[0]))
        if not merged:
            self.flags.append('no blue band stands out in the row profile')
            lo, hi = read_s if read_s is not None else (s_ax[0], s_ax[-1])
            run = None
        else:
            run = max(merged, key=overlap)
            lo, hi = self._edges(Ps, s_ax, run[0], run[1], med)
        cols = (s_ax >= lo) & (s_ax <= hi)
        Q = (rect[:, cols].sum(1) / (ok[:, cols].sum(1) + 1e-6))
        qm, qd = _robust(Q)
        trows = np.flatnonzero(Q > qm + 1.5 * qd)
        t0, t1 = (float(t_ax[trows.min()]), float(t_ax[trows.max()])) if len(trows) else depth
        tm, measured = self.spine()
        halves = []
        for name, (ta, tb) in (('near', (depth[0], tm)), ('far', (tm, depth[1]))):
            if tb - ta < px(2., self.pixel_ft):
                continue
            Ph, _, _, _, _, _, ch, _ = self.profiles(t_range=(ta, tb))
            Phs = self._smooth(Ph)
            runs = self._merged_runs(Phs, thr)
            if not runs:
                halves.append(dict(half=name, t=[float(ta), float(tb)], s0=None, s1=None, samples=int(np.median(ch))))
                continue
            r = max(runs, key=lambda q: max(0., min(s_ax[q[1] - 1], hi) - max(s_ax[q[0]], lo)) + 1e-3 * Phs[q[0]:q[1]].sum())
            h0, h1 = self._edges(Phs, s_ax, r[0], r[1], med)
            halves.append(dict(half=name, t=[float(ta), float(tb)], s0=h0, s1=h1, samples=int(np.median(ch[r[0]:r[1]]))))
        n_in = int(np.median(counts[cols])) if cols.any() else 0
        return dict(s0=lo, s1=hi, t0=t0, t1=t1, threshold=float(thr), profile=Ps.tolist(), s_axis=s_ax.tolist(),
                    halves=halves, spine_t=float(tm), spine_measured=bool(measured), samples_per_station=n_in,
                    spread=float(np.nanmedian(spread[cols])) if cols.any() and np.isfinite(spread[cols]).any() else None)

    def line_peaks(self):
        """s positions of thin lines running along the stall lines (cell edges), strongest first."""
        P, s_ax, *_ = self.profiles('thin')
        Pf = np.nan_to_num(P, nan=0.)
        k = max(3, int(round(1.5 / STEP_FT)) | 1)
        hp = Pf - np.convolve(Pf, np.ones(k) / k, mode='same')
        med, mad = _robust(hp)
        peaks = [i for i in range(1, len(hp) - 1) if hp[i] >= hp[i - 1] and hp[i] >= hp[i + 1] and hp[i] > med + 2 * mad]
        peaks.sort(key=lambda i: -hp[i])
        out = []
        for i in peaks:
            if all(abs(s_ax[i] - o[0]) > px(1.0, self.pixel_ft) for o in out):
                out.append((float(s_ax[i]), float((hp[i] - med) / mad)))
        return out

    def _read_s_range(self):
        if not self.read:
            return None
        st = np.concatenate([self.frame.to_frame(r['polygon']) for r in self.read])
        return float(st[:, 0].min()), float(st[:, 0].max())

    def read_cells(self, peaks):
        """The model's read as row-frame cells; rectangle cell edges snap to measured blue lines."""
        cells = []
        for r in self.read:
            st = self.frame.to_frame(r['polygon'])
            kind = r.get('kind', 'aisle')
            if kind == 'triangle':
                cells.append(dict(kind='triangle', st=st.tolist(), src='read'))
                continue
            lo, hi = float(st[:, 0].min()), float(st[:, 0].max())
            lo, hi = self._snap(lo, peaks), self._snap(hi, peaks)
            cells.append(dict(kind=kind, s=[lo, hi], t=[float(st[:, 1].min()), float(st[:, 1].max())], src='read'))
        return cells

    def _snap(self, s, peaks):
        near = [p for p, _ in peaks if abs(p - s) <= px(SNAP_FT, self.pixel_ft)]
        return min(near, key=lambda p: abs(p - s)) if near else s

    def cell_polygon(self, c):
        if c['kind'] == 'triangle':
            return geom.poly(self.frame.to_image(c['st']))
        (s0, s1), (t0, t1) = c['s'], c['t']
        return geom.poly(self.frame.to_image([[s0, t0], [s1, t0], [s1, t1], [s0, t1]]))

    # ---- pixel support ----------------------------------------------------------------------
    def pixels(self, region, inner=True, strokes=None, src=None, channel=None):
        """Exposed pixels (overhead coords, on the source's own grid) and their hatch signal inside a
        region, minus its edge strokes and, when given, minus `strokes` (the painted edges between
        parts inside the region: a single line looks periodic at every pitch along its own
        direction). Channel 'thin' = thin-mark weight; 'br' = signed B-R residual with each row
        station's median removed and bright neutral pixels (white strokes, glare) left out."""
        src = src or self.src
        channel = channel or self.channel
        if region is None or region.is_empty:
            return np.zeros((0, 2)), np.zeros(0)
        if inner:
            region = region.buffer(-px(EDGE_MARGIN_FT, self.pixel_ft))
            if strokes is not None and not strokes.is_empty:
                region = region.difference(strokes)
            if region.is_empty:
                return np.zeros((0, 2)), np.zeros(0)
        P = geom.region_pixels(region, (self.cy1, self.cx1), step=1. / src.F)
        if not len(P):
            return P, np.zeros(0)
        vals, mask = src.values(channel)
        iu = np.rint((P[:, 0] - src.ev.x0) * src.F).astype(int)
        iv = np.rint((P[:, 1] - src.ev.y0) * src.F).astype(int)
        ok = (iu >= 0) & (iv >= 0) & (iu < mask.shape[1]) & (iv < mask.shape[0])
        P, iu, iv = P[ok], iu[ok], iv[ok]
        ex = mask[iv, iu]
        P, z = P[ex], vals[iv, iu][ex].astype(float)
        if channel == 'br' and len(P):
            z = hatchfit.station_center(z, self.frame.to_frame(P)[:, 0], px(STEP_FT, self.pixel_ft))
        return P, z

    def _stripe_read(self, stripe):
        """The model's read of one visible stripe -> dict(angle_deg, pitch_px|None, phase_px|None)."""
        if stripe and stripe.get('angle_deg') is not None:      # already parsed (a group result's stripe_read)
            return dict(stripe)
        if not stripe or not stripe.get('on') or len(stripe['on']) != 2:
            return None
        p, q = np.asarray(stripe['on'], float)
        if np.hypot(*(q - p)) < px(1., self.pixel_ft):
            return None
        a = geom.angle_of(q - p)
        if geom.angle_diff(a, geom.angle_of(self.frame.b)) < MIN_ACROSS_DEG:
            self.flags.append('the read stripe runs along the aisle edges: ignored')
            return None
        t = np.radians(a); n = np.array([-np.sin(t), np.cos(t)])
        pitch = None
        if stripe.get('next') is not None:
            d = abs(float(n @ (np.asarray(stripe['next'], float) - p)))
            lo, hi = px(PITCH_FT[0], self.pixel_ft), px(PITCH_FT[1], self.pixel_ft)
            pitch = d if lo <= d <= hi else None
            if pitch is None:
                self.flags.append(f'read stripe spacing {d * self.pixel_ft:.2f} ft is outside {PITCH_FT} ft: ignored')
        return dict(angle_deg=float(a), pitch_px=pitch, line=float(n @ p))

    def strokes(self, cells):
        """Painted edges of every cell (shared edges inside a union included)."""
        m = px(EDGE_MARGIN_FT, self.pixel_ft)
        polys = [self.cell_polygon(c) for c in cells]
        return geom.union([p.exterior.buffer(m) for p in polys if p is not None])

    def _search_space(self):
        along = geom.angle_of(self.frame.b)
        lo, hi = px(PITCH_FT[0], self.pixel_ft), px(PITCH_FT[1], self.pixel_ft)
        r = self.stripe_read
        if r:
            angles = [a % 180. for a in np.arange(r['angle_deg'] - READ_ANGLE_DEG, r['angle_deg'] + READ_ANGLE_DEG + .1, 1.)]
            pitches = (np.geomspace(max(lo, READ_PITCH[0] * r['pitch_px']), min(hi, READ_PITCH[1] * r['pitch_px']), 15)
                       if r['pitch_px'] else np.geomspace(lo, hi, 24))
        else:
            angles = list(np.arange(0., 180., COARSE_ANGLE_DEG))
            pitches = np.geomspace(lo, hi, 24)
        angles = [a for a in angles if geom.angle_diff(a, along) >= MIN_ACROSS_DEG]
        return angles, pitches, along

    def candidate(self, striped, cells=None, src=None, channel=None):
        """The method's least-squares search (hatchfit.search) on one source and channel: pooled
        pixels of all striped parts, one nuisance mean per part, held-out halves along the row."""
        src = src or self.src; channel = channel or self.channel
        polys = [self.cell_polygon(c) for c in striped]
        region = geom.union(polys)
        P, z = self.pixels(region, strokes=self.strokes(cells or striped), src=src, channel=channel)
        if len(P) < 20:
            return None, P
        from shapely import contains_xy
        lab = np.full(len(P), -1)
        for i, pg in enumerate(polys):
            if pg is not None:
                lab[(lab < 0) & contains_xy(pg, P[:, 0], P[:, 1])] = i
        S = hatchfit.Samples(P, z, groups=lab, split=self.frame.to_frame(P)[:, 0])
        angles, pitches, along = self._search_space()
        hw = px(PAINT_WIDTH_FT / 2., self.pixel_ft) + .5 / src.F
        return hatchfit.search(S, angles, pitches, along, MIN_ACROSS_DEG, half_width=hw), P

    def fit_grid(self, striped, cells=None, src=None, channel=None):
        """ONE grid for all striped parts of the group; stripes kept across the aisle. With a read
        stripe the search stays near it, and a fit that fails the method's checks (hatchfit.rating:
        two repeats, centres on paint, held-out halves agree, stronger than the background repeat)
        gives way to the read."""
        src = src or self.src; channel = channel or self.channel
        c, P = self.candidate(striped, cells, src, channel)
        passes, value, why = hatchfit.rating(c, FIT_CONTRAST)
        r = self.stripe_read
        g = None
        if c is not None:
            g = dict(angle_deg=c['angle_deg'], pitch_px=c['pitch_px'], phase_px=c['phase_px'], pixels=c['pixels'],
                     source='fit near the read stripe' if r else 'fit', background=c['background_r2'],
                     r2=round(c['r2'], 4), heldout_r2=None if c['heldout_r2'] is None else round(c['heldout_r2'], 4),
                     phase_agree=None if c['phase_agree'] is None else round(c['phase_agree'], 3),
                     strength=round(c['strength'], 3), centre_contrast=(c.get('support') or {}).get('contrast'),
                     heldout_contrast=None if c.get('heldout_contrast') is None else round(c['heldout_contrast'], 3),
                     aliases=c.get('aliases'), ambiguous=c.get('ambiguous'), passes=passes, why=why)
        if r and r['pitch_px'] and (c is None or not passes):
            pitch = r['pitch_px']
            g = dict(angle_deg=r['angle_deg'], pitch_px=pitch, phase_px=r['line'] % pitch, pixels=int(len(P)),
                     source='read stripe (no measured repeat passed the checks)', background=None if c is None else c['background_r2'],
                     passes=False, why=why, fit_rejected=None if c is None else
                     {k: (round(c[k], 3) if isinstance(c[k], float) else c[k]) for k in ('angle_deg', 'pitch_px', 'r2', 'heldout_r2', 'strength')})
        if g is not None:
            region = geom.union([self.cell_polygon(x) for x in striped])
            Pt, wt = self.pixels(region, strokes=self.strokes(cells or striped), src=src, channel='thin')
            g['coherence'] = float(hatchfit.coherence(Pt, wt, g)) if len(Pt) >= 10 else 0.
            g['evidence'] = src.name; g['channel'] = channel
        return g

    def choose_source(self, striped, cells):
        """Rate every source x channel by the method's own checks on the same parts; keep the
        strongest (passing first, then held-out stripe/gap contrast) and record the table."""
        table = []
        for src in self.sources:
            for ch in CHANNELS:
                c, _ = self.candidate(striped, cells, src, ch)
                ok, value, why = hatchfit.rating(c, FIT_CONTRAST)
                row = dict(source=src.name, channel=ch, passes=ok, heldout_contrast=round(value, 3), why=why)
                if c is not None:
                    row.update(angle_deg=round(c['angle_deg'], 1), pitch_ft=round(c['pitch_px'] * self.pixel_ft, 2),
                               heldout_r2=None if c['heldout_r2'] is None else round(c['heldout_r2'], 4),
                               r2=round(c['r2'], 4), strength=round(c['strength'], 2), phase_agree=None if c['phase_agree'] is None else round(c['phase_agree'], 3),
                               centre_contrast=(c.get('support') or {}).get('contrast'), pixels=c['pixels'], ambiguous=c.get('ambiguous'))
                table.append(row)
        best = max(table, key=lambda t: (t['passes'], t['heldout_contrast']))
        self.src = next(s for s in self.sources if s.name == best['source'])
        self.channel = best['channel']
        self.view_crop = self.src.at_overhead_scale(self.crop.shape)
        self.evidence = dict(chosen=best['source'], channel=best['channel'], passes=best['passes'], table=table,
                             notes=self.source_notes, info={s.name: s.ev.info for s in self.sources})
        return best

    def support(self, cell, grid):
        P, w = self.pixels(self.cell_polygon(cell))
        if grid is None or len(P) < 10:
            return 0.
        return geom.grid_support(P, w, grid)

    def region_support(self, region, grid, half=None):
        """Phase-locked support of `grid` in a region; `half` 0/1 keeps one set of alternate strips
        along the row (the same strips for every hypothesis)."""
        P, w = self.pixels(region)
        if half is not None and len(P):
            k = np.floor(self.frame.to_frame(P)[:, 0] / self.strip_px).astype(int) % 2
            P, w = P[k == half], w[k == half]
        if grid is None or len(P) < 10:
            return 0.
        return geom.grid_support(P, w, grid)

    def score(self, cells, name, domain):
        """Pixel support of one structure hypothesis with its own shared grid, over a domain common
        to all hypotheses: its striped parts should carry the grid, everything else should not."""
        striped = [c for c in cells if c['kind'] in ('aisle', 'triangle')]
        grid = self.fit_grid(striped, cells) if striped else None
        S = geom.union([self.cell_polygon(c) for c in striped]).intersection(domain)
        U = domain.difference(S)
        A = max(domain.area, 1e-6)
        def total(half=None):
            s_in, s_out = self.region_support(S, grid, half), self.region_support(U, grid, half)
            return S.area / A * (s_in - SUPPORT_TAU) + U.area / A * (SUPPORT_TAU - s_out), s_in, s_out
        tot, s_in, s_out = total()
        halves = [round(float(total(h)[0]), 4) for h in (0, 1)]
        parts = [dict(kind=c['kind'], support=round(self.support(c, grid), 4)) for c in cells]
        return dict(name=name, score=round(float(tot), 4), halves=halves, grid=grid, cells=cells, parts=parts,
                    striped_support=round(s_in, 4), unstriped_support=round(s_out, 4))

    def structure_guard(self, read, alt):
        """Why `alt` may not replace the read's structure, or None. It may not unstripe a sizeable
        area that the read's grid finds striped, nor stripe a sizeable area where its own grid is
        not supported on both sets of held-out strips. And it must rest on a measured repeat that
        passed the method's checks: without one, pixel support is too weak to overrule the read
        (s17.4: insufficient evidence is reported, not turned into new structure)."""
        if not (alt.get('grid') or {}).get('passes'):
            return "its grid is not a measured repeat that passed the hatch checks (too little evidence to change the read's structure)"
        def striped(h):
            return geom.union([self.cell_polygon(c) for c in h['cells'] if c['kind'] in ('aisle', 'triangle')])
        R, B = striped(read), striped(alt)
        ref = max(R.area, 1e-6)
        sq = self.pixel_ft ** 2
        erased, added = R.difference(B), B.difference(R)
        if erased.area > GUARD_SHARE * ref and read['grid'] is not None:
            s = self.region_support(erased, read['grid'])
            if s > SUPPORT_TAU:
                return f"it unstripes {erased.area * sq:.0f} sq ft the read's grid finds striped (support {s:.2f})"
        if added.area > GUARD_SHARE * ref:
            sh = [self.region_support(added, alt['grid'], k) for k in (0, 1)]
            if alt['grid'] is None or min(sh) <= SUPPORT_TAU:
                return f"it stripes {added.area * sq:.0f} sq ft its grid does not support on both held-out strip sets ({[round(v, 2) for v in sh]})"
        return None

    def hypotheses(self):
        peaks = self.line_peaks()
        band = self.band()
        read = self.read_cells(peaks)
        hyps = []
        if read:
            hyps.append(('read', read))
            rect = [i for i, c in enumerate(read) if c['kind'] in ('aisle', 'stall')]
            for i in rect:                       # swap one aisle/stall label at a time
                alt = [dict(c) for c in read]
                alt[i]['kind'] = 'stall' if read[i]['kind'] == 'aisle' else 'aisle'
                if any(c['kind'] in ('aisle', 'triangle') for c in alt):
                    hyps.append((f'swap {i} {read[i]["kind"]}->{alt[i]["kind"]}', alt))
            rest = [c for c in read if c['kind'] != 'triangle']
            if any(c['kind'] == 'triangle' for c in read) and any(c['kind'] == 'aisle' for c in rest):
                hyps.append(('no end triangle', rest))
        # the hatch evidence: every source rated on the read's striped parts (else the band)
        striped_read = [c for c in read if c['kind'] in ('aisle', 'triangle')]
        base = striped_read or [dict(kind='aisle', s=[band['s0'], band['s1']], t=[band['t0'], band['t1']], src='band')]
        self.choose_source(base, read or base)
        # data-only partition: cells between the strongest blue lines inside the band
        def partition(lo_s, hi_s, t0, t1, tag):
            edges = sorted({lo_s, hi_s, *[p for p, _ in peaks if lo_s - 1 < p < hi_s + 1]})
            return [dict(kind='aisle', s=[lo, hi], t=[t0, t1], src=tag) for lo, hi in zip(edges[:-1], edges[1:])
                    if hi - lo >= px(2.5, self.pixel_ft)]
        def label(cells):
            probe = self.fit_grid(cells)
            for c in cells:
                c['kind'] = 'aisle' if self.support(c, probe) > SUPPORT_TAU else 'stall'
            return any(c['kind'] == 'aisle' for c in cells)
        cells = partition(band['s0'], band['s1'], band['t0'], band['t1'], 'data')
        if cells and label(cells):
            hyps.append(('data', cells))
        # per half of the row (either side of the spine): a band across the row with a striped cap
        # on one side and an open accessible bay on the other is the method's own structure
        halves = [h for h in band.get('halves', []) if h.get('s0') is not None]
        if len(halves) == 2 and max(abs(halves[0]['s0'] - halves[1]['s0']), abs(halves[0]['s1'] - halves[1]['s1'])) > px(1., self.pixel_ft):
            cells = []
            for h in halves:
                t0, t1 = max(h['t'][0], band['t0']), min(h['t'][1], band['t1'])
                if t1 - t0 >= px(2., self.pixel_ft):
                    cells += partition(h['s0'], h['s1'], t0, t1, f"data {h['half']} half")
            if cells and label(cells):
                hyps.append(('data by half', cells))
        # a group was read because striped paint is there: a structure without any striped part
        # erases it, which the method forbids ('uncertain' never means 'erase all structure', s29.2)
        hyps = [(n, c) for n, c in hyps if any(x['kind'] in ('aisle', 'triangle') for x in c)]
        domain = geom.union([self.cell_polygon(c) for _, cs in hyps for c in cs])
        scored = [self.score(c, n, domain) for n, c in hyps]
        return band, peaks, scored

    # ---- run ------------------------------------------------------------------------------
    def run(self):
        band, peaks, scored = self.hypotheses()
        if not scored:
            return dict(id=self.id, ok=False, flags=self.flags + ['no hypothesis could be built'])
        best = max(scored, key=lambda h: h['score'])
        if len(scored) < 2:
            self.flags.append('only one structure hypothesis could be formed')
        if scored[0]['name'] == 'read' and best['name'] != 'read':
            # the read stands unless the pixels clearly prefer another structure: by a margin over
            # the whole group, on each set of held-out strips (s17.4: held-out patches choose between
            # competing hypotheses), without erasing striping the paint supports and without
            # striping pavement that does not carry the grid (s29: never erase, only tighten;
            # penalise unsupported expansion)
            rd, best = scored[0], scored[0]
            for h in sorted(scored[1:], key=lambda h: -h['score']):
                if h['score'] <= rd['score'] + READ_MARGIN:
                    break
                why = self.structure_guard(rd, h)
                if why is None and not all(b > r for b, r in zip(h['halves'], rd['halves'])):
                    why = f"not better on both held-out strip sets ({h['halves']} vs {rd['halves']})"
                if why:
                    self.flags.append(f"'{h['name']}' scores higher than the read ({h['score']:.3f} vs {rd['score']:.3f}) but {why}: read kept")
                    continue
                self.flags.append(f"pixels prefer '{h['name']}' over the read ({h['score']:.3f} vs {rd['score']:.3f}, "
                                  f"held-out strips {h['halves']} vs {rd['halves']}): look again")
                best = h
                break
        grid = best['grid']
        parts = []
        for c, p in zip(best['cells'], best['parts']):
            pg = self.cell_polygon(c)
            if pg is not None:
                parts.append(dict(kind=c['kind'], polygon=[list(map(float, q)) for q in pg.exterior.coords[:-1]],
                                  support=p['support'], source=c.get('src')))
        striped = geom.union([geom.poly(p['polygon']) for p in parts if p['kind'] in ('aisle', 'triangle')])
        stalls = geom.union([geom.poly(p['polygon']) for p in parts if p['kind'] == 'stall'])
        clip = striped.difference(stalls) if not stalls.is_empty else striped
        # clip the whole painted width, not only the centre line (spec s17.7.3): a centre line
        # this far inside keeps its stroke inside the permitted area
        clip = clip.buffer(-px(PAINT_WIDTH_FT / 2., self.pixel_ft)) if not clip.is_empty else clip
        occ = [geom.poly([[o[0], o[1]], [o[2], o[1]], [o[2], o[3]], [o[0], o[3]]]) for o in self.occluders]
        records = geom.stripe_records(grid, clip, occluders=occ, min_len=px(.5, self.pixel_ft)) if grid else []
        stripes = [r['points'] for r in records]
        if grid and geom.angle_diff(grid['angle_deg'], geom.angle_of(self.frame.b)) < MIN_ACROSS_DEG:
            self.flags.append('stripe direction runs along the aisle edges')
        if grid and grid['coherence'] < .05:
            self.flags.append(f"weak stripe repeat (coherence {grid['coherence']:.3f}): faded or occluded")
        if grid and grid.get('ambiguous'):
            self.flags.append(f"stripe repeat ambiguous (aliases {grid.get('aliases')}): check the pitch on a close card")
        if self.evidence and not self.evidence['passes'] and not (grid and str(grid.get('source', '')).startswith('read stripe')):
            self.flags.append('no evidence source passed the method\'s hatch checks: the grid is the best weak fit')
        keys = ('angle_deg', 'pitch_px', 'phase_px', 'coherence', 'pixels', 'source', 'background', 'evidence', 'channel',
                'r2', 'heldout_r2', 'phase_agree', 'strength', 'centre_contrast', 'heldout_contrast', 'aliases', 'ambiguous', 'passes', 'why', 'fit_rejected')
        return dict(id=self.id, ok=True, color='blue', frame=self.frame.as_dict(),
                    band={k: band[k] for k in ('s0', 's1', 't0', 't1', 'halves', 'spine_t', 'spine_measured', 'samples_per_station', 'spread')},
                    line_peaks=[[round(p, 2), round(s, 2)] for p, s in peaks[:12]], parts=parts,
                    grid=None if grid is None else {k: grid.get(k) for k in keys if k in grid},
                    stripes=stripes, stripe_records=records, hypotheses=[dict(name=h['name'], score=h['score'], halves=h.get('halves'), parts=h['parts'],
                                                      grid=None if h['grid'] is None else {k: round(h['grid'][k], 3) for k in ('angle_deg', 'pitch_px', 'phase_px', 'coherence')})
                                                 for h in scored],
                    chosen=best['name'], flags=self.flags, stripe_read=self.stripe_read, evidence=self.evidence)

    def diagnostic(self, result, path, width=1000):
        """Row-frame picture: boosted view straightened, chosen cells, stripes, band and the blue profile."""
        rect, s_ax, t_ax = self.rectify(view(self.view_crop, 'sat', self.pixel_ft))
        resid, _, _ = self.rectify(view(self.view_crop, 'resid', self.pixel_ft))
        k = width / max(1, rect.shape[1])
        def big(im):
            return cv.resize(im, (width, max(1, int(im.shape[0] * k))), interpolation=cv.INTER_NEAREST)
        a, b = big(rect), big(resid)
        def to_px(st):
            st = np.atleast_2d(st)
            return np.c_[(st[:, 0] - s_ax[0]) / (s_ax[1] - s_ax[0]) * k, (st[:, 1] - t_ax[0]) / (t_ax[1] - t_ax[0]) * k]
        for im in (a, b):
            for p in result.get('parts', []):
                st = self.frame.to_frame(p['polygon'])
                col = (0, 255, 0) if p['kind'] == 'stall' else (255, 255, 0) if p['kind'] == 'aisle' else (255, 0, 255)
                cv.polylines(im, [np.rint(to_px(st)).astype(np.int32)], True, col, 2)
                c = to_px(st.mean(0))[0]
                cv.putText(im, f"{p['kind']} {p['support']:.2f}", (int(c[0]) - 40, int(c[1])), cv.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2)
            for s in result.get('stripes', []):
                q = np.rint(to_px(self.frame.to_frame(s))).astype(np.int32)
                cv.line(im, tuple(q[0]), tuple(q[1]), (255, 128, 0), 1)
            for s, _ in result.get('line_peaks', []):
                x = int((s - s_ax[0]) / (s_ax[1] - s_ax[0]) * k)
                cv.line(im, (x, 0), (x, 8), (0, 0, 255), 2)
        out = np.vstack([a, np.full((6, width, 3), 255, np.uint8), b])
        gr = result.get('grid') or {}
        src = f"{gr.get('source', 'no grid')} | evidence {gr.get('evidence', '-')}/{gr.get('channel', '-')}"
        cv.putText(out, f"{self.id} [{src}]: chosen {result.get('chosen')}  grid {json.dumps({k: round(v, 2) for k, v in gr.items() if k in ('angle_deg', 'pitch_px', 'phase_px', 'coherence', 'r2', 'heldout_r2') and isinstance(v, (int, float))})}",
                   (5, out.shape[0] - 8), cv.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 2)
        cv.imwrite(str(path), out)
        return path


def run_group(image, pixel_ft, layout, spec, gid, diag_dir=None, sources=None):
    """Run the subroutine for one group spec (from handicap_inputs.json) against layout.json.
    `sources`: optional sources.provider(...) adding Google / drone-photo evidence."""
    rows = {r['id']: r for r in layout.get('rows', [])}
    row = rows.get(spec.get('row'))
    lines = [l for l in (row or {}).get('stall_lines', []) if np.asarray(l).shape == (2, 2)]
    if len(lines) < 2:
        return dict(id=gid, ok=False, flags=[f"row {spec.get('row')} has fewer than two stall lines for a row frame"])
    g = Group(image, pixel_ft, lines, spec['box'], spec.get('read', []), spec.get('occluders', []), gid, spec.get('stripe'), sources)
    result = g.run()
    result['row'] = spec.get('row')
    if diag_dir is not None and result.get('ok'):
        Path(diag_dir).mkdir(parents=True, exist_ok=True)
        g.diagnostic(result, Path(diag_dir) / f'{gid}_frame.png')
    return result
