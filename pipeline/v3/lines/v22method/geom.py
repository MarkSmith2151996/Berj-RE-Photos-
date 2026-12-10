"""Row frames, the periodic stripe-grid fit and stripe clipping (general code, no site constants).

Conventions: overhead pixel coordinates, x right, y down. A stripe grid is (angle_deg, pitch_px,
phase_px): stripe direction d = (cos a, sin a), normal n = (-sin a, cos a); the stripes are the
lines n.p = phase + k * pitch. Angles are image degrees modulo 180.
"""
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, MultiLineString, Polygon, box as shape_box
from shapely.ops import unary_union


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def angle_of(d):
    """Image angle (deg, 0..180) of a direction."""
    return float(np.degrees(np.arctan2(d[1], d[0])) % 180.)


def angle_diff(a, b):
    """Smallest difference of two undirected angles (deg)."""
    d = abs((a - b) % 180.)
    return float(min(d, 180. - d))


@dataclass
class Frame:
    """A row frame: p = origin + s * a + t * b, with a along the row and b along its stall lines.

    The basis is not orthogonal for angled stalls, so stall lines become vertical (s constant)
    in the frame: this is the straightened ('rectified') row of the method.
    """
    origin: np.ndarray
    a: np.ndarray
    b: np.ndarray
    pitch: float = 0.

    def to_frame(self, p):
        p = np.atleast_2d(np.asarray(p, float)) - self.origin
        m = np.linalg.inv(np.c_[self.a, self.b])
        return p @ m.T

    def to_image(self, st):
        st = np.atleast_2d(np.asarray(st, float))
        return self.origin + st[:, :1] * self.a + st[:, 1:2] * self.b

    def as_dict(self):
        return dict(origin=self.origin.tolist(), a=self.a.tolist(), b=self.b.tolist(), pitch_px=float(self.pitch))


def row_frame(stall_lines, near=None, max_lines=8):
    """Frame from a row's own clear stall lines (each [[x,y],[x,y]]).

    b is the median stall-line direction; a is the direction of the line through the stall
    lines' mid points (the row axis); the pitch is the median spacing along a. With `near`, the
    lines closest to that point are used, so a long or slightly curved row gives a local frame.
    """
    q = np.asarray([l for l in stall_lines if np.asarray(l).shape == (2, 2)], float)
    if len(q) == 0:
        raise ValueError('row has no stall lines to build a frame from')
    mids = q.mean(axis=1)
    if near is not None and len(q) > max_lines:
        keep = np.argsort(np.linalg.norm(mids - np.asarray(near, float), axis=1))[:max_lines]
        q, mids = q[keep], mids[keep]
    d = q[:, 1] - q[:, 0]
    d /= np.linalg.norm(d, axis=1)[:, None]
    d[d @ d[0] < 0] *= -1
    b = unit(np.median(d, axis=0))
    if len(q) >= 2:
        c = mids - mids.mean(axis=0)
        a = unit(np.linalg.svd(c, full_matrices=False)[2][0])
        if abs(a @ b) > .97:          # lines in one column (stacked): fall back to the perpendicular
            a = np.array([-b[1], b[0]])
    else:
        a = np.array([-b[1], b[0]])
    if a[0] * b[1] - a[1] * b[0] < 0:  # right-handed: s grows along the row, t along the lines
        a = -a
    origin = q[np.argmin(np.linalg.norm(mids - (np.asarray(near, float) if near is not None else mids.mean(0)), axis=1))][0]
    f = Frame(np.asarray(origin, float), a, b)
    s = np.sort(f.to_frame(mids)[:, 0])
    gaps = np.diff(s)
    gaps = gaps[gaps > 1e-6]
    f.pitch = float(np.median(gaps)) if len(gaps) else 0.
    return f


def periodic_fit(points, weights, angles_deg, pitches_px, refine=True, exclude=None):
    """One periodic grid over weighted pixels: the (angle, pitch) whose complex sum is strongest.

    The weights are centred (mean removed) so the region's own shape does not count as a stripe.
    Returns dict(angle_deg, pitch_px, phase_px, coherence) where coherence = |sum w e^{i phi}| /
    sum |w| (0 = no repeat, 1 = perfect stripes). `exclude=(angle, min_deg)` keeps every tried
    angle (refinement included) at least min_deg away from `angle`.
    """
    P = np.asarray(points, float).reshape(-1, 2)
    w = np.asarray(weights, float).reshape(-1)
    if len(P) < 20:
        return None
    w = w - w.mean()
    norm = np.abs(w).sum() + 1e-9
    angles = np.asarray(angles_deg, float)
    pitches = np.asarray(pitches_px, float)

    def search(angs, pits):
        best = (-1., None, None, None)
        for a in angs:
            t = np.radians(a)
            proj = P @ np.array([-np.sin(t), np.cos(t)])
            for lam in pits:
                z = (w * np.exp(2j * np.pi * proj / lam)).sum()
                c = abs(z) / norm
                if c > best[0]:
                    best = (c, a, lam, z)
        return best

    c, a, lam, z = search(angles, pitches)
    if a is None:
        return None
    if refine:
        da = (angles[1] - angles[0]) if len(angles) > 1 else 1.
        dl = (pitches[1] / pitches[0]) if len(pitches) > 1 else 1.02
        ra = [x for x in np.arange(a - da, a + da + 1e-9, da / 6.)
              if exclude is None or angle_diff(x, exclude[0]) >= exclude[1]]
        rl = lam * np.linspace(1 / dl, dl, 13)
        c, a, lam, z = search(ra or [a], rl)
    phase = float((np.angle(z) / (2 * np.pi) * lam) % lam)
    return dict(angle_deg=float(a % 180.), pitch_px=float(lam), phase_px=phase, coherence=float(c))


def grid_support(points, weights, grid):
    """Phase-locked support of a fixed grid on these pixels: Re(z e^{-i phase}) / sum|w|, in -1..1."""
    P = np.asarray(points, float).reshape(-1, 2)
    w = np.asarray(weights, float).reshape(-1)
    if len(P) < 10:
        return 0.
    w = w - w.mean()
    t = np.radians(grid['angle_deg'])
    proj = P @ np.array([-np.sin(t), np.cos(t)])
    z = (w * np.exp(2j * np.pi * (proj - grid['phase_px']) / grid['pitch_px'])).sum()
    return float(z.real / (np.abs(w).sum() + 1e-9))


def stripe_segments(grid, region, min_len=1.):
    """Stripe lines of `grid` clipped to `region` (a shapely geometry); one list of segments."""
    if region is None or region.is_empty:
        return []
    t = np.radians(grid['angle_deg'])
    d = np.array([np.cos(t), np.sin(t)]); n = np.array([-np.sin(t), np.cos(t)])
    x0, y0, x1, y1 = region.bounds
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    lo, hi = (corners @ n).min(), (corners @ n).max()
    lam, ph = grid['pitch_px'], grid['phase_px']
    k0 = int(np.floor((lo - ph) / lam)) - 1; k1 = int(np.ceil((hi - ph) / lam)) + 1
    span = float(np.hypot(x1 - x0, y1 - y0)) + 10.
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    out = []
    for k in range(k0, k1 + 1):
        off = ph + k * lam
        base = c + (off - c @ n) * n
        line = LineString([base - d * span, base + d * span])
        cut = line.intersection(region)
        for g in getattr(cut, 'geoms', [cut]):
            if g.geom_type == 'LineString' and g.length >= min_len:
                out.append([list(g.coords[0]), list(g.coords[-1])])
    return out


def stripe_records(grid, region, occluders=(), min_len=1.):
    """Stripes of `grid` clipped once to `region`, each with its global index k and visibility
    (spec v2.2 Appendix A hatch_segments): a part under an occluder is kept, marked 'hidden', with
    the same k, so a hidden stretch never resets the phase. All parts are inferred geometry."""
    if grid is None or region is None or region.is_empty:
        return []
    occ = union([o for o in occluders if o is not None]) if occluders else Polygon()
    t = np.radians(grid['angle_deg'])
    d = np.array([np.cos(t), np.sin(t)]); n = np.array([-np.sin(t), np.cos(t)])
    x0, y0, x1, y1 = region.bounds
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    lo, hi = (corners @ n).min(), (corners @ n).max()
    lam, ph = grid['pitch_px'], grid['phase_px']
    k0 = int(np.ceil((lo - ph) / lam - 1e-9)); k1 = int(np.floor((hi - ph) / lam + 1e-9))
    span = float(np.hypot(x1 - x0, y1 - y0)) + 10.
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    out = []
    for k in range(k0, k1 + 1):
        base = c + (ph + k * lam - c @ n) * n
        cut = LineString([base - d * span, base + d * span]).intersection(region)
        parts = [('exposed', cut)] if occ.is_empty else [('exposed', cut.difference(occ)), ('hidden', cut.intersection(occ))]
        for vis, g in parts:
            for q in getattr(g, 'geoms', [g]):
                if q.geom_type == 'LineString' and q.length >= min_len:
                    a, b = np.asarray(q.coords[0]), np.asarray(q.coords[-1])
                    if (b - a) @ d < 0:
                        a, b = b, a
                    out.append(dict(k=k, visibility=vis, points=[a.tolist(), b.tolist()], status='inferred'))
    return sorted(out, key=lambda r: (r['k'], float(np.dot(r['points'][0], d))))


def poly(points):
    """A valid shapely polygon from a point list (self-crossings repaired), or None."""
    try:
        p = Polygon(np.asarray(points, float).reshape(-1, 2))
        p = p if p.is_valid else p.buffer(0)
        return p if p.area > 0 else None
    except Exception:
        return None


def region_pixels(region, shape, step=1.):
    """Pixel centres (x, y) inside a shapely region, clipped to the image."""
    from shapely import contains_xy
    x0, y0, x1, y1 = region.bounds
    x0 = max(0, int(np.floor(x0))); y0 = max(0, int(np.floor(y0)))
    x1 = min(shape[1] - 1, int(np.ceil(x1))); y1 = min(shape[0] - 1, int(np.ceil(y1)))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 2))
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1, step), np.arange(y0, y1 + 1, step))
    xs, ys = xs.ravel(), ys.ravel()
    inside = contains_xy(region, xs, ys)
    return np.c_[xs[inside], ys[inside]]


def union(polys):
    polys = [p for p in polys if p is not None and not p.is_empty]
    return unary_union(polys) if polys else Polygon()
