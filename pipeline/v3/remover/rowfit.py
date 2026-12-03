"""Fit a locally projective family of painted lines in native photo pixels."""
from dataclasses import dataclass

import cv2
import numpy as np

from ..yardstick.fakehole import dil, lab_l


@dataclass
class Row:
    origin: float
    lines: np.ndarray  # intercept and slope at origin
    x_range: tuple[int, int]
    evidence: list

    def tracks(self):
        x = np.arange(*self.x_range)
        return [(f"stall-{i+1}", np.column_stack((x, b + m * (x-self.origin))), 1)
                for i, (b, m) in enumerate(self.lines)]


def fit_row(image, blocked, origin, intercepts, slope, x_range):
    """Seed rough tracks from visible stubs, then fit from unmasked ridge votes.

    Regularize the intercept drift and slope across the row with low-order
    polynomials, retaining most of the directly observed local displacement.
    """
    assert not np.any(image[blocked]), 'fitter expects erased pixels'
    l = lab_l(image)
    z = l - cv2.GaussianBlur(l, (0, 0), 4)
    safe = ~dil(blocked, 13)
    x = np.arange(max(0, x_range[0]), min(image.shape[1], x_range[1]))
    vx = x - origin
    lines, evidence = [], []
    for intercept in intercepts:
        best = None
        for m in np.linspace(slope-.095, slope+.095, 39):
            for b in np.linspace(intercept-6, intercept+6, 25):
                y = np.rint(b + m*vx).astype(int)
                valid = (y >= 4) & (y < image.shape[0]-4)
                xx, yy = x[valid], y[valid]
                valid = safe[yy, xx]
                val = np.clip(z[yy[valid], xx[valid]], 0, 9)
                if len(val) < 12:
                    continue
                # Penalize extrapolation to an almost completely unseen line.
                rank = val.sum() / (len(val)+16) - .014*abs(b-intercept) - 1.4*abs(m-slope)
                if best is None or rank > best[0]:
                    best = (rank, b, m, int((val>1.5).sum()), len(val))
        if best is None or best[3] < 9:
            lines.append((intercept, slope))
            evidence.append({"ridge_px": 0, "visible_px": 0})
        else:
            _, b, m, n, visible = best
            lines.append((b, m))
            evidence.append({"ridge_px": n, "visible_px": visible})
    raw = np.array(lines)
    i = np.arange(len(raw))
    support = np.array([e['ridge_px'] for e in evidence])
    ok = support >= 9
    if ok.sum() < 2:
        return Row(origin, raw, x_range, evidence)
    result = raw.copy()
    for col, degree in ((0, 2), (1, 1)):
        pred = np.polyval(np.polyfit(i[ok], raw[ok, col], min(degree, ok.sum()-1), w=np.sqrt(support[ok])), i)
        weight = np.where(ok, np.clip(support / 45, .4, .9), 0)
        result[:, col] = weight * raw[:, col] + (1-weight)*pred
    if np.any(np.diff(result[:, 0]) < 8):
        raise ValueError('fitted stalls are not ordered')
    return Row(origin, result, x_range, evidence)


def warp_stalls(img, hole, blocked, row, *, y_range=None):
    """Copy at each pixel's local stall phase, checking all donor pixels."""
    y, x = np.where(hole)
    dst = img.copy()
    lines = row.lines
    z = lines[:, 0, None] + lines[:, 1, None] * (x-row.origin)
    seg = np.clip((y >= z).sum(axis=0)-1, 0, len(z)-2)
    col = np.arange(len(y))
    phase = seg + (y-z[seg, col]) / (z[seg+1, col]-z[seg, col])
    valid = ~dil(blocked, 1)
    todo = np.ones(len(y), bool)
    for k in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5):
        s = phase+k
        a = np.clip(np.floor(s).astype(int), 0, len(z)-2)
        sy = np.rint(z[a, col] + (s-a)*(z[a+1, col]-z[a, col])).astype(int)
        ok = todo & (s >= -.5) & (s <= len(z)-.5) & (sy>=0) & (sy<img.shape[0])
        if y_range:
            ok &= (sy >= y_range[0]) & (sy < y_range[1])
        ok[ok] &= valid[sy[ok], x[ok]]
        dst[y[ok], x[ok]] = img[sy[ok], x[ok]]
        todo[ok] = False
    filled = np.zeros(hole.shape, bool)
    filled[y[~todo], x[~todo]] = True
    return dst, filled
