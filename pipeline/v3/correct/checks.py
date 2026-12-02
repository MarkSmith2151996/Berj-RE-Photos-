"""Frozen native-scale correction gates. No candidate-selection logic here."""
import cv2 as cv
import numpy as np

LIMITS = dict(sharpness=.10, color=3., luminance=.15, seam=1., dark=.05,
              colored=.035, line_missing=.10, line_alignment=2., line_straight=2., line_spacing=2.)


def lab(image):
    return cv.cvtColor(image.astype(np.float32) / 255, cv.COLOR_BGR2Lab)


def lap(channel):
    return cv.Laplacian(channel, cv.CV_32F)


def dilate(mask, radius):
    size = 2 * radius + 1
    return cv.dilate(mask.astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))) != 0


def tiles(shape, size=512, stride=448):
    for y in range(0, shape[0], stride):
        for x in range(0, shape[1], stride):
            yield x, y, min(x + size, shape[1]), min(y + size, shape[0])


def sl(box):
    x, y, u, v = box
    return np.s_[y:v, x:u]


def equality(image, base, allowed, keep):
    diff = np.any(image != base, axis=2)
    return dict(outside=int(np.count_nonzero(diff & ~allowed)),
                kept=int(np.count_nonzero(diff & keep)))


def asphalt_support(base, pavement, occupied):
    gray = cv.cvtColor(base, cv.COLOR_BGR2GRAY)
    size = np.ones((7, 7), np.uint8)
    smooth = cv.morphologyEx(gray, cv.MORPH_GRADIENT, size) < 25
    local = cv.medianBlur(gray, 15).astype(np.int16)
    hsv = cv.cvtColor(base, cv.COLOR_BGR2HSV)
    return pavement & ~occupied & smooth & (abs(gray - local) < 8) & (gray > 90) & (gray < 207) & (hsv[..., 1] < 85)


class AsphaltCheck:
    """Ring and normal samples are fixed from V1/masks for every retry."""

    def __init__(self, base, mask, clean, exclusion):
        depth = cv.distanceTransform(mask.astype(np.uint8), cv.DIST_L2, 5)
        dist = cv.distanceTransform((~mask).astype(np.uint8), cv.DIST_L2, 5)
        self.ring = clean & (dist >= 6) & (dist <= 45)
        self.core = (depth >= 4) & ~exclusion
        self.base = lab(base)
        l = self.base[..., 0]
        self.ref = self.base[self.ring]
        self.valid = len(self.ref) >= 80 and self.core.sum() >= 32
        dx = cv.Sobel(depth, cv.CV_32F, 1, 0)
        dy = cv.Sobel(depth, cv.CV_32F, 0, 1)
        mag = np.maximum(np.hypot(dx, dy), .01)
        yy, xx = np.indices(mask.shape, dtype=np.float32)
        self.inside = (xx + 4 * dx / mag, yy + 4 * dy / mag)
        self.outside = (xx - 4 * dx / mag, yy - 4 * dy / mag)
        outer_valid = cv.remap(clean.astype(np.uint8), *self.outside, cv.INTER_NEAREST) != 0
        self.edge = (depth > 0) & (depth < 2) & outer_valid & ~exclusion
        pairs = self.ring[:, 8:] & self.ring[:, :-8]
        step = np.linalg.norm(self.base[:, 8:] - self.base[:, :-8], axis=2)
        self.step = max(4., float(np.percentile(step[pairs], 90)) * 1.25) if pairs.any() else 4.
        if self.valid:
            self.ref_lap = float(lap(l)[self.ring].var())
            self.ref_std = float(self.ref[:, 0].std())
            self.mean = self.ref.mean(axis=0)
            self.dark = float(np.percentile(self.ref[:, 0], 5)) - 3
            self.chroma = float(np.percentile(np.linalg.norm(self.ref[:, 1:] - self.mean[1:], axis=1), 95)) + 3

    def measure(self, image):
        support = dict(ring_pixels=int(self.ring.sum()), core_pixels=int(self.core.sum()), edge_pixels=int(self.edge.sum()))
        if not self.valid:
            return {}, support | dict(unscored='insufficient clean V1 asphalt ring or fill core')
        val = lab(image)
        pix = val[self.core]
        variance = float(lap(val[..., 0])[self.core].var())
        step = None
        if self.edge.sum() >= 20:
            a, b = (cv.remap(val, *m, cv.INTER_LINEAR) for m in (self.inside, self.outside))
            step = float(np.percentile(np.linalg.norm((a-b)[self.edge], axis=1), 90))
        score = dict(sharpness=abs(variance/max(.01, self.ref_lap)-1),
                     color=float(np.linalg.norm(pix.mean(axis=0)-self.mean)),
                     luminance=abs(float(pix[:, 0].std())/max(.1, self.ref_std)-1),
                     dark=float(np.mean(pix[:, 0] < self.dark)),
                     colored=float(np.mean(np.linalg.norm(pix[:, 1:]-self.mean[1:], axis=1) > self.chroma)))
        if step is not None:
            score['seam'] = step/self.step
        return score, support | dict(variance=variance, ring_variance=self.ref_lap,
                                     luminance_std=float(pix[:, 0].std()), ring_luminance_std=self.ref_std,
                                     boundary_p90=step, boundary_limit=self.step)


def stripe_profiles(image, a, b, count=None):
    """Rectify a 21-pixel strip; y runs across the stripe, x runs along it."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    delta = b-a
    length = float(np.linalg.norm(delta))
    if length < 2:
        raise ValueError('degenerate line')
    normal = np.array([-delta[1], delta[0]], np.float32)/length
    axis = np.linspace(a, b, count or (int(length)+1), dtype=np.float32)
    coords = axis[None] + np.arange(-10, 11, dtype=np.float32)[:, None, None]*normal
    return cv.remap(image, coords[..., 0], coords[..., 1], cv.INTER_LINEAR), coords


def line_check(image, points, mask=None, spacing_error=None):
    patch, coords = stripe_profiles(cv.cvtColor(image, cv.COLOR_BGR2GRAY), *points)
    smooth = cv.GaussianBlur(patch.astype(np.float32), (9, 3), 1.1)
    contrast = smooth[3:18] - np.median(smooth[[0, 1, 19, 20]], axis=0)
    offset = contrast.argmax(axis=0)-7
    found = contrast.max(axis=0) >= 6
    use = np.ones(found.shape, bool)
    use[:4] = use[-4:] = False
    if mask is not None:
        xy = np.rint(coords[10]).astype(int)
        xy[:, 0] = xy[:, 0].clip(0, mask.shape[1]-1)
        xy[:, 1] = xy[:, 1].clip(0, mask.shape[0]-1)
        use &= mask[xy[:, 1], xy[:, 0]]
    if use.sum() < 8:
        return {}, dict(unscored='fewer than eight editable line samples')
    good = offset[use & found]
    score = dict(line_missing=1-float((use & found).sum()/use.sum()),
                 line_alignment=float(np.percentile(abs(good), 90)) if len(good) else 8.,
                 line_straight=float(np.percentile(abs(good-np.median(good)), 90)) if len(good) else 8.)
    if spacing_error is not None:
        score['line_spacing'] = float(abs(spacing_error))
    return score, dict(samples=int(use.sum()), detected=int(len(good)))


def failures(scores):
    return [key for key, value in scores.items() if value > LIMITS[key]]


def improves(before, after, epsilon=.015):
    """Do not trade one failing check for another. Scores already under their gate may vary."""
    if before.keys() != after.keys() or not before:
        return False
    excess = lambda key, value: max(0., value / LIMITS[key] - 1.)
    deltas = [excess(key, before[key]) - excess(key, after[key]) for key in before]
    return min(deltas) >= -1e-7 and max(deltas) >= epsilon
