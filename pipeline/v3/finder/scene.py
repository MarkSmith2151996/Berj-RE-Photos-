"""Photometric context of one original/final pair: log luminance, detail bands, sky, lights.

Everything here is computed from the two images alone. Nothing reads the pipeline's masks.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

from .common import blur, dilate, erode, hsv, log_lum, odd, unit, upx


@dataclass
class Pair:
    """One image compared with the original. ``F`` may be the final or any stage image."""
    O: np.ndarray            # original, uint8 BGR
    F: np.ndarray            # compared image, registered to O, uint8 BGR
    valid: np.ndarray        # bool: pixels the registered image actually covers
    s: dict                  # settings
    u: float = 0.0
    LO: np.ndarray = None
    LF: np.ndarray = None
    cache: dict = field(default_factory=dict)

    def __post_init__(self):
        self.u = unit(self.O.shape)
        self.LO = log_lum(self.O, self.s['log_floor'])
        self.LF = log_lum(self.F, self.s['log_floor'])

    # ---------------------------------------------------------------- bands
    def band(self, which: str, name: str) -> np.ndarray:
        """Band-pass of log luminance: micro (0.4-0.8 u), fine (0.8-2 u) or medium (2-5 u)."""
        key = f'band:{which}:{name}'
        if key not in self.cache:
            L = self.LO if which == 'O' else self.LF
            lo, hi = dict(micro=(0.4, 0.8), fine=(0.8, 2.0), medium=(2.0, 5.0))[name]
            self.cache[key] = blur(L, lo * self.u) - blur(L, hi * self.u)
        return self.cache[key]

    def energy(self, which: str, name: str) -> np.ndarray:
        key = f'energy:{which}:{name}'
        if key not in self.cache:
            b = self.band(which, name)
            self.cache[key] = blur(b * b, 3.0 * self.u)
        return self.cache[key]

    # ---------------------------------------------------------------- masks
    def border(self) -> np.ndarray:
        """A margin along the frame edge (8 units), where resampling and alignment leave edges."""
        if 'border' not in self.cache:
            m = np.zeros(self.LO.shape, bool)
            k = upx(8, self.u)
            m[:k] = m[-k:] = True
            m[:, :k] = m[:, -k:] = True
            self.cache['border'] = m
        return self.cache['border']

    def blind(self) -> np.ndarray:
        """Where the original holds no detail: blown-out glare or black."""
        if 'blind' not in self.cache:
            mx = self.O.max(axis=2)
            b = (mx >= self.s['blind_bright']) | (mx <= self.s['blind_dark'])
            self.cache['blind'] = dilate(b, upx(1.5, self.u)) | ~self.valid
        return self.cache['blind']

    def sky(self) -> np.ndarray:
        """Sky of the compared image: in each column, everything above the first solid run of
        non-sky pixels (blue, or white / light grey cloud). A pole or lamp head ends its column's
        sky where it starts, so structures against the sky stay outside; one-pixel wires do not.

        Used to keep clouds out of the texture and invented-edge checks; structures the original
        shows against the sky are still checked (see ``structure.thin``)."""
        if 'sky' not in self.cache:
            h_, s, v = hsv(self.F)
            skyish = (((h_ >= 170) & (h_ <= 260) & (s > 0.08) & (v > 0.35)) | ((s < 0.20) & (v > 0.55))) & self.valid
            k = upx(3, self.u, 2)
            non = (~skyish).astype(np.int32)
            c = np.vstack([np.zeros((1, non.shape[1]), np.int32), np.cumsum(non, axis=0)])
            H = non.shape[0]
            win = c[k:H + 1] - c[:H + 1 - k]           # non-sky count in rows [i, i+k)
            solid = win >= k
            first = np.where(solid.any(axis=0), solid.argmax(axis=0), H)
            first[~skyish[0]] = 0
            rows = np.arange(H)[:, None]
            sky = rows < first[None, :]
            sky = cv.morphologyEx(sky.astype(np.uint8), cv.MORPH_OPEN, np.ones((1, 3), np.uint8)) > 0
            self.cache['sky'] = sky
        return self.cache['sky']

    def lights(self) -> np.ndarray:
        """Lit sources of the original (lamps, lit signs, lit glass): near white and much
        brighter than their surroundings, below the sky."""
        if 'lights' not in self.cache:
            L = self.LO
            local = L - blur(L, 12 * self.u)
            v = self.O.max(axis=2)
            self.cache['lights'] = (local > np.log(2.0)) & (v > 230) & ~dilate(self.sky(), upx(2, self.u))
        return self.cache['lights']

    def lamps(self) -> list[dict]:
        """Isolated small lights of the original: lamps, not letters or lit windows."""
        if 'lamps' not in self.cache:
            u = self.u
            lit = self.lights()
            marks = ((self.LO - blur(self.LO, 12 * u)) > np.log(1.5)) & (self.O.max(axis=2) > 150)
            n, lab, stats, cent = cv.connectedComponentsWithStats(lit.astype(np.uint8), connectivity=8)
            comps = [(i, stats[i]) for i in range(1, n) if stats[i][4] >= max(3, u * u)]
            out = []
            for i, (x, y, w, h, a) in comps:
                if max(w, h) > 25 * u:
                    continue
                cx, cy = x + w / 2, y + h / 2
                size = max(w, h)
                crowd = sum(1 for j, (x2, y2, w2, h2, a2) in comps if j != i and
                            abs(x2 + w2 / 2 - cx) < 3 * size + 6 * u and abs(y2 + h2 / 2 - cy) < 3 * size + 6 * u)
                if crowd:
                    continue
                # a lamp stands alone: no other raised bright marks around it (the brightest
                # letter of a lit sign passes the test above, its dimmer neighbours fail this one)
                r = int(3 * size + 6 * u)
                X0, Y0 = max(0, int(cx) - r), max(0, int(cy) - r)
                X1, Y1 = min(lit.shape[1], int(cx) + r), min(lit.shape[0], int(cy) + r)
                own = np.zeros((Y1 - Y0, X1 - X0), bool)
                g = int(2 * u) + 1
                own[max(0, y - Y0 - g):y + h - Y0 + g, max(0, x - X0 - g):x + w - X0 + g] = True
                ring_marks = marks[Y0:Y1, X0:X1] & ~own
                if ring_marks.sum() > 0.04 * (~own).sum():
                    continue
                out.append(dict(label=i, box=[int(x), int(y), int(x + w), int(y + h)], area=int(a)))
            self.cache['lamps'] = out
            self.cache['light_labels'] = lab
        return self.cache['lamps']

    def lamp_zone(self) -> np.ndarray:
        """Around each isolated lamp (its head, arm and the top of its pole): lit, but thin
        structures there are still checked, because that is where lamp heads and poles get lost."""
        if 'lamp_zone' not in self.cache:
            m = np.zeros(self.LO.shape, bool)
            for lm in self.lamps():
                x0, y0, x1, y1 = lm['box']
                size = max(x1 - x0, y1 - y0)
                g = int(2 * size + 10 * self.u)
                m[max(0, y0 - g):y1 + g, max(0, x0 - g):x1 + g] = True
            self.cache['lamp_zone'] = m
        return self.cache['lamp_zone']

    def lit_areas(self) -> np.ndarray:
        """Wider areas the original's lights brighten (lit glass, glowing walls): stricter checks."""
        if 'lit_areas' not in self.cache:
            lit = dilate(self.lights(), upx(6, self.u))
            v = self.O.max(axis=2).astype(np.float32)
            warm = (self.O[..., 2].astype(np.int16) - self.O[..., 0].astype(np.int16)) > 25
            bright = blur(v, 4 * self.u) > np.percentile(v, 92)
            raised = (self.LO - blur(self.LO, 12 * self.u)) > np.log(1.3)
            self.cache['lit_areas'] = dilate(lit | (bright & (warm | raised)), upx(6, self.u)) & ~self.sky()
        return self.cache['lit_areas']

    def paint(self, which: str) -> np.ndarray:
        """Flat paint on the ground (lines, arrows, hatching, symbols): white, yellow or blue
        marks clearly brighter than the grey ground around them. The pipeline wipes and redraws
        ground paint on purpose, so the finder leaves it out of the loss and invention checks."""
        key = f'paint:{which}'
        if key not in self.cache:
            u = self.u
            im = self.O if which == 'O' else self.F
            L = self.LO if which == 'O' else self.LF
            h_, s, v = hsv(im)
            ground = cv.medianBlur(np.clip((L + 6) * 30, 0, 255).astype(np.uint8), odd(9 * u)).astype(np.float32) / 30 - 6
            lift = L - ground
            yellow = (h_ >= 22) & (h_ <= 75) & (s >= 0.20) & (lift > 0.10)
            blue = (h_ >= 180) & (h_ <= 255) & (s >= 0.15) & (lift > 0.05)
            white = (s < 0.30) & (lift > 0.25)
            cand = (yellow | blue | white) & ~self.sky()
            # on the ground: grey surroundings, or open pavement in the final (a dusk original's
            # ground is warm, but the final shows the same place as plain grey pavement)
            grey = blur((s < 0.22).astype(np.float32), 6 * u) > 0.55
            open_ground = blur(self.pavement('F').astype(np.float32), 6 * u) > 0.4
            cand &= grey | open_ground
            n, lab = cv.connectedComponents(cand.astype(np.uint8), connectivity=8)
            dist = cv.distanceTransform(cand.astype(np.uint8), cv.DIST_L2, 3)
            from scipy import ndimage
            idx = np.arange(1, n)
            radius = np.zeros(n, np.float32)
            on_grey = np.zeros(n, np.float32)
            elong = np.zeros(n, np.float32)
            if n > 1:
                radius[1:] = ndimage.maximum(dist, lab, index=idx)
                on_grey[1:] = ndimage.mean(grey.astype(np.float32), lab, index=idx)
                yy, xx = np.nonzero(lab)
                ll = lab[yy, xx]
                cnt = np.bincount(ll, minlength=n).astype(np.float64) + 1e-9
                mx, my = np.bincount(ll, xx, n) / cnt, np.bincount(ll, yy, n) / cnt
                sxx = np.bincount(ll, xx * xx, n) / cnt - mx * mx
                syy = np.bincount(ll, yy * yy, n) / cnt - my * my
                sxy = np.bincount(ll, xx * yy, n) / cnt - mx * my
                tr, det = sxx + syy, sxx * syy - sxy * sxy
                disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
                elong = np.sqrt((tr / 2 + disc + 1e-6) / (np.maximum(tr / 2 - disc, 0) + 1e-6)).astype(np.float32)
            colour = np.zeros(n, np.float32)
            shaded = np.zeros(n, np.float32)
            if n > 1:
                colour[1:] = ndimage.mean((yellow | blue).astype(np.float32), lab, index=idx)
                # paint is flat: no dark side or cast shadow right next to it (objects have one)
                dark = dilate(lift < -0.35, upx(2, u))
                shaded[1:] = ndimage.mean(dark.astype(np.float32), lab, index=idx)
            keep = (radius <= 10 * u) & (radius > 0)   # strokes and symbols, not walls or roofs
            # white marks must be line-shaped (stall lines, stop bars); compact white things on grey
            # (roof units, car highlights, lamp heads) are objects, not paint. Yellow and blue
            # symbols (arrows, accessible-parking signs painted on the ground) may be compact.
            keep &= ((elong >= 4.0) | (colour >= 0.5)) & (shaded < 0.3)
            keep[0] = False
            self.cache[key] = keep[lab]
        return self.cache[key]

    def pavement(self, which: str = 'F') -> np.ndarray:
        """Grey, low-texture ground-like surface (paint and seams are judged against it)."""
        key = f'pavement:{which}'
        if key not in self.cache:
            im = self.F if which == 'F' else self.O
            _, s, v = hsv(im)
            sm = blur(s, 3 * self.u)
            e = self.energy(which, 'medium')
            self.cache[key] = (sm < 0.16) & (e < 0.004)
        return self.cache[key]

    def step(self, which: str, xs: np.ndarray, ys: np.ndarray, nx: np.ndarray, ny: np.ndarray, d: float) -> np.ndarray:
        """Signed log-luminance step across a line at sample points (mean of 3 samples a side)."""
        L = self.LO if which == 'O' else self.LF
        h, w = L.shape
        acc_p = np.zeros(len(xs), np.float32)
        acc_n = np.zeros(len(xs), np.float32)
        for k in (0.6, 1.0, 1.5):
            dd = d * k
            for sign, acc in ((1, acc_p), (-1, acc_n)):
                px = np.clip(np.rint(xs + sign * dd * nx).astype(int), 0, w - 1)
                py = np.clip(np.rint(ys + sign * dd * ny).astype(int), 0, h - 1)
                acc += L[py, px]
        return (acc_p - acc_n) / 3.0


def robust_ratio(num: np.ndarray, den: np.ndarray) -> float:
    """Median ratio of matched strengths; 1.0 when there is nothing to compare."""
    ok = (den > 1e-6) & np.isfinite(num)
    if ok.sum() < 20:
        return 1.0
    return float(np.median(num[ok] / den[ok]))
