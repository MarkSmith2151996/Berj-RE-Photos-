"""Paint evidence along a line.

A painted line is brighter (or yellower, or bluer) than the pavement on both of its sides. One
pixel of faded paint is lost in the pavement's grain; the same contrast added up along the whole
run of the line is not. `measure` takes an expected segment, looks for the painted line next to it
(sideways shift and a small tilt), and then reads along that line where its paint starts and stops.
Every score is in units of the photo's own bare-pavement noise, measured on random clear strips.
"""
import cv2 as cv
import numpy as np

from ..loop.site import tf

CHANNELS = ('light', 'yellow', 'blue')
FOUND, FAINT = 5., 3.2        # line score (pavement-noise sigmas) for a clear line / a faint but real one


def scales(hm, a, b):
    """Photo pixels per foot (along, across) for the ground segment a-b under the map hm."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    pa, pb = tf(hm, [a, b]); d = pb - pa; lp = np.linalg.norm(d); lf = np.linalg.norm(b - a)
    if lf < 1e-6 or lp < 1e-6 or not np.isfinite([pa, pb]).all(): return 1., 1.
    u = (b - a) / lf; mid = (a + b) / 2; side = tf(hm, [mid + [-u[1], u[0]]])[0] - tf(hm, [mid])[0]
    n = np.array([-d[1], d[0]]) / lp
    return float(lp / lf), float(max(.2, abs(side @ n)))


class Evidence:
    def __init__(self, image, vis, seed=0):
        lab = cv.cvtColor(image, cv.COLOR_BGR2LAB).astype(np.float32)
        self.h, self.w = vis.shape
        sig = max(.6, self.w / 5280 * .9)
        g = lambda a: cv.GaussianBlur(a, (0, 0), sig)
        self.ch = dict(light=g(lab[..., 0]), yellow=g(lab[..., 2]), blue=g(-lab[..., 2]))
        self.weight = vis.astype(np.float32) / 2          # 0 blocked, .5 partly, 1 clear
        self.vis = vis
        r = max(2, int(self.w * .004))
        self.open = cv.erode((vis >= 2).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
        self._cal = {}; self.seed = seed

    # ---- sampling -----------------------------------------------------------
    @staticmethod
    def grid(q0, q1, reach):
        """Pixel grid of a strip: rows are sideways offsets -reach..reach, columns run from q0 to q1."""
        q0 = np.asarray(q0, float); d = np.asarray(q1, float) - q0; n = np.linalg.norm(d)
        d = d / max(n, 1e-9); nrm = np.array([-d[1], d[0]])
        t = np.arange(max(2, int(np.ceil(n)) + 1), dtype=np.float32); o = np.arange(-reach, reach + 1, dtype=np.float32)
        x = q0[0] + t[None] * d[0] + o[:, None] * nrm[0]; y = q0[1] + t[None] * d[1] + o[:, None] * nrm[1]
        return x.astype(np.float32), y.astype(np.float32)

    def sample(self, x, y):
        ch = {c: cv.remap(a, x, y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE) for c, a in self.ch.items()}
        wt = cv.remap(self.weight, x, y, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0)
        return ch, wt

    @staticmethod
    def ridge(s, f, win):
        """Brighter than BOTH sides (f px away), after adding up along the line over `win` px. A step edge scores zero."""
        s = cv.blur(s, (win, 1))
        r = np.full_like(s, np.nan)
        r[f:-f] = np.minimum(s[f:-f] - s[2 * f:], s[f:-f] - s[:-2 * f])
        return r

    def calibration(self, f, win):
        """Bare-pavement statistics of the ridge score for one flank distance and one smoothing length."""
        key = (int(f), int(win))
        if key in self._cal: return self._cal[key]
        rng = np.random.default_rng(self.seed); ys, xs = np.nonzero(self.open)
        length = int(max(48, 6 * win)); reach = 5 + f
        raw = {c: [] for c in CHANNELS}; strips = []
        if len(xs):
            for k in rng.choice(len(xs), min(220, len(xs)), replace=False):
                a = rng.uniform(0, np.pi); d = np.array([np.cos(a), np.sin(a)]) * length / 2; c = np.array([xs[k], ys[k]], float)
                ch, wt = self.sample(*self.grid(c - d, c + d, reach))
                ok = wt[f:-f] > .9
                if ok.mean() < .6: continue
                rs = {c_: self.ridge(s, f, win)[f:-f] for c_, s in ch.items()}
                for c_ in CHANNELS: raw[c_].append(rs[c_][ok])
                strips.append((rs, ok))
        cal = dict(mu={}, sd={})
        for c_ in CHANNELS:
            v = np.concatenate(raw[c_]) if raw[c_] else np.zeros(1)
            cal['mu'][c_] = float(np.median(v)); cal['sd'][c_] = max(float(np.median(np.abs(v - np.median(v)))) * 1.4826, .15)
        zs, means = [], []
        for rs, ok in strips:
            z = np.max([(rs[c_] - cal['mu'][c_]) / cal['sd'][c_] for c_ in CHANNELS], axis=0)
            zs.append(z[ok]); full = ok.all(axis=1)
            if full.any(): means.append(z[full].mean(axis=1))
        v = np.concatenate(zs) if zs else np.zeros(1)
        cal['zmu'] = float(np.median(v)); cal['zsd'] = max(float(np.median(np.abs(v - np.median(v)))) * 1.4826, .3)
        m = (np.concatenate(means) - cal['zmu']) / cal['zsd'] if means else np.ones(1)
        cal['line_sd'] = max(float(np.median(np.abs(m - np.median(m)))) * 1.4826, .05); cal['line_len'] = length
        self._cal[key] = cal
        return cal

    def zfield(self, ch, f, win):
        """Combined score of a sampled strip in pavement-noise sigmas (best of lighter / yellower / bluer), and per channel."""
        cal = self.calibration(f, win)
        per = {c: (self.ridge(s, f, win) - cal['mu'][c]) / cal['sd'][c] for c, s in ch.items()}
        z = (np.max([per[c] for c in CHANNELS], axis=0) - cal['zmu']) / cal['zsd']
        return z, per, cal


def _runs(state, start, gap):
    """Grow from `start` over paint (1), unseen (-1) and short bare gaps (0). Returns (first, last, hidden_first, hidden_last)."""
    n = len(state); out = []
    for step in (-1, 1):
        i = start; last = start; bare = 0; hidden = False
        while 0 <= i + step < n:
            i += step; s = state[i]
            if s == 1: last = i; bare = 0; hidden = False
            elif s == -1: hidden = True; bare = 0
            else:
                bare += 1
                if bare > gap: break
                hidden = False if bare > gap // 2 else hidden
        nxt = [state[j] for j in (last + step * k for k in (1, 2, 3)) if 0 <= j < n]
        out.append((last, bool(nxt) and -1 in nxt))      # the paint runs into unseen ground: that end was not observed
    return out[0][0], out[1][0], out[0][1], out[1][1]


def measure(ev, p0, p1, *, along, across, reach_ft, ext_ft=(0., 0.), tilt_deg=3., width_ft=.33, gap_ft=2.5,
            min_clear_ft=2.5, bias=.5, want=None):
    """Find the painted line next to the expected segment p0-p1 (photo px) and read its ends.

    along / across: photo px per foot along and across the line. reach_ft: how far sideways to look.
    ext_ft: how far past each expected end the paint may be followed. Returns a dict:
      status 'found' | 'faint' | 'none' (clear view, no paint) | 'hidden' (too little clear view)
      z (line score), ends (2x2 photo px of the painted run), offset_px, hidden_start/hidden_end,
      at_limit_start/at_limit_end, clear (share of the expected run in clear view), colour scores.
    """
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float); length = float(np.linalg.norm(p1 - p0))
    out = dict(status='hidden', z=0., ends=np.array([p0, p1]), offset_px=[0., 0.], clear=0., hidden_start=True, hidden_end=True,
               at_limit_start=False, at_limit_end=False, colour={}, length_px=length)
    if length < 4 or not np.isfinite([p0, p1]).all(): return out
    d = (p1 - p0) / length
    lw = max(1.5, width_ft * across); f = int(round(max(2., lw + 1.5))); win = int(max(3, round(1.5 * along)))
    reach = int(np.clip(np.ceil(reach_ft * across), 2, 140)); e0 = int(round(ext_ft[0] * along)); e1 = int(round(ext_ft[1] * along))
    q0 = p0 - d * e0; q1 = p1 + d * e1
    wide = max(reach, 4 * f + 6)                    # rows sampled: the search reach, or enough to know the ground beside the line
    ch, wt = ev.sample(*ev.grid(q0, q1, wide + f + 2))
    z, per, cal = ev.zfield(ch, f, win)
    nt = z.shape[1]; c0 = wide + f + 2             # row of zero sideways offset
    core = np.arange(e0, min(nt, e0 + int(round(length)) + 1))
    if len(core) < 4: return out
    wcore = wt[c0 - reach:c0 + reach + 1][:, core]
    out['clear'] = float((wt[c0, core] > .75).mean())
    # candidates: sideways offset a at the first expected end, a + tilt at the other
    offs = np.arange(-reach, reach + 1)
    tmax = int(min(reach, np.ceil(np.tan(np.radians(tilt_deg)) * length))) if tilt_deg else 0
    tilts = np.unique(np.round(np.linspace(-tmax, tmax, min(2 * tmax + 1, 9))).astype(int))
    frac = (core - e0) / max(1., length)
    rows = offs[:, None, None] + tilts[None, :, None] * frac[None, None, :]         # (na, nd, nt)
    idx = np.clip(np.rint(rows).astype(int) + c0, f, z.shape[0] - f - 1)
    cols = np.broadcast_to(core[None, None, :], idx.shape)
    zz = z[idx, cols]; ww = wt[idx, cols]; ww = np.where(ww > .25, ww, 0.)
    wsum = ww.sum(axis=2); need = max(4., min_clear_ft * along)
    mean = np.where(wsum >= need, (zz * ww).sum(axis=2) / np.maximum(wsum, 1e-6), -np.inf)
    sd = cal['line_sd'] * np.sqrt(cal['line_len'] / np.maximum(wsum, 1.))
    score = mean / sd
    if not np.isfinite(score).any():
        return out
    rank = score - bias * np.abs(offs)[:, None] / max(1, reach) - .25 * np.abs(tilts)[None, :] / max(1, tmax or 1)
    if want is not None:      # a hint (photo px offset) from a reviewer or a neighbour: prefer candidates near it
        rank = rank - 1.5 * np.abs(offs - want)[:, None] / max(1, reach)
    ia, it = np.unravel_index(int(np.argmax(rank)), rank.shape)
    a, tilt = int(offs[ia]), int(tilts[it]); best = float(score[ia, it])
    # rival: another sideways position, clear of this one, that scores nearly as well
    far = np.abs(offs - a) > 2 * f + 1
    rival = float(np.max(score[far])) if far.any() and np.isfinite(score[far]).any() else -np.inf
    # the same score for every sideways position at the chosen tilt: the best must stand out from the ground beside it
    # (the search takes the best of hundreds of places, and on cracked or stained pavement some bare place always scores)
    alls = np.arange(-wide, wide + 1)
    bi = np.clip(np.rint(alls[:, None] + tilt * frac[None, :]).astype(int) + c0, f, z.shape[0] - f - 1)
    bz = z[bi, core[None, :]]; bw = wt[bi, core[None, :]]; bw = np.where(bw > .25, bw, 0.); bs = bw.sum(axis=1)
    bscore = np.where(bs >= need, (bz * bw).sum(axis=1) / np.maximum(bs, 1e-6) / (cal['line_sd'] * np.sqrt(cal['line_len'] / np.maximum(bs, 1.))), np.nan)
    side = bscore[(np.abs(alls - a) > 2 * f + 1) & np.isfinite(bscore)]
    if len(side) >= 6:
        med = float(np.median(side)); mad = max(float(np.median(np.abs(side - med))) * 1.4826, .7)
        local = (best - med) / mad
        # the best of many places is always above the middle of them: take off what picking the best of n gives by chance
        n_eff = max(1., (2 * reach + 1) / max(1, f)) * max(1., len(tilts) / 2.)
        local -= np.sqrt(2 * np.log(max(n_eff, 1.)))
    else: local = np.inf
    out.update(z=round(best, 2), local=None if not np.isfinite(local) else round(float(local), 2), offset_px=[a, a + tilt],
               rival=round(rival, 2) if np.isfinite(rival) else None,
               status='found' if best >= FOUND and local >= FOUND else 'faint' if best >= FAINT and local >= FAINT else 'none', reach_px=reach, flank_px=f)
    # profile along the chosen line, past both expected ends
    t = np.arange(nt); row = a + tilt * (t - e0) / max(1., length)
    ri = np.clip(np.rint(row).astype(int) + c0, f + 1, z.shape[0] - f - 2)
    prof = np.nanmean([z[ri + k, t] for k in (-1, 0, 1)], axis=0); seen = wt[ri, t]
    strong = prof[core][seen[core] > .25]
    if out['status'] == 'none' or not len(strong):
        out.update(hidden_start=False, hidden_end=False)
        return out
    level = float(np.percentile(strong, 70))
    on = max(1.2, .3 * level)
    state = np.where(seen <= .25, -1, np.where(prof > on, 1, 0))
    paint = np.flatnonzero((state == 1) & (t >= e0) & (t <= core[-1]))
    if not len(paint):
        out.update(status='none', hidden_start=False, hidden_end=False)
        return out
    start = int(paint[np.argmax(prof[paint])])
    first, last, hid0, hid1 = _runs(state, start, int(max(3, round(gap_ft * along))))
    # the along-line smoothing spreads the paint's end by part of its window: take that back at ends that were seen
    back = int(round(max(0., .5 - on / max(level, 1e-6)) * win)) + 1
    if last - first > 4 * back + 4:
        if not hid0 and first > 1: first += back
        if not hid1 and last < nt - 2: last -= back
    origin = q0 + np.array([-d[1], d[0]]) * 0.
    nrm = np.array([-d[1], d[0]])
    pt = lambda k: q0 + d * k + nrm * (a + tilt * (k - e0) / max(1., length))
    out.update(ends=np.array([pt(first), pt(last)]), t=[int(first - e0), int(last - e0)], hidden_start=bool(hid0), hidden_end=bool(hid1),
               at_limit_start=bool(first <= 1 and e0 > 0), at_limit_end=bool(last >= nt - 2 and e1 > 0),
               expected=np.array([pt(e0), pt(e0 + length)]), level=round(level, 2),
               run_share=round(float((state[first:last + 1] == 1).sum() / max(1, (state[first:last + 1] != -1).sum())), 3))
    sel = np.arange(first, last + 1); sel = sel[state[sel] == 1]
    if len(sel):
        out['colour'] = {c: round(float(np.nanmean(per[c][ri[sel], sel])), 2) for c in CHANNELS}
    return out


def colour_of(scores, default='white'):
    """white, yellow or blue from the per-channel line scores (lighter / yellower / bluer than the pavement beside it)."""
    if not scores: return default
    li, ye, bl = scores.get('light', 0.), scores.get('yellow', 0.), scores.get('blue', 0.)
    if bl >= 2.5 and bl > ye and bl >= .5 * li: return 'blue'
    if ye >= 2.5 and ye >= .6 * li: return 'yellow'
    if li >= 1.5 or max(ye, bl) < 2.5: return 'white' if li >= 1.5 else default
    return default
