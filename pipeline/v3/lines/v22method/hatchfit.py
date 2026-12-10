"""Stripe-grid fitting ported from the v2.2 method's own sources (RE-060 amendment 2), as general code.

What was ported, and from where:
- spec v2.2 s17.4 and Appendix A ``fit_hatch_grid``: weighted least squares of a signed paint signal
  on cos/sin of 2*pi*(n.p)/pitch with one nuisance mean per component (the components share one
  phase; their means absorb lighting, not geometry), ranked by the explained share R2; a candidate
  needs its own pixels to span at least two repeats;
- s17.4 "refine neighbourhoods of distinct optima (not simply top adjacent samples)", "test
  half/double pitch aliases", "use held-out patches to choose between aliases and competing
  hypotheses", "if many distinct optima have similar scores, record ambiguity";
- Appendix A ``support_stats``: the signal on predicted stripe centres minus the signal in the
  mid-gaps. The centres must land on paint, not on the gaps;
- ``refine_accessible_geometry_v3.py`` and ``right_accessible_refinement.py``: the signal is the
  signed B-R residual, (B-R) minus its Gaussian local mean. Each station of the row (a line along
  its stall lines) has its median removed. Pixels outside the pavement's own range do not count as
  hatch evidence (the scripts used a red-channel window). Here the dark side is the exposure mask's
  large solid blobs. The bright side is a measured cut on bright, colour-neutral pixels: white
  strokes and glare;
- ``parking_inspection_tools.py`` / Appendix A ``evidence_channels``: signed local residual channels.

Sizes are given in feet or as shares of the pitch, so nothing here depends on one photo or lot.
"""
import cv2 as cv
import numpy as np

MIN_CYCLES = 2.          # Appendix A: a candidate's pixels must span at least two repeats
TOP_OPTIMA = 4           # distinct (angle, pitch) optima refined and compared on held-out halves
ALIAS_AMBIGUOUS = .8     # a half/double pitch scoring this share of the best is reported as ambiguous
HELD_OUT_PHASE = .25     # the two held-out halves must agree on phase within this share of a pitch
RESID_PITCH_SHARE = .5   # B-R residual background sigma, as a share of the expected pitch. The scripts'
                         # ratio (about a quarter) cuts a sharp stripe's fundamental by a third, so
                         # its second harmonic wins; half a pitch keeps the fundamental (>95%) and
                         # still removes shading slower than a few pitches
FUNDAMENTAL = .25        # a double pitch explaining this share of the best is the true repeat (a
                         # periodic signal has no energy at twice its period): narrow stripes' harmonic
MAX_POINTS = 8000        # pixels used per fit (evenly thinned beyond this)
BRIGHT_MAD = 3.          # bright side of the pavement range: brighter than median + this many MADs ...
NEUTRAL_MAD = 1.         # ... and no bluer than median + this many MADs of B-(R+G)/2 (white, glare)


def robust(v):
    """(median, 1.4826 * MAD) of the finite values."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return 0., 1e-6
    med = float(np.median(v))
    return med, float(np.median(np.abs(v - med))) * 1.4826 + 1e-6


def br_local(bgr, sigma_px):
    """Signed B-R residual: (B-R) minus its Gaussian local mean (positive on blue paint)."""
    b, r = bgr[..., 0].astype(np.float32), bgr[..., 2].astype(np.float32)
    d = b - r
    return d - cv.GaussianBlur(d, (0, 0), max(.5, float(sigma_px)))


def bright_neutral(bgr, mask=None):
    """Pixels outside the pavement's bright side: brighter than its range and colour-neutral (white
    strokes, symbols, glare). Blue paint is bluer than the pavement and stays in."""
    lum = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY).astype(np.float32)
    b, g, r = [bgr[..., i].astype(np.float32) for i in range(3)]
    be = b - (r + g) / 2.
    sel = mask if mask is not None and mask.any() else np.ones(lum.shape, bool)
    lm, ld = robust(lum[sel]); bm, bd = robust(be[sel])
    return (lum > lm + BRIGHT_MAD * ld) & (be < bm + NEUTRAL_MAD * bd)


def station_center(z, s, step):
    """Remove each station's median (stations = bins of `s`, the row coordinate along the row)."""
    z = np.asarray(z, float).copy()
    if not len(z):
        return z
    k = np.floor((np.asarray(s, float) - np.min(s)) / max(step, 1e-6)).astype(int)
    order = np.argsort(k, kind='stable')
    ks = k[order]
    cuts = np.flatnonzero(np.diff(ks)) + 1
    for idx in np.split(order, cuts):
        z[idx] -= np.median(z[idx])
    return z


def _labels(groups, n):
    if groups is None or n == 0:
        return np.zeros(n, int), 1
    _, lab = np.unique(np.asarray(groups).reshape(-1), return_inverse=True)
    return lab, int(lab.max()) + 1


def _center(M, lab, K, w):
    """Subtract each group's weighted mean from every column of M (N x m)."""
    sw = np.bincount(lab, weights=w, minlength=K) + 1e-12
    out = M.copy()
    for k in range(K):
        sel = lab == k
        if sel.any():
            out[sel] -= (w[sel, None] * M[sel]).sum(0) / sw[k]
    return out


def _lsq(t, z, lab, K, w, pitches):
    """R2, a, b, phase for every pitch at one angle (t = n.p; z already centred per group).

    The group-centred normal equations come from complex sums: with E = exp(i u),
    sum w cos^2 = (W + Re sum w E^2) / 2, sum w sin^2 = (W - Re sum w E^2) / 2,
    sum w cos sin = Im sum w E^2 / 2, minus each group's (sum w E)^2 / sum w; z being centred per
    group, sum w cos~ z = Re sum w z E."""
    pitches = np.asarray(pitches, float)
    E = np.exp((2j * np.pi) * np.outer(t, 1. / pitches).astype(np.float32))
    W = float(w.sum())
    w32 = w.astype(np.float32)
    SE2 = (w32 @ (E * E)).astype(complex)
    Gw = np.zeros((len(t), K), np.float32); Gw[np.arange(len(t)), lab] = w32
    SEk = (Gw.T @ E).astype(complex)
    swk = Gw.sum(0)[:, None] + 1e-12
    Scc = (W + SE2.real) / 2. - (SEk.real ** 2 / swk).sum(0)
    Sss = (W - SE2.real) / 2. - (SEk.imag ** 2 / swk).sum(0)
    Scs = SE2.imag / 2. - (SEk.real * SEk.imag / swk).sum(0)
    Z = ((w * z).astype(np.float32) @ E).astype(complex)
    Scz, Ssz = Z.real, Z.imag
    det = Scc * Sss - Scs ** 2
    ok = det > 1e-9 * np.maximum(Scc * Sss, 1e-12)
    a = np.where(ok, (Sss * Scz - Scs * Ssz) / np.where(ok, det, 1.), 0.)
    b = np.where(ok, (Scc * Ssz - Scs * Scz) / np.where(ok, det, 1.), 0.)
    total = float((w * z * z).sum()) + 1e-12
    r2 = np.clip((a * Scz + b * Ssz) / total, 0., 1.)
    span = float(np.ptp(t)) if len(t) else 0.
    r2 = np.where(ok & (span >= MIN_CYCLES * pitches), r2, -1.)
    phase = (np.arctan2(b, a) * pitches / (2 * np.pi)) % pitches
    return r2, a, b, phase


class Samples:
    """Pixels (overhead coordinates), their signal and component labels, ready for fitting."""

    def __init__(self, points, signal, groups=None, weights=None, split=None):
        P = np.asarray(points, float).reshape(-1, 2)
        z = np.asarray(signal, float).reshape(-1)
        w = np.ones(len(z)) if weights is None else np.asarray(weights, float).reshape(-1)
        g = np.zeros(len(z), int) if groups is None else np.asarray(groups).reshape(-1)
        sp = None if split is None else np.asarray(split, float).reshape(-1)
        ok = np.isfinite(P).all(1) & np.isfinite(z) & np.isfinite(w) & (w > 0)
        if ok.sum() > MAX_POINTS:
            keep = np.flatnonzero(ok)[np.linspace(0, ok.sum() - 1, MAX_POINTS).astype(int)]
            ok = np.zeros(len(z), bool); ok[keep] = True
        self.P, self.z, self.w, self.g = P[ok], z[ok], w[ok], g[ok]
        self.split = None if sp is None else sp[ok]
        self.lab, self.K = _labels(self.g, len(self.z))
        zc = _center(self.z[:, None], self.lab, self.K, self.w)[:, 0]
        self.zc = zc
        self.total = float((self.w * zc * zc).sum())

    def __len__(self):
        return len(self.z)

    def subset(self, sel):
        s = Samples.__new__(Samples)
        s.P, s.z, s.w, s.g = self.P[sel], self.z[sel], self.w[sel], self.g[sel]
        s.split = None if self.split is None else self.split[sel]
        s.lab, s.K = _labels(s.g, len(s.z))
        s.zc = _center(s.z[:, None], s.lab, s.K, s.w)[:, 0]
        s.total = float((s.w * s.zc * s.zc).sum())
        return s

    def proj(self, angle_deg):
        t = np.radians(angle_deg)
        return self.P @ np.array([-np.sin(t), np.cos(t)])

    def fit_at(self, angle_deg, pitch_px):
        """(r2, phase, amplitude) of the shared-phase LSQ fit at one angle and pitch."""
        if len(self) < 12 or self.total <= 1e-12:
            return -1., 0., 0.
        r2, a, b, ph = _lsq(self.proj(angle_deg), self.zc, self.lab, self.K, self.w, [pitch_px])
        return float(r2[0]), float(ph[0]), float(np.hypot(a[0], b[0]))

    def predict_r2(self, angle_deg, pitch_px, a, b):
        """Held-out R2 of fixed coefficients (a, b) on these pixels (own nuisance means)."""
        if len(self) < 12 or self.total <= 1e-12:
            return -1.
        u = 2 * np.pi * self.proj(angle_deg) / pitch_px
        C = _center(np.c_[np.cos(u), np.sin(u)], self.lab, self.K, self.w)
        res = self.zc - C @ np.array([a, b])
        return float(1. - (self.w * res * res).sum() / self.total)

    def coefs(self, angle_deg, pitch_px):
        r2, a, b, ph = _lsq(self.proj(angle_deg), self.zc, self.lab, self.K, self.w, [pitch_px])
        return float(a[0]), float(b[0]), float(ph[0]), float(r2[0])


def surface(S, angles, pitches):
    """R2 over the (angle, pitch) search grid (rows = angles)."""
    R = np.full((len(angles), len(pitches)), -1.)
    if len(S) < 12 or S.total <= 1e-12:
        return R
    for i, a in enumerate(angles):
        R[i] = _lsq(S.proj(a), S.zc, S.lab, S.K, S.w, pitches)[0]
    return R


def distinct_optima(R, top=TOP_OPTIMA):
    """Indices of the strongest local maxima of the R2 surface (8-neighbourhood, angle rows wrap)."""
    out = []
    na, nl = R.shape
    for i in range(na):
        for j in range(nl):
            v = R[i, j]
            if v <= 0:
                continue
            nb = [R[(i + di) % na, j + dj] for di in (-1, 0, 1) for dj in (-1, 0, 1)
                  if (di or dj) and 0 <= j + dj < nl and (na > 2 or di == 0)]
            if all(v >= x for x in nb):
                out.append((v, i, j))
    out.sort(reverse=True)
    return [(i, j) for _, i, j in out[:top]]


def held_out(S, angle, pitch, half_width=None):
    """Fit on one set of patches, score on the other: the patches are alternate strips along the
    row (S.split, the row coordinate), two pitches wide, so both sets sample every part.

    Returns dict(r2 = mean cross-predicted R2, phase_agree = phase difference of the two sets'
    own fits as a share of the pitch, halves = pixel counts) and, with `half_width`, contrast =
    the mean stripe-centre minus mid-gap signal (support_stats, robust-sd units) of each set at the
    stripe centres the OTHER set predicts: support measured on pixels the fit never saw."""
    none = dict(r2=None, phase_agree=None, contrast=None)
    if S.split is None or len(S) < 40:
        return dict(none, halves=[len(S), 0])
    odd = (np.floor((S.split - S.split.min()) / (2. * pitch)).astype(int) % 2) == 1
    A, B = S.subset(~odd), S.subset(odd)
    if len(A) < 20 or len(B) < 20:
        return dict(none, halves=[len(A), len(B)])
    aa, ab, pa, _ = A.coefs(angle, pitch)
    ba, bb, pb, _ = B.coefs(angle, pitch)
    cross = (B.predict_r2(angle, pitch, aa, ab) + A.predict_r2(angle, pitch, ba, bb)) / 2.
    d = abs(((pa - pb) + pitch / 2.) % pitch - pitch / 2.) / pitch
    out = dict(r2=float(cross), phase_agree=float(d), contrast=None, halves=[len(A), len(B)])
    if half_width is not None:
        cs = [support_stats(T, dict(angle_deg=angle, pitch_px=pitch, phase_px=ph), half_width)['contrast']
              for T, ph in ((B, pa), (A, pb))]
        if all(c is not None for c in cs):
            out['contrast'] = float(np.mean(cs))
    return out


def support_stats(S, grid, half_width):
    """Signal on predicted stripe centres minus mid-gaps (Appendix A), in units of its own spread."""
    lam = grid['pitch_px']
    hw = min(float(half_width), lam / 4. - 1e-6)
    d = S.proj(grid['angle_deg']) - grid['phase_px']
    d = np.abs((d + lam / 2.) % lam - lam / 2.)
    on, off = d <= hw, d >= lam / 2. - hw
    if not on.any() or not off.any():
        return dict(contrast=None, on=int(on.sum()), gap=int(off.sum()))
    _, sd = robust(S.zc)
    c = float(np.average(S.zc[on], weights=S.w[on]) - np.average(S.zc[off], weights=S.w[off]))
    return dict(contrast=round(c / sd, 3), on=int(on.sum()), gap=int(off.sum()))


def background(S, angle, pitches, along=None, min_across=0.):
    """Best R2 at directions 45-135 deg away from `angle` (the same pixels' own repeat elsewhere)."""
    from .geom import angle_diff
    far = [a % 180. for a in np.arange(angle + 45., angle + 136., 5.)]
    pitches = np.asarray(pitches, float)
    if len(pitches) > 18:
        pitches = np.geomspace(pitches.min(), pitches.max(), 18)
    if along is not None:
        far = [a for a in far if angle_diff(a, along) >= min_across]
    if not far:
        return 0.
    return float(max(0., surface(S, far, pitches).max()))


def search(S, angles, pitches, along=None, min_across=0., half_width=1., refine=True):
    """Coarse-to-fine shared-grid search (spec s17.4): R2 surface, distinct optima refined, aliases
    tested, the optimum with the best held-out R2 kept. Returns the best candidate dict or None."""
    from .geom import angle_diff
    angles = [float(a) % 180. for a in angles]
    pitches = np.asarray(sorted(pitches), float)
    if len(S) < 12 or S.total <= 1e-12 or not angles or not len(pitches):
        return None
    R = surface(S, angles, pitches)
    opts = distinct_optima(R)
    if not opts:
        return None
    da = float(np.median(np.diff(sorted(angles)))) if len(angles) > 1 else 1.
    dl = float(pitches[1] / pitches[0]) if len(pitches) > 1 else 1.02
    cands = []
    for i, j in opts:
        a0, l0 = angles[i], float(pitches[j])
        if refine:
            ra = [x % 180. for x in np.arange(a0 - da, a0 + da + 1e-9, da / 6.)
                  if along is None or angle_diff(x, along) >= min_across] or [a0]
            rl = l0 * np.linspace(1 / dl, dl, 13)
            Rr = surface(S, ra, rl)
            ii, jj = np.unravel_index(int(np.argmax(Rr)), Rr.shape)
            a0, l0 = ra[ii], float(rl[jj])
        r2, ph, amp = S.fit_at(a0, l0)
        if r2 <= 0:
            continue
        ho = held_out(S, a0, l0)
        cands.append(dict(angle_deg=float(a0 % 180.), pitch_px=float(l0), phase_px=float(ph), r2=float(r2),
                          amplitude=float(amp), cycles=float(np.ptp(S.proj(a0)) / l0), heldout_r2=ho['r2'],
                          phase_agree=ho['phase_agree']))
    if not cands:
        return None
    # a narrow stripe's harmonic can outscore its own repeat: a double pitch with real energy is the
    # repeat (s17.4 'test half/double pitch aliases')
    for c in cands:
        while True:
            r2d, phd, ampd = S.fit_at(c['angle_deg'], 2. * c['pitch_px'])
            if r2d < FUNDAMENTAL * c['r2'] or 2. * c['pitch_px'] > pitches.max() * 1.05:
                break
            ho = held_out(S, c['angle_deg'], 2. * c['pitch_px'])
            c.update(pitch_px=2. * c['pitch_px'], phase_px=phd, r2=r2d, amplitude=ampd, heldout_r2=ho['r2'],
                     phase_agree=ho['phase_agree'], cycles=float(np.ptp(S.proj(c['angle_deg'])) / (2. * c['pitch_px'])),
                     doubled=c.get('doubled', 0) + 1)
    # held-out evidence chooses between distinct optima; the training R2 breaks ties
    best = max(cands, key=lambda c: ((c['heldout_r2'] if c['heldout_r2'] is not None else c['r2']), c['r2']))
    alias = {}
    for name, f in (('half', .5), ('double', 2.)):
        r2a = S.fit_at(best['angle_deg'], best['pitch_px'] * f)[0]
        alias[name] = round(r2a / best['r2'], 3) if best['r2'] > 0 and r2a > 0 else 0.
    best['aliases'] = alias
    others = [c for c in cands if c is not best and (angle_diff(c['angle_deg'], best['angle_deg']) > 3
                                                     or abs(c['pitch_px'] / best['pitch_px'] - 1) > .1)]
    runner = max((c['r2'] for c in others), default=0.)
    best['runner_up_r2'] = float(runner)
    best['ambiguous'] = bool(max(alias.values()) >= ALIAS_AMBIGUOUS or runner >= ALIAS_AMBIGUOUS * best['r2'])
    best['support'] = support_stats(S, best, half_width)
    best['heldout_contrast'] = held_out(S, best['angle_deg'], best['pitch_px'], half_width)['contrast']
    best['background_r2'] = background(S, best['angle_deg'], pitches, along, min_across)
    best['strength'] = float(best['r2'] / max(best['background_r2'], 1e-6))
    best['pixels'] = int(len(S))
    return best


def rating(c, min_strength):
    """The method's own checks on one fit: (passes, value, reasons). value = held-out stripe/gap
    contrast (s17 support: stripe centres against mid-gaps, on patches the fit did not use, in
    units of the signal's own robust spread), comparable across sources and channels; R2 is not
    used as a confidence (s17.4)."""
    if c is None:
        return False, 0., ['no feasible fit']
    why = []
    if c['cycles'] < MIN_CYCLES:
        why.append(f"spans {c['cycles']:.1f} repeats")
    sup = (c.get('support') or {}).get('contrast')
    if sup is None or sup <= 0:
        why.append('predicted stripe centres do not land on paint')
    if c.get('phase_agree') is None or c['phase_agree'] > HELD_OUT_PHASE:
        why.append('held-out halves disagree on phase' if c.get('phase_agree') is not None else 'too few pixels for held-out halves')
    if c.get('heldout_r2') is None or c['heldout_r2'] <= 0:
        why.append('no held-out repeat')
    hc = c.get('heldout_contrast')
    if hc is None or hc <= 0:
        why.append('held-out stripe centres do not land on paint')
    if c['strength'] < min_strength:
        why.append(f"not {min_strength:g}x stronger than the same pixels' repeat at other directions")
    value = max(0., hc or 0.)
    return not why, value, why


def coherence(points, weights, grid):
    """|sum w e^{i phi}| / sum |w| of centred weights at the grid's angle and pitch (0..1): the
    measure the checks were calibrated on."""
    P = np.asarray(points, float).reshape(-1, 2)
    w = np.asarray(weights, float).reshape(-1)
    if len(P) < 10:
        return 0.
    w = w - w.mean()
    t = np.radians(grid['angle_deg'])
    z = (w * np.exp(2j * np.pi * (P @ np.array([-np.sin(t), np.cos(t)])) / grid['pitch_px'])).sum()
    return float(abs(z) / (np.abs(w).sum() + 1e-9))
