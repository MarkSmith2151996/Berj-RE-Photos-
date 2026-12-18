"""Paint visibility for the natural renderer (RE-090): the `visibility` switch and the render presets.

With the switch on, the renderer:

1. paints every physical line once (`once`): marks the magnet audit calls doubled lines (same kind and direction,
   within `same_ft`, the shorter one at least `aerial_overlap` covered -- `magnet.review.duplicate_locations` with the
   magnet's own settings) are merged: the longer mark is kept and the shorter one keeps only the parts that are not on
   it. Without the switch, same-colour marks are already merged into one coverage sheet before compositing (the sheet
   is a union, so a doubled line is never darker), but each doubled mark still widens or doubles the line it sits on,
   and an overlap of two colours is composited twice;
2. keeps every line at least as wide in the photo as the photo's own blur (`ground_widths`, `min_width_px`): the
   minimum photo width at a distance is `width_scale` x the FWHM (2.355 sigma) of the step-edge blur measured on the
   picture the paint goes onto in that distance band -- a line narrower than the blur only gets fainter, not
   thinner. The camera map turns it into ground feet: the photo width of a ground strip is w * |det J| / |J t| (J the
   camera map's Jacobian, t the line direction), so the ground width stays 4 in wherever 4 in is already that wide,
   and grows only where perspective would make it thinner, for a line seen end-on as for one seen across;
3. softens the paint to the photo's own edge softness at the same distance (`edge_softness`, `soften`): the blur of
   step edges is measured by distance band on the picture the paint goes onto and on the paint itself, and the paint
   gets only the missing blur, so it is never sharper than the ground and objects around it;
4. compensates contrast by distance from measured paint-to-pavement contrast (`contrast_samples`, `compensation`):
   along the marks, the real paint's contrast in the raw photo and the render's paint contrast are measured by
   distance band, each relative to its nearest measured band; where the render falls off faster with distance than
   the real paint does, its contrast is lifted by the ratio. The preset's `boost` is added on top everywhere;
5. keeps the pavement's texture: the paint is shaded by the slab's light and fine texture (`paint.light_maps`) and dark
   cracks show through it, as before; the contrast lift scales that shading, so cracks and surface variation stay.

Every rule is the same for every kind of mark (stall lines, dividers, zone edges, stripes, arrows, symbols); nothing
here names a site.
"""
from dataclasses import asdict, dataclass, replace

import cv2 as cv
import numpy as np

from .marks import WIDTH_IN


@dataclass(frozen=True)
class Look:
    """One render look. `visibility=False` is the RE-087 renderer exactly (worn = wear, fresh = `--flat`)."""
    name: str
    wear: bool
    visibility: bool = True
    width_scale: float = 1.     # minimum photo width = this x the photo's measured blur FWHM at that distance
    boost: float = 0.           # extra contrast lift on top of the measured distance compensation (preset taste)
    compensate: bool = True     # contrast compensation by distance band from measured paint-to-pavement contrast
    max_lift: float = 2.        # the distance compensation never multiplies contrast by more than this
    opacity: float = .92        # paint opacity (paint.OPACITY in RE-087)
    soften: bool = True         # camera-matched edge softness
    once: bool = True           # each physical line painted once

    def meta(self):
        return asdict(self)


# Measured per photo: minimum width (blur FWHM x camera scale), softness, distance compensation. Chosen, not
# measured (set on Fraser, unverified elsewhere): the presets' boost, enhanced's width_scale and opacity, max_lift.
PRESETS = {
    'worn': Look('worn', wear=True),
    'fresh': Look('fresh', wear=False, boost=.06),
    'enhanced': Look('enhanced', wear=False, width_scale=1.25, boost=.2, opacity=.96),
}
DEFAULT = 'fresh'


def look(preset=DEFAULT, visibility=True):
    """The preset's look; with visibility off, the RE-087 renderer (worn: wear on; fresh: flat). `enhanced` is only
    defined with visibility on."""
    if preset not in PRESETS:
        raise ValueError(f'unknown preset {preset!r}; one of {tuple(PRESETS)}')
    if visibility:
        return PRESETS[preset]
    if preset == 'enhanced':
        raise ValueError('the enhanced preset is a visibility preset; it needs visibility on')
    return Look(preset, wear=PRESETS[preset].wear, visibility=False, width_scale=0., boost=0., compensate=False,
                soften=False, once=False)


# ---------------------------------------------------------------------------------------------- 1. each line once

def _kind(e):
    """The magnet kind of a renderer mark (renderer `type` stall/divider/zone_edge/stripe/arrow/symbol/other)."""
    t = e.get('type') or e['kind']
    return 'stall_line' if t in ('stall', 'line') else t


def _length(p):
    p = np.asarray(p, float)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.


def duplicates(marks, settings=None):
    """Doubled lines as the magnet audit counts them: [(id_a, id_b)], one entry per pair."""
    from ..magnet.align import Settings
    from ..magnet.review import duplicate_locations
    s = settings or Settings()
    lines = [dict(id=e['id'], kind=_kind(e), pts=e['pts']) for e in marks
             if e['kind'] in ('line', 'stripe', 'outline', 'fill') and len(e.get('pts') or []) > 1 and _length(e['pts']) > 0]
    return [(a, b) for a, b, _ in duplicate_locations(lines, s)]


def once(marks, settings=None, keep_ft=1.):
    """Paint each physical line once. Longest first, a mark keeps only the parts that are not on an already kept mark
    of the same kind (same direction within `same_deg`, within `same_ft`, the audit's rule); remaining runs shorter
    than `keep_ft` are dropped. A mark that loses nothing is returned unchanged. Returns (marks, ledger)."""
    from scipy.spatial import cKDTree
    from ..magnet.align import Settings
    from ..magnet.merge import dens, direction_match
    s = settings or Settings()
    pairs = duplicates(marks, s)
    if not pairs:
        return list(marks), dict(pairs=[], merged=[])
    involved = {i for p in pairs for i in p}
    by_id = {e['id']: e for e in marks}
    order = sorted(involved, key=lambda i: (-_length(by_id[i]['pts']), i))
    kept, out_parts, ledger = {}, {}, []      # kept: id -> (samples, directions) of what is painted of it

    def samples(p):
        q = dens(np.asarray(p, float), s.sample_ft)
        v = np.gradient(q, axis=0)
        return q, np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 180

    for i in order:
        e = by_id[i]
        q, t = samples(e['pts'])
        on = np.zeros(len(q), bool); on_ids = set()
        for k, (pk, tk) in kept.items():
            if _kind(by_id[k]) != _kind(e):
                continue
            d, j = cKDTree(pk).query(q)
            hit = (d < s.same_ft) & direction_match(t, tk[j], s)
            if hit.any():
                on |= hit; on_ids.add(k)
        if not on.any():
            kept[i] = (q, t); continue
        if e['kind'] in ('fill', 'outline'):      # a filled or closed shape is kept whole or dropped whole
            runs = [] if on.mean() >= s.aerial_overlap else None
        else:
            breaks = np.flatnonzero(np.diff(np.r_[False, ~on, False]))
            runs = [q[a:b] for a, b in zip(breaks[::2], breaks[1::2]) if b - a >= 2 and _length(q[a:b]) >= keep_ft]
        if runs is None:
            kept[i] = (q, t); continue
        out_parts[i] = runs
        ledger.append(dict(id=i, on=sorted(on_ids), length_ft=round(_length(e['pts']), 2),
                           removed_ft=round(_length(e['pts']) - sum(_length(r) for r in runs), 2),
                           kept_pieces=len(runs), colour=e['color'],
                           on_colours=sorted({by_id[k]['color'] for k in on_ids})))
        if runs:                                  # its remaining pieces still count for shorter marks
            keep = np.zeros(len(q), bool)
            for a, b in zip(np.flatnonzero(np.diff(np.r_[False, ~on, False]))[::2],
                            np.flatnonzero(np.diff(np.r_[False, ~on, False]))[1::2]):
                if b - a >= 2 and _length(q[a:b]) >= keep_ft:
                    keep[a:b] = True
            kept[i] = (q[keep], t[keep])
    out = []
    for e in marks:
        if e['id'] not in out_parts:
            out.append(e); continue
        for k, r in enumerate(out_parts[e['id']]):
            kind = 'line' if e['kind'] in ('fill', 'outline') else e['kind']
            out.append(dict(e, id=e['id'] if len(out_parts[e['id']]) == 1 else f"{e['id']}/once{k}", kind=kind,
                            pts=np.asarray(r).tolist(), once_of=e['id']))
    return out, dict(pairs=[list(p) for p in pairs], merged=ledger)


# ------------------------------------------------------------------------------------------ 2. minimum photo width

def jacobian(h, g):
    """d(photo px)/d(ground ft) of the plane homography `h` at ground points g (n, 2) -> (n, 2, 2)."""
    g = np.asarray(g, float).reshape(-1, 2)
    hom = np.c_[g, np.ones(len(g))] @ np.asarray(h, float).T
    w = hom[:, 2:3]; p = hom[:, :2] / w
    return (np.asarray(h, float)[None, :2, :2] - p[:, :, None] * np.asarray(h, float)[None, 2:3, :2]) / w[:, :, None]


def photo_width_px(h, g, t, width_ft):
    """Photo width (px, across the projected line) of a ground strip `width_ft` wide along direction t at g."""
    J = jacobian(h, g)
    t = np.asarray(t, float).reshape(-1, 2); t = t / np.linalg.norm(t, axis=1, keepdims=True)
    jt = np.linalg.norm(np.einsum('nij,nj->ni', J, t), axis=1)
    return width_ft * np.abs(np.linalg.det(J)) / np.maximum(jt, 1e-9)


def resolution(h, g):
    """Photo px per ground ft (geometric mean of the two axes) at ground points g: sqrt|det J|."""
    return np.sqrt(np.abs(np.linalg.det(jacobian(h, g))))


def min_width_px(photo_bands, scale=1.):
    """Minimum photo width (px) as a function of ground resolution: `scale` x the FWHM (2.355 sigma) of the photo's
    measured step-edge blur, linear in log ground resolution between the bands, held flat past the ends."""
    pts = sorted((b['ppf_mid'], 2.355 * b['sigma_px'] * scale) for b in photo_bands if b['sigma_px'] is not None)
    if not pts:
        raise ValueError('no measured edge softness: the minimum width needs the photo blur')
    x = np.log([p[0] for p in pts]); y = [p[1] for p in pts]
    return lambda ppf: np.interp(np.log(np.maximum(np.asarray(ppf, float), 1e-6)), x, y)


def ground_widths(h, pts, width_ft, min_px, step_ft=1.):
    """Pieces of a polyline (each at most `step_ft` long) and the ground width of each: `width_ft`, or wider where
    `width_ft` would be under `min_px` photo px. `min_px` is a number or a function of the ground resolution (photo
    px per ft, geometric mean) at the piece. Returns (list of (2, 2) pieces, widths ft)."""
    p = np.asarray(pts, float); pieces, widths = [], []
    for a, b in zip(p[:-1], p[1:]):
        L = float(np.linalg.norm(b - a))
        if L <= 0:
            continue
        n = max(1, int(np.ceil(L / step_ft)))
        knots = a + (b - a) * np.linspace(0, 1, n + 1)[:, None]
        mid = (knots[:-1] + knots[1:]) / 2
        px = photo_width_px(h, mid, np.repeat((b - a)[None], n, 0), width_ft)
        need = min_px(resolution(h, mid)) if callable(min_px) else np.full(n, float(min_px))
        w = np.where(px < need, width_ft * need / np.maximum(px, 1e-9), width_ft)
        pieces += [knots[k:k + 2] for k in range(n)]; widths += w.tolist()
    return pieces, np.asarray(widths)


# ------------------------------------------------------------------------------------- 3. camera-matched softness

def _profiles(img, ys, xs, nx, ny, offs):
    """Bilinear samples of img along (nx, ny) at offsets offs around (xs, ys): (n, len(offs))."""
    X = (xs[:, None] + nx[:, None] * offs[None]).astype(np.float32)
    Y = (ys[:, None] + ny[:, None] * offs[None]).astype(np.float32)
    img = img.astype(np.float32) if img.dtype not in (np.uint8, np.float32) else img
    rows = 30000                                       # cv.remap maps must stay under SHRT_MAX rows
    return np.vstack([cv.remap(img, X[k:k + rows], Y[k:k + rows], cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT)
                      for k in range(0, len(X), rows)]) if len(X) else np.zeros((0, len(offs)), np.float32)


def step_sigma(profiles, offs, sigmas=np.arange(.25, 4.01, .05)):
    """Least-squares blurred-step fit of each profile: I = a + b * Phi(x / sigma). Returns (sigma, contrast, r2)."""
    from scipy.special import ndtr
    P = profiles.astype(np.float64); n = len(P)
    best = np.full(n, np.inf); sig = np.zeros(n); amp = np.zeros(n)
    ss = ((P - P.mean(1, keepdims=True)) ** 2).sum(1) + 1e-9
    for s in sigmas:
        B = np.c_[np.ones(len(offs)), ndtr(offs / s)]
        coef, *_ = np.linalg.lstsq(B, P.T, rcond=None)
        r = ((B @ coef - P.T) ** 2).sum(0)
        better = r < best
        best[better], sig[better], amp[better] = r[better], s, coef[1][better]
    return sig, np.abs(amp), 1 - best / ss


# The step fit itself reads blurred steps too soft: on synthetic camera-like edges (a step blurred by a known sigma,
# integrated over pixels, at 0, 17 and 45 deg, sigma 0.6-2 px) the fitted sigma^2 exceeds sigma^2 + 1/12 (the pixel
# aperture) by 0.48^2 px^2 on average (the bilinear profile sampling). It is a property of the method, the same on
# every photo, and is taken out so the result is the image's own blur (camera blur and pixel aperture).
METHOD_EXCESS_PX = .48


def edge_softness(img, mask, ppf, bands=6, per_band=4000, min_contrast=12., min_r2=.93, seed=0, edges=None):
    """Blur (Gaussian sigma, photo px) of step edges in `img` inside `mask`, by ground-resolution band.

    img: grey uint8/float; ppf: photo px per ground foot per pixel (same shape). Edge pixels are local maxima of the
    gradient along its own direction; each is fitted with a blurred step along the gradient (+-6 px). Bands split the
    masked pixels into equal-count ppf ranges. `edges`, if given, restricts the edge pixels (bool). The method's own
    excess (`METHOD_EXCESS_PX`) is taken out. Returns a list of band dicts {ppf_lo, ppf_hi, ppf_mid, sigma_px, n}
    (sigma None when no edge qualifies)."""
    g = img.astype(np.float32)
    gx = cv.Sobel(g, cv.CV_32F, 1, 0, ksize=3) / 8; gy = cv.Sobel(g, cv.CV_32F, 0, 1, ksize=3) / 8
    mag = np.hypot(gx, gy)
    ys, xs = np.nonzero(mask & (mag > min_contrast / 6) & (True if edges is None else edges))
    if not len(ys):
        return []
    nx, ny = gx[ys, xs] / (mag[ys, xs] + 1e-6), gy[ys, xs] / (mag[ys, xs] + 1e-6)
    side = _profiles(mag, ys, xs, nx, ny, np.array([-1., 1.], np.float32))
    peak = (mag[ys, xs] >= side.max(1))
    ys, xs, nx, ny = ys[peak], xs[peak], nx[peak], ny[peak]
    vals = ppf[mask]
    qs = np.quantile(vals, np.linspace(0, 1, bands + 1))
    rng = np.random.default_rng(seed); offs = np.arange(-6., 6.01, .5, dtype=np.float32)
    out = []
    pe = ppf[ys, xs]
    for k in range(bands):
        lo, hi = qs[k], qs[k + 1]
        sel = np.flatnonzero((pe >= lo) & (pe <= hi))
        if len(sel) > per_band:
            sel = rng.choice(sel, per_band, replace=False)
        sigma = None; n = 0
        if len(sel):
            pr = _profiles(g, ys[sel], xs[sel], nx[sel], ny[sel], offs)
            s, a, r2 = step_sigma(pr, offs)
            ok = (a >= min_contrast) & (r2 >= min_r2) & (s < 3.95)
            n = int(ok.sum())
            if n >= 20:
                sigma = float(np.sqrt(max(np.median(s[ok]) ** 2 - METHOD_EXCESS_PX ** 2, .1 ** 2)))
        out.append(dict(ppf_lo=float(lo), ppf_hi=float(hi), ppf_mid=float(np.median(vals[(vals >= lo) & (vals <= hi)])),
                        sigma_px=sigma, n=n))
    return out


def added_blur(photo_bands, paint_bands):
    """Per band, the blur the paint still needs to be as soft as the photo: sqrt(max(0, s_photo^2 - s_paint^2)).
    A band with no paint measurement takes the nearest band's paint value. Returns [(ppf_mid, sigma_add)]."""
    have = [(b['ppf_mid'], b['sigma_px']) for b in paint_bands if b['sigma_px'] is not None]
    out = []
    for b in photo_bands:
        if b['sigma_px'] is None:
            continue
        sp = min(have, key=lambda h: abs(np.log(h[0]) - np.log(b['ppf_mid'])))[1] if have else 0.
        out.append((b['ppf_mid'], float(np.sqrt(max(0., b['sigma_px'] ** 2 - sp ** 2)))))
    return sorted(out)


def sigma_map(ppf, table):
    """Per-pixel added blur from [(ppf_mid, sigma)] (linear in log ppf, held flat past the ends)."""
    if not table:
        return np.zeros_like(ppf, np.float32)
    x = np.log([t[0] for t in table]); y = [t[1] for t in table]
    return np.interp(np.log(np.maximum(ppf, 1e-6)), x, y).astype(np.float32)


def soften(alpha, sig, step=.25):
    """Spatially varying Gaussian blur of a coverage map (float32 0-1): each pixel takes the blur `sig` (px) by
    blending the two nearest of a ladder of blurred copies."""
    top = float(sig.max())
    if top <= 1e-3:
        return alpha
    ladder = np.arange(0, top + step, step)
    idx = np.clip(sig / step, 0, len(ladder) - 1)
    out = np.zeros_like(alpha)
    for k, s in enumerate(ladder):
        w = np.clip(1 - np.abs(idx - k), 0, 1)
        if w.max() <= 0:
            continue
        out += w * (alpha if s == 0 else cv.GaussianBlur(alpha, (0, 0), float(s)))
    return out


# ------------------------------------------------------------------------------------------- 4. distance contrast

def contrast_samples(marks, ground, shape, step_ft=.5):
    """Points along every line-like mark (lines, stripes, outline edges) for contrast measures: photo position,
    photo unit normal, photo half width of the 4 in line, ground resolution (px/ft), mark id and type."""
    P, N, HW, R, ids, types = [], [], [], [], [], []
    for e in marks:
        if e['kind'] not in ('line', 'stripe', 'outline') or len(e.get('pts') or []) < 2:
            continue
        p = np.asarray(e['pts'], float)
        if e['kind'] == 'outline':
            p = np.vstack([p, p[:1]])
        for a, b in zip(p[:-1], p[1:]):
            L = float(np.linalg.norm(b - a))
            if L < step_ft:
                continue
            g = a + (b - a) * ((np.arange(int(L / step_ft)) + .5) / int(L / step_ft))[:, None]
            t = (b - a) / L
            ph = ground.to_photo(g); ph2 = ground.to_photo(g + t * .1)
            d = ph2 - ph; d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
            P.append(ph); N.append(np.c_[-d[:, 1], d[:, 0]])
            HW.append(photo_width_px(ground.h, g, np.repeat(t[None], len(g), 0), width_ft(e)) / 2)
            R.append(resolution(ground.h, g)); ids += [e['id']] * len(g); types += [e.get('type') or e['kind']] * len(g)
    if not P:
        z = np.zeros((0, 2))
        return dict(p=z, n=z, half=np.zeros(0), ppf=np.zeros(0), id=[], type=[])
    p = np.vstack(P); keep = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < shape[1] - 1) & (p[:, 1] < shape[0] - 1)
    sel = lambda v: [x for x, k in zip(v, keep) if k]
    return dict(p=p[keep], n=np.vstack(N)[keep], half=np.concatenate(HW)[keep], ppf=np.concatenate(R)[keep],
                id=sel(ids), type=sel(types))


def _luma(img):
    lin = (img.astype(np.float32) / 255.) ** 2.2
    return lin @ np.array([.114, .587, .299], np.float32) if lin.ndim == 3 else lin


def contrast_at(img, smp, blur_px, valid=None):
    """Weber contrast (linear luminance) of paint against the pavement beside it at each sample: the brightest of 5
    points across the line centre against the mean of the two sides, taken past the line and its blur (half width +
    2 x blur FWHM + 1 px). NaN where a side falls outside `valid` or the two sides disagree by over 25%."""
    L = _luma(img)
    p, n = smp['p'], smp['n']
    if not len(p):
        return np.zeros(0)
    fw = 2.355 * np.asarray(blur_px, float)
    side = smp['half'] + 2 * fw + 1
    across = np.linspace(-1, 1, 5)
    cx = (p[:, None, 0] + n[:, None, 0] * across[None]).astype(np.float32)
    cy = (p[:, None, 1] + n[:, None, 1] * across[None]).astype(np.float32)
    rows = 30000
    rm = lambda X, Y: np.vstack([cv.remap(L, X[k:k + rows], Y[k:k + rows], cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT)
                                 for k in range(0, len(X), rows)])
    centre = rm(cx, cy).max(1)
    sides = []
    for sgn in (-1, 1):
        sx = (p[:, 0] + sgn * n[:, 0] * side).astype(np.float32)[:, None]
        sy = (p[:, 1] + sgn * n[:, 1] * side).astype(np.float32)[:, None]
        sides.append(rm(sx, sy)[:, 0])
        if valid is not None:
            xi = np.clip(np.rint(sx[:, 0]).astype(int), 0, valid.shape[1] - 1); yi = np.clip(np.rint(sy[:, 0]).astype(int), 0, valid.shape[0] - 1)
            sides[-1] = np.where(valid[yi, xi], sides[-1], np.nan)
    a, b = sides; pave = (a + b) / 2
    c = (centre - pave) / np.maximum(pave, 1e-4)
    return np.where(np.abs(a - b) <= .25 * np.maximum(pave, 1e-4), c, np.nan)


def bands_of(ppf, bands):
    """Band index of each ground resolution (the softness bands: equal-count over the pavement)."""
    edges = [b['ppf_hi'] for b in bands[:-1]]
    return np.searchsorted(edges, ppf)


def compensation(photo_c, render_c, band, bands, max_lift=2., min_n=30):
    """Distance compensation from measured paint-to-pavement contrast.

    Only samples where the real paint shows are used: per band, the samples whose raw-photo contrast is above that
    band's median (and positive). Per band, the ratio of the median real contrast to the median render contrast on
    those samples says how much fainter the render's paint is than the real paint there. A straight line in log ratio
    against log ground resolution, weighted by sample count over the bands with at least `min_n` samples, gives how
    that ratio changes with distance; the render's contrast is lifted by the trend relative to its value at the
    nearest measured band (1 there and nearer), so far paint loses no more against near paint than the real paint does. Never
    below 1, at most `max_lift`. Returns (table [(ppf_mid, lift)] at the band centres, ledger)."""
    rows = []
    for k, b in enumerate(bands):
        sel = (band == k) & np.isfinite(photo_c) & np.isfinite(render_c)
        top = sel & (photo_c > max(0., float(np.median(photo_c[sel])) if sel.any() else 0.))
        n = int(top.sum())
        ph = float(np.median(photo_c[top])) if n >= min_n else None
        rd = float(np.median(render_c[top])) if n >= min_n else None
        rows.append(dict(band=k, ppf_mid=b['ppf_mid'], n=n, photo=ph, render=rd,
                         ratio=ph / rd if ph and rd and ph > 0 and rd > 0 else None))
    ok = [r for r in rows if r['ratio']]
    if not ok:
        return [], dict(bands=rows, reference=None, slope=None)
    ref = max(ok, key=lambda r: r['ppf_mid'])
    if len(ok) >= 2:
        x = np.log([r['ppf_mid'] for r in ok]); y = np.log([r['ratio'] for r in ok]); w = np.array([r['n'] for r in ok], float)
        slope, icpt = np.polyfit(x, y, 1, w=np.sqrt(w))
    else:
        slope, icpt = 0., float(np.log(ref['ratio']))
    at = lambda ppf: float(np.exp(slope * min(0., np.log(ppf) - np.log(ref['ppf_mid']))))   # 1 from the reference band in
    table = [(b['ppf_mid'], float(np.clip(at(b['ppf_mid']), 1., max_lift))) for b in bands]
    for r, (_, lift) in zip(rows, table):
        r['lift'] = round(lift, 3)
    return table, dict(bands=rows, reference=ref['band'], slope=float(slope), intercept=float(icpt),
                       fit='log(photo/render contrast) = intercept + slope * log(ppf), weights sqrt(n)')


def gain_map(ppf, table, boost=0.):
    """Per-pixel contrast lift share: lift(band) x (1 + boost) - 1, linear in log ground resolution."""
    lift = sigma_map(ppf, table) if table else np.ones_like(ppf, np.float32)
    if not table:
        lift[:] = 1.
    return (lift * (1 + boost) - 1).astype(np.float32)


def width_ft(e):
    return e.get('width_in', WIDTH_IN) / 12.
