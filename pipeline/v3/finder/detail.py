"""Detail loss (smear) and invented texture, tile by tile, normalised for the relighting.

Each tile's band energy of log luminance (fine 0.8-2 units plus half the medium 2-5 units band)
is compared between the original and the final. Log luminance makes a smooth relighting an
offset, so it leaves this energy alone; what is left of the global or regional change (noise,
haze, sharpening) is removed by dividing by the median ratio of the surrounding tiles. A tile
whose normalised ratio falls far below 1 lost real detail (roof units, a playground, distant
cars, glass, trees); one far above 1 gained texture the original never had (brick, grass).
A tile whose small detail (0.4-2 units) no longer follows the original's (correlation far
below the surrounding tiles) was redrawn: smeared or repainted even where its energy held up
(added grain keeps the energy, not the shapes).
Removal zones are judged separately (``fills``), against the ground around them.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np
from scipy import ndimage

from .common import blur, dilate, erode, mask_box, upx
from .scene import Pair


def tile_grid(pair: Pair) -> dict:
    key = 'tiles'
    if key in pair.cache:
        return pair.cache[key]
    s, u = pair.s, pair.u
    T = max(8, int(round(s['tile'] * u)))
    h, w = pair.LO.shape
    gh, gw = h // T, w // T
    H, W = gh * T, gw * T

    def per_tile(a):
        return a[:H, :W].reshape(gh, T, gw, T).mean(axis=(1, 3))

    # ground paint is wiped and redrawn on purpose: its pixels do not count in either image
    keep = (~dilate(pair.paint('O') | pair.paint('F'), upx(2, u)) & pair.valid).astype(np.float32)
    wsum = per_tile(keep) + 1e-6
    out = dict(T=T, gh=gh, gw=gw, kept=wsum)
    for which in ('O', 'F'):
        f = pair.band(which, 'fine')
        m = pair.band(which, 'medium')
        out[f'E{which}'] = (per_tile(f * f * keep) + 0.5 * per_tile(m * m * keep)) / wsum
        out[f'M{which}'] = per_tile(m * m * keep) / wsum
        mi = pair.band(which, 'micro')
        out[f'D{which}'] = (per_tile(mi * mi * keep) + per_tile(f * f * keep)) / wsum
    mo, mf = pair.band('O', 'medium'), pair.band('F', 'medium')
    out['C'] = per_tile(mo * mf * keep) / np.sqrt(per_tile(mo * mo * keep) * per_tile(mf * mf * keep) + 1e-12)
    # fine detail redrawn: the micro+fine band of the final no longer follows the original's
    # (a smeared or repainted patch keeps its outline but not its small detail; grain added on
    # top does not correlate either). Untouched and only relit areas stay near 1.
    # Pixels the original shows as pure black or blown white carry no detail to follow.
    mx = pair.O.max(axis=2)
    seen = keep * ((mx < s['blind_bright']) & (mx > s['blind_dark'])).astype(np.float32)
    do = pair.band('O', 'micro') + pair.band('O', 'fine')
    df = pair.band('F', 'micro') + pair.band('F', 'fine')
    out['CD'] = per_tile(do * df * seen) / np.sqrt(per_tile(do * do * seen) * per_tile(df * df * seen) + 1e-12)
    out['seen'] = per_tile(seen)
    out['pav'] = per_tile((pair.pavement('O') | pair.pavement('F')).astype(np.float32))
    lines = pair.cache.get('strong_lines')
    out['lines'] = per_tile(lines.astype(np.float32)) if lines is not None else np.zeros((gh, gw), np.float32)
    out['sky'] = per_tile(pair.sky().astype(np.float32))
    out['blind'] = per_tile(pair.blind().astype(np.float32))
    out['lit'] = per_tile(pair.lit_areas().astype(np.float32))
    pair.cache[key] = out
    return out


def regional_median(r: np.ndarray, ok: np.ndarray, size: int) -> np.ndarray:
    vals = np.where(ok, r, np.nan)

    def f(v):
        v = v[np.isfinite(v)]
        return np.median(v) if v.size >= 6 else np.nan

    med = ndimage.generic_filter(vals, f, size=size, mode='nearest')
    glob = np.nanmedian(vals) if np.isfinite(vals).any() else 0.0
    return np.where(np.isfinite(med), med, glob)


def tiles(pair: Pair, zone: np.ndarray) -> dict:
    """Smeared and invented-texture tile components outside the removal zones."""
    s = pair.s
    g = tile_grid(pair)
    T, gh, gw = g['T'], g['gh'], g['gw']
    eps = 1e-6
    EO, EF = g['EO'], g['EF']
    zt = zone[:gh * T, :gw * T].reshape(gh, T, gw, T).mean(axis=(1, 3))
    near_zone = cv.dilate((zt > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    r = np.log((EF + eps) / (EO + eps))
    base = (zt < 0.3) & (g['blind'] < 0.3) & (g['sky'] < 0.5) & (g['kept'] > 0.3)
    ok = base & (EO >= s['detail_min']) & (g['lit'] < 0.5)
    rn = r - regional_median(r, ok, int(s['tile_region']))
    smear_lim = np.where(g['lit'] >= 0.5, np.log(s['smear_ratio'] * 0.5), np.log(s['smear_ratio']))
    # smear needs structure the original really shows (straight edges or medium-scale detail),
    # not the dusk grain of open pavement that every clean-up replaces
    structured = (g['lines'] >= s['smear_lines']) | (g['MO'] >= s['smear_medium'])
    # on lit glass a darker final also loses energy (its glass sinks toward black): there only a
    # loss whose remaining detail no longer follows the original counts
    lit_ok = (g['lit'] < 0.5) | (np.abs(g['CD']) < s['redraw_corr_lit'])
    smear = base & ~near_zone & (EO >= s['detail_min']) & structured & (rn < smear_lim) & lit_ok
    invent = base & (EF >= s['invent_min']) & (rn > np.log(s['invent_ratio']))
    # replaced content: both images detailed, the detail no longer lines up (brick over a box,
    # a new doorway, a different sign); relighting moves brightness, not where edges are
    near_lit = cv.dilate((g['lit'] > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    replaced = (base & ~near_lit & ~near_zone & (g['MO'] >= s['smear_medium']) & (g['MF'] >= s['smear_medium'])
                & (np.abs(g['C']) < s['replace_corr']) & ~smear & ~invent)   # a relit edge may flip sign
    # detail redrawn: the final's small detail no longer follows the original's, far more than
    # in the surrounding tiles. Open pavement (cleaned and relit on purpose), the skyline (the
    # sky is replaced) and removal zones are left out.
    near_sky = cv.dilate((g['sky'] > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    cd_ok = (zt < 0.3) & (g['sky'] < 0.5) & (g['seen'] > 0.3) & (EO >= s['detail_min'])
    # (lit glass and lit walls get a stricter limit: darkening them shows frames the glow hid, or
    # flips their detail, which is the wanted relighting)
    deficit = 1.0 - np.abs(np.clip(g['CD'], -1, 1))
    dm = regional_median(deficit, cd_ok & (g['lit'] < 0.3), int(s['tile_region']))
    near_lit_rd = cv.dilate((g['lit'] >= 0.3).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # near lit glass only a far stronger break counts (darkened glass keeps most of its small
    # pattern, and its frames keep their medium-scale layout even where their contrast flipped)
    corr_lim = np.where(near_lit_rd, s['redraw_corr_lit'], s['redraw_corr'])
    frames_kept = near_lit_rd & ((np.abs(g['C']) >= s['redraw_corr']) | (g['C'] <= -0.4))   # same layout, or flipped
    redrawn = (cd_ok & ~near_zone & ~near_sky & (g['pav'] < 0.5) & structured & ~frames_kept
               & (np.abs(g['CD']) < corr_lim) & (deficit > s['redraw_factor'] * np.maximum(dm, 0.01)))
    smear = smear | redrawn
    pair.cache['tile_debug'] = dict(r=r, rn=rn, ok=ok, base=base, structured=structured, C=g['C'], CD=g['CD'], redrawn=redrawn)
    out = {}
    for name, m in (('smeared', smear), ('invented', invent), ('replaced', replaced)):
        n, lab = cv.connectedComponents(m.astype(np.uint8), connectivity=8)
        comps = []
        for i in range(1, n):
            ys, xs = np.nonzero(lab == i)
            box = [int(xs.min() * T), int(ys.min() * T), int((xs.max() + 1) * T), int((ys.max() + 1) * T)]
            comps.append(dict(box=box, tiles=int(xs.size), ratio=float(np.exp(np.median(rn[ys, xs]))),
                              lines=float(np.median(g['lines'][ys, xs])), medium_o=float(np.median(g['MO'][ys, xs])),
                              corr=float(np.median(g['C'][ys, xs])),
                              extreme=float(np.exp(rn[ys, xs].min() if name == 'smeared' else rn[ys, xs].max())),
                              energy_o=float(np.median(EO[ys, xs])), energy_f=float(np.median(EF[ys, xs])),
                              lit=float(g['lit'][ys, xs].mean()), detail_corr=float(np.median(g['CD'][ys, xs])),
                              redrawn=float(redrawn[ys, xs].mean())))
        out[name] = comps
    out['tile_px'] = T
    out['usable_tiles'] = int(ok.sum())
    out['median_ratio'] = float(np.exp(np.median(r[ok]))) if ok.any() else 1.0
    return out


def tile_ratio_in_box(pair: Pair, box, zone: np.ndarray) -> float | None:
    """Normalised ratio of the tiles inside a box (used for stage attribution)."""
    s = pair.s
    g = tile_grid(pair)
    T = g['T']
    x0, y0, x1, y1 = [int(v // T) for v in box]
    x1, y1 = max(x1, x0 + 1), max(y1, y0 + 1)
    EO, EF = g['EO'], g['EF']
    r = np.log((EF + 1e-6) / (EO + 1e-6))
    zt = zone[:g['gh'] * T, :g['gw'] * T].reshape(g['gh'], T, g['gw'], T).mean(axis=(1, 3))
    ok = (zt < 0.3) & (g['blind'] < 0.3) & (g['sky'] < 0.5) & (EO >= s['detail_min'])
    if not ok.any():
        return None
    sub = r[y0:y1, x0:x1]
    if not sub.size:
        return None
    return float(np.exp(np.median(sub) - np.median(r[ok])))


def fills(pair: Pair, objects: list[dict], zone: np.ndarray) -> list[dict]:
    """Removal fills judged against the open ground around them in the final.

    busy: much more texture than the ground ring (brick, an island, a curb or a gravel patch
    drawn in); green: grass drawn in; flat: a smooth patch in textured ground; dark: a ghost
    shadow, the object's old shadow still darker than the ground next to it."""
    s, u = pair.s, pair.u
    out = []
    sky = pair.sky()
    pav = pair.pavement('F')
    for obj in objects:
        if obj.get('source') != 'original' or obj['status'] == 'kept' or '_shape' not in obj:
            continue
        sh, cast, env = obj['_shape'], obj['_shadow'], obj['_env']
        ys, xs = sh.sl()
        m = sh.mask
        ef = pair.band('F', 'fine')[ys, xs] ** 2 + 0.5 * pair.band('F', 'medium')[ys, xs] ** 2
        LF = pair.LF[ys, xs]
        F = pair.F[ys, xs].astype(np.float32)
        green = (F[..., 1] - (F[..., 2] + F[..., 0]) / 2) / (F.max(axis=2) + 1)
        ring = dilate(env, upx(10, u)) & ~dilate(env, upx(2, u)) & ~zone[ys, xs] & ~sky[ys, xs] & pair.valid[ys, xs]
        ground = ring & pav[ys, xs]
        if ground.sum() >= 30:
            ring = ground
        if ring.sum() < 30 or m.sum() < 30:
            continue
        ring_all = dilate(env, upx(10, u)) & ~dilate(env, upx(2, u)) & ~zone[ys, xs] & ~sky[ys, xs] & pair.valid[ys, xs]
        e_fill = float(np.percentile(ef[m], 75))
        e_ring = float(np.percentile(ef[ring_all], 90)) if ring_all.sum() >= 30 else float(np.percentile(ef[ring], 90))
        e_fill50, e_ground50 = float(np.median(ef[m])), float(np.median(ef[ring]))
        g_fill, g_ring = float(np.median(green[m])), float(np.median(green[ring_all if ring_all.sum() >= 30 else ring]))
        rec = dict(object=obj['id'], cls=obj['cls'], box=obj['box'], energy_fill=e_fill, energy_ring=e_ring,
                   busy=e_fill / max(e_ring, 1e-6), flat=e_fill50 / max(e_ground50, 1e-6), green_gain=g_fill - g_ring,
                   ring_ground=bool(ground.sum() >= 30))
        # ghost shadow: the old shadow's outline still shows as a local darkening across it
        rec['darker'] = 0.0
        if cast.sum() >= 0.1 * m.sum():
            gr = pav[ys, xs]
            outer = dilate(cast, upx(3, u)) & ~cast & ~dilate(m, upx(2, u)) & gr
            inner = cast & ~erode(cast, upx(3, u)) & gr
            if outer.sum() >= 20 and inner.sum() >= 20:
                rec['darker'] = float(np.median(LF[outer]) - np.median(LF[inner]))
        kinds = []
        if rec['busy'] > s['fill_busy'] and e_fill >= s['invent_min']:
            kinds.append('busy')
        if rec['green_gain'] > s['green_gain'] and g_ring < 0.05:
            kinds.append('green')
        if rec['flat'] < s['fill_flat'] and e_ground50 >= s['detail_min'] / 4 and rec['ring_ground']:
            kinds.append('flat')
        if rec['darker'] > s['ghost_drop']:
            kinds.append('dark')
        rec['kinds'] = kinds
        out.append(rec)
    return out
