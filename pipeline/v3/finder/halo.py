"""Halos: glow around signs, letters and lights, and lamps still lit in daylight.

Candidates are the original's isolated lamps, its lit signs and letters, and the word boxes.
Around each, the final's log luminance is read in rings (1-4, 4-10 and 10-20 units out) and in a
far ring (25-50 units), leaving out pixels on real scene edges (busy in both images). A glow is
brightness falling off step by step from the source to the far ring; a daylight final should
show none. To measure it against the same surroundings in the original, the original is mapped
onto the final with a straight line fitted on the far ring, and the near rings' excess over that
mapping is the added glow. A glow the mapping explains is a dusk glow the final kept.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np

from .common import clip_box, dilate, upx
from .scene import Pair

RINGS = ((1, 4), (4, 10), (10, 20))
FAR = (25, 50)


def rings(L: np.ndarray, ok: np.ndarray, dist: np.ndarray, u: float) -> list[float] | None:
    vals = []
    for a, b in (*RINGS, FAR):
        sel = (dist > a * u) & (dist <= b * u) & ok
        if sel.sum() < 8:
            return None
        vals.append(float(np.median(L[sel])))
    return vals


FINE = ((1, 2), (2, 4), (4, 7), (7, 11), (11, 16), (16, 22), (22, 30), (30, 50))


def chromatic_fade(profile: list[float], minimum: float) -> bool:
    """True when added chroma starts strong and falls with distance after far-ring correction."""
    if len(profile) != 4:
        return False
    inner, near, far, background = profile
    return near >= minimum and near > far and far >= background - 0.02 and abs(background) <= 0.08


def gradual(L: np.ndarray, ok: np.ndarray, dist: np.ndarray, u: float) -> tuple[bool, float]:
    """A glow fades step by step; a bright panel or wall around the source ends in one step.
    Returns (fades gradually, the largest single step's share of the whole drop)."""
    vals = []
    for a, b in FINE:
        sel = (dist > a * u) & (dist <= b * u) & ok
        if sel.sum() >= 5:
            vals.append(float(np.median(L[sel])))
    if len(vals) < 5:
        return False, 1.0
    steps = -np.diff(vals)
    total = vals[0] - vals[-1]
    if total <= 0:
        return False, 1.0
    share = float(steps.max() / total)
    return bool(share <= 0.45 and (steps < -0.05).sum() <= 1), share


def candidates(pair: Pair, words: list[dict]) -> list[dict]:
    u = pair.u
    out = [dict(box=lm['box'], label=lm['label'], kind='lamp') for lm in pair.lamps()]
    lab = pair.cache['light_labels']
    lamp_labels = {lm['label'] for lm in pair.lamps()}
    n, _, stats, _ = cv.connectedComponentsWithStats((lab > 0).astype(np.uint8), connectivity=8)
    # lit signs and letters: groups of lights (not single lamps), merged by a small closing
    grouped = cv.morphologyEx(((lab > 0) & ~np.isin(lab, list(lamp_labels) or [-1])).astype(np.uint8),
                              cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * upx(3, u) + 1,) * 2))
    n, glab, stats, _ = cv.connectedComponentsWithStats(grouped, connectivity=8)
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 4 * u * u or max(w, h) > 400 * u:
            continue
        out.append(dict(box=[int(x), int(y), int(x + w), int(y + h)], label=None, mask_label=i, kind='lit sign or letters'))
    pair.cache['sign_labels'] = glab
    pair.cache['final_light_labels'] = np.zeros_like(glab)
    from .text import real_word
    for wd in words:
        if real_word(pair, wd):
            out.append(dict(box=wd['box'], label=None, kind='sign text'))
    # Diffuse dusk lamp pools/cones are broader than a bright isolated lamp head. The
    # lit-area mask proposes regions; the vision judge separates lamp pools from signs
    # and illuminated windows.
    n, plab, pstats, _ = cv.connectedComponentsWithStats(pair.lit_areas().astype(np.uint8), connectivity=8)
    pool_labels = np.zeros_like(plab)
    for i in range(1, n):
        x, y, w, h, area = pstats[i]
        if area < 16 * u * u or max(w, h) > 140 * u:
            continue
        pool_labels[plab == i] = i
        out.append(dict(box=[int(x), int(y), int(x + w), int(y + h)], label=None,
                        pool_label=i, kind='lamp pool'))
    pair.cache['lamp_pool_labels'] = pool_labels
    return out


def glows(pair: Pair, words: list[dict], zone: np.ndarray) -> list[dict]:
    s, u = pair.s, pair.u
    out = []
    eO = pair.energy('O', 'medium')
    eF = pair.energy('F', 'medium')
    cands = candidates(pair, words)
    lab = pair.cache['light_labels']
    glab = pair.cache['sign_labels']
    sky = pair.sky()
    h, w = pair.LO.shape
    vF = pair.F.max(axis=2)
    for c in cands:
        X0, Y0, X1, Y1 = clip_box([c['box'][0] - 52 * u, c['box'][1] - 52 * u, c['box'][2] + 52 * u, c['box'][3] + 52 * u], (h, w))
        if X1 - X0 < 8 or Y1 - Y0 < 8:
            continue
        if c['label'] is not None:
            src = lab[Y0:Y1, X0:X1] == c['label']
        elif c.get('mask_label'):
            src = glab[Y0:Y1, X0:X1] == c['mask_label']
        elif c.get('pool_label'):
            src = pair.cache['lamp_pool_labels'][Y0:Y1, X0:X1] == c['pool_label']
        elif c.get('f_label'):
            src = pair.cache['final_light_labels'][Y0:Y1, X0:X1] == c['f_label']
        else:
            src = np.zeros((Y1 - Y0, X1 - X0), bool)
            bx = c['box']
            src[bx[1] - Y0:bx[3] - Y0, bx[0] - X0:bx[2] - X0] = True
        if not src.any():
            continue
        dist = cv.distanceTransform((~src).astype(np.uint8), cv.DIST_L2, 5)
        z = zone[Y0:Y1, X0:X1]
        LF, LO = pair.LF[Y0:Y1, X0:X1], pair.LO[Y0:Y1, X0:X1]
        # pixels on real scene edges (busy in both images) do not count; a glow only one image
        # shows (a dusk glow, or one drawn into the final) is smooth light and does
        # (on a textured surface, only its strongest edges: the ring medians read through texture)
        busy = max(0.004, 2.0 * float(np.median(eO[Y0:Y1, X0:X1])))
        ok = ~((eF[Y0:Y1, X0:X1] >= busy) & (eO[Y0:Y1, X0:X1] >= busy)) & ~z & pair.valid[Y0:Y1, X0:X1]
        pf = rings(LF, ok, dist, u)
        rec = dict(box=c['box'], kind=c['kind'])
        if pf is not None:
            falls = (pf[0] - pf[1] >= 0.01) and (pf[1] - pf[2] >= 0.01) and (pf[2] - pf[3] >= 0.0)
            glow_f = pf[1] - pf[3]
            # the original mapped onto the final on the far ring: what the surroundings explain
            far = (dist > 20 * u) & (dist <= FAR[1] * u) & ok & (eO[Y0:Y1, X0:X1] < busy)
            glow_res = None
            if far.sum() >= 20:
                lo, lf = LO[far], LF[far]
                so = np.subtract(*np.percentile(lo, [75, 25]))
                sf = np.subtract(*np.percentile(lf, [75, 25]))
                b = float(np.clip(sf / so, 0.3, 2.0)) if so > 1e-3 else 1.0
                a = float(np.median(lf) - b * np.median(lo))
                res = rings(LF - (a + b * LO), ok, dist, u)
                if res is not None:
                    glow_res = res[1] - res[3]
            # a glow surrounds its source; a brighter surface on one side (a sidewalk, a wall) does not
            yy, xx = np.mgrid[0:Y1 - Y0, 0:X1 - X0]
            cy, cx = (c['box'][1] + c['box'][3]) / 2 - Y0, (c['box'][0] + c['box'][2]) / 2 - X0
            sector = (((np.arctan2(yy - cy, xx - cx) + np.pi) / (2 * np.pi) * 8).astype(int)) % 8
            near_r = (dist > 4 * u) & (dist <= 10 * u) & ok
            far_r = (dist > FAR[0] * u) & (dist <= FAR[1] * u) & ok
            lifted = 0
            for k in range(8):
                a_, b_ = near_r & (sector == k), far_r & (sector == k)
                if a_.sum() >= 3 and b_.sum() >= 3 and np.median(LF[a_]) - np.median(LF[b_]) >= s['halo_glow'] / 2:
                    lifted += 1
            fades, share = gradual(LF, ok, dist, u)
            po = rings(LO, ok, dist, u)
            glow_o = (po[1] - po[3]) if po is not None else None
            fades_o = gradual(LO, ok, dist, u)[0]
            rec.update(glow_f=glow_f, glow_added=glow_res, falls=bool(falls), sectors=lifted, profile_f=pf,
                       fades=fades, step_share=round(share, 3), glow_o=glow_o, fades_o=fades_o)
            if glow_f >= s['halo_glow'] and falls and fades and lifted >= 7:
                if glow_res is not None and glow_res >= s['halo_glow'] / 2:
                    rec['halo'] = 'glow added'
                elif glow_o is not None and glow_o >= s['halo_glow'] and fades_o:
                    rec['halo'] = 'still glowing'     # the original's dusk glow, kept
        if c.get('pool_label'):
            # Check whether a diffuse luminous area visible at dusk remains locally raised
            # above its surroundings in the final, even when it is not radial in all sectors.
            core_ok = src & ~z & pair.valid[Y0:Y1, X0:X1]
            ring_ok = (dist > 20 * u) & (dist <= 50 * u) & ~z & pair.valid[Y0:Y1, X0:X1]
            if core_ok.sum() >= 12 and ring_ok.sum() >= 24:
                excess_o = float(np.median(LO[core_ok]) - np.median(LO[ring_ok]))
                excess_f = float(np.median(LF[core_ok]) - np.median(LF[ring_ok]))
                rec.update(lamp_pool_original=excess_o, lamp_pool_final=excess_f)
                if excess_o >= s['halo_glow'] and excess_f >= min(s['halo_glow'], excess_o * 0.5):
                    rec['halo'] = 'lamp pool still glowing'
        if c['kind'] == 'lamp':
            ring = (dist > 3 * u) & (dist <= 10 * u) & ~sky[Y0:Y1, X0:X1]
            if ring.sum() >= 8:
                lit = float(np.percentile(LF[src], 90) - np.median(LF[ring]))
                white = float(np.percentile(vF[Y0:Y1, X0:X1][src], 90))
                rec.update(lamp_excess=lit, lamp_core=white)
                glowing = rec.get('glow_f') is not None and rec['glow_f'] >= s['halo_glow']
                if lit >= s['halo_lamp'] and white >= 250 and glowing:
                    rec['halo'] = 'lamp still lit'
        pair.cache.setdefault('halo_records', []).append(rec)
        if 'halo' in rec:
            out.append(rec)
    # One-sided coloured bleed: identify saturated red/orange source components in the
    # original, then measure added red/orange chroma in outward rings in the final. The
    # far ring removes the image-wide colour/lighting shift; monotonically falling ring
    # excess distinguishes a glow from a uniformly relit red surface. Semantic identity
    # (sign/letter/light versus door/awning/umbrella) is left to the vision judge.
    hsv = cv.cvtColor(pair.O, cv.COLOR_BGR2HSV)
    red_orange = ((hsv[..., 0] <= 25) | (hsv[..., 0] >= 170)) & (hsv[..., 1] >= 75) & (hsv[..., 2] >= 45)
    red_orange &= pair.valid & ~pair.blind() & ~pair.sky() & ~pair.paint('O')
    count, labels, stats, _ = cv.connectedComponentsWithStats(red_orange.astype(np.uint8), 8)
    # Chroma axis: red relative to the stronger non-red channel, which tracks red/orange
    # bleed even when a dark sign face prevents an all-around luminance increase.
    def chroma(im):
        b, g, r = [im[..., i].astype(np.float32) / 255.0 for i in range(3)]
        return r - np.maximum(g, b)
    co, cf = chroma(pair.O), chroma(pair.F)
    for label in range(1, count):
        x, y, w_, h_, area = stats[label]
        if area < max(8, int(2 * u * u)) or max(w_, h_) > 300 * u:
            continue
        # Work only in the component's bounded ring window. Building a full-frame mask
        # and distance transform for every small red component scales quadratically with
        # the photo size and made dense storefronts impractically slow.
        pad = int(np.ceil(52 * u))
        X0, Y0 = max(0, x - pad), max(0, y - pad)
        X1, Y1 = min(w, x + w_ + pad), min(h, y + h_ + pad)
        src = labels[Y0:Y1, X0:X1] == label
        dist = cv.distanceTransform((~src).astype(np.uint8), cv.DIST_L2, 5)
        valid = pair.valid[Y0:Y1, X0:X1]
        z = zone[Y0:Y1, X0:X1]
        chroma_delta = (cf - co)[Y0:Y1, X0:X1]
        # Estimate broad colour shift on a surrounding annulus, excluding removed zones,
        # busy original/final texture and invalid registered pixels.
        annulus = (dist > 24 * u) & (dist <= 50 * u) & ~z & valid
        if annulus.sum() < 24:
            continue
        shift = float(np.median(chroma_delta[annulus]))
        vals = []
        for a, b in ((1, 4), (4, 10), (10, 20), (25, 50)):
            ring = (dist > a * u) & (dist <= b * u) & ~z & valid
            if ring.sum() < 8:
                vals.append(None)
            else:
                vals.append(float(np.median(chroma_delta[ring]) - shift))
        if any(v is None for v in vals):
            continue
        near = vals[1]
        fade = chromatic_fade(vals, s['halo_glow'] / 3)
        # Ignore broadly changed colour that does not diminish with distance.
        if not fade:
            continue
        bx = clip_box([x, y, x + w_, y + h_], pair.LO.shape)
        out.append(dict(box=bx, kind='coloured glow candidate', halo='coloured glow candidate',
                        glow_f=near, glow_added=near, falls=True, fades=True,
                        measured_profile=[round(v, 4) for v in vals], judge_required=True))
    return out
