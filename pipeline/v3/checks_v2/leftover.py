"""Rank a single proposed replacement; this is not an acceptance test."""
from pathlib import Path
import json

import cv2
import numpy as np


def _measure(base, candidate, removal, keep, paint):
    if base.shape != candidate.shape or base.ndim != 3 or base.shape[2] != 3 or any(
            im.dtype != np.uint8 for im in (base, candidate)):
        raise ValueError('expected identically sized uint8 BGR images')
    if any(m.shape != base.shape[:2] for m in (removal, keep, paint)):
        raise ValueError('expected single-channel masks with image dimensions')
    x, y, w, h = cv2.boundingRect(np.asarray(removal != 0, np.uint8))
    sl = np.s_[max(0,y-24):y+h+24, max(0,x-24):x+w+24]
    b, c = base[sl], candidate[sl]
    gross = np.uint8(removal[sl] != 0)
    protected = (keep[sl] != 0) | (paint[sl] != 0)
    eligible = (gross != 0) & ~protected
    changed = eligible & np.any(b != c, axis=2)
    def dil(r):
        return cv2.dilate(gross, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))) != 0
    ring = dil(20) & ~dil(3) & ~protected
    meta = dict(eligible_px=int(eligible.sum()), changed_px=int(changed.sum()), ring_px=int(ring.sum()))
    suspect = np.zeros_like(gross)
    if not changed.any() or ring.sum() < 16:
        return {}, {**meta, 'reason':'no changed support' if not changed.any() else 'insufficient context'}, sl, suspect

    # Candidate pixels outside changed support never enter even a neighborhood filter.
    # Local reference comes exclusively from unprotected, untouched BASE context.
    center = np.median(b[ring], axis=0)
    radius = np.max(np.abs(b[ring]-center), axis=1)
    tolerance = max(15., float(np.percentile(radius, 72))*2.)
    err = np.max(np.abs(c-center), axis=2)
    atypical = changed & (err > tolerance)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(atypical.astype('uint8'), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if n > 1:
        ids = np.r_[False, areas >= 12]
        suspect = np.uint8(ids[labels])*255
    # Compare edge pairs only when both endpoints belong to the same valid set.
    def grain(image, valid):
        g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.int16)
        a = np.abs(np.diff(g,axis=0))[valid[1:] & valid[:-1]]
        d = np.abs(np.diff(g,axis=1))[valid[:,1:] & valid[:,:-1]]
        edges = np.r_[a,d]
        return float(np.percentile(edges, 75)) if edges.size else 0.
    gray_b, gray_c = [cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.int16) for im in (b,c)]
    products, energies, jumps = [], [], []
    outside = (gross == 0) & ~protected
    for axis in (0,1):
        valid = changed[1:] & changed[:-1] if axis==0 else changed[:,1:] & changed[:,:-1]
        before, after = (np.diff(g,axis=axis)[valid].astype(float) for g in (gray_b,gray_c))
        strong = np.abs(before)>=12
        products.append(np.sum(before[strong]*after[strong]))
        energies.append(np.sum(before[strong]**2))
        lo, hi = ((np.s_[:-1,:],np.s_[1:,:]) if axis==0 else (np.s_[:,:-1],np.s_[:,1:]))
        for inside, across in ((lo,hi),(hi,lo)):
            touch = changed[inside] & outside[across]
            jumps.append(np.abs(gray_c[inside][touch]-gray_b[across][touch]))
    # Contrast transfer through a supposedly removed object (e.g. Poisson ghost).
    # Estimate slope on strong source edges; independent pavement has slope near 0.
    jumps = np.concatenate(jumps)
    raw = dict(seam_jump_ratio=float(np.percentile(jumps,85))/(3+grain(b,ring)) if jumps.size else 0.,
               edge_transfer=max(0.,sum(products)/max(1.,sum(energies))),
               blob_fraction=float(areas.max(initial=0))/changed.sum(),
               color_offset=float(np.max(np.abs(np.median(c[changed],axis=0)-center))),
               grain_log_ratio=abs(float(np.log((1+grain(c,changed))/(1+grain(b,ring))))),
               retained_contrast=float(np.mean((err[changed]>tolerance) &
                   (np.max(np.abs(c[changed].astype(np.int16)-b[changed]),axis=1)<12))))
    return raw, {**meta, 'color_tolerance':tolerance,'largest_blob_px':int(areas.max(initial=0))}, sl, suspect


def _score(raw, limits):
    details = {k:{'value':float(v), **limits[k], 'ratio':float(v/limits[k]['soft_limit'])} for k,v in raw.items()}
    return (sum(d['weight']*np.log1p(d['ratio']) for d in details.values()) /
            sum(d['weight'] for d in details.values()) if details else 1e6), details


def rank(base, candidate, removal, keep, paint) -> dict:
    """Lower is better. A no-op or unmeasurable candidate sorts last."""
    raw, meta, _, _ = _measure(base,candidate,removal,keep,paint)
    limits = json.loads(Path(__file__).with_name('limits.json').read_text())
    score, limits_detail = _score(raw,limits)
    return {'score':float(score),'details':{**meta,'limits':limits_detail}}


def residue(base, candidate, removal, keep, paint) -> np.ndarray:
    """Possible residue components only, 0/255 mask in input coordinates."""
    _, _, sl, patch = _measure(base,candidate,removal,keep,paint)
    result = np.zeros(removal.shape, np.uint8)
    result[sl] = patch
    return result
