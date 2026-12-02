"""Native local proposals. All masks are binary and clipped by the caller."""
import cv2 as cv
import numpy as np

from .checks import dilate, lab, lap, sl, stripe_profiles


def blend(image, donor, mask, check):
    """Luminance low-band blend with the surrounding intact ring, no texture blur."""
    src = lab(donor)
    l = src[..., 0].copy()
    d = cv.distanceTransform(mask.astype(np.uint8), cv.DIST_L2, 5)
    ring = check.ring.astype(np.float32)
    guide = cv.GaussianBlur(ring, (0, 0), 11)
    tone = cv.GaussianBlur(check.base[..., 0]*ring, (0, 0), 11)/np.maximum(guide, .00001)
    low = cv.GaussianBlur(l, (0, 0), 6)
    alpha = np.clip(1-d/20, 0, 1)**2 * np.clip(guide/.18, 0, 1)
    src[..., 0] += np.clip(tone-low, -22, 22)*alpha
    result = image.copy()
    result[mask] = to_bgr(src)[mask]
    return result


def to_bgr(arr):
    return np.rint(255 * cv.cvtColor(arr, cv.COLOR_Lab2BGR)).clip(0, 255).astype(np.uint8)


def match(donor, mask, check):
    dst = lab(donor)
    use = check.core & mask
    if use.sum() < 32 or not check.valid:
        return donor
    l = dst[..., 0].copy()
    low = cv.GaussianBlur(l, (0, 0), 2)
    gain = np.clip(np.sqrt(check.ref_lap/max(.02, lap(l)[use].var())), .3, 3.)
    native_detail = (l-low)*gain
    spread = np.sqrt(max(.04, check.ref_std**2-native_detail[use].var()))
    dst[..., 0] = (low-low[use].mean())*min(3., spread/max(.1, low[use].std())) + native_detail
    dst += check.mean-dst[use].mean(axis=0)
    return to_bgr(dst)


def nearby(base, box, mask, clean, protected, check):
    """Search translations in a bounded same-depth band; never copy another removal."""
    x,y,u,v = box
    yy, xx = np.where(mask)
    step = max(1, len(xx)//650)
    sy, sx = yy[::step], xx[::step]
    options = []
    for dy in (0, -28, 28, -56, 56, -90, 90, -130, 130):
        for dx in range(-720, 721, 24):
            if (abs(dx)+abs(dy) < 48 or x+dx < 0 or u+dx > base.shape[1] or
                    y+dy < 0 or v+dy > base.shape[0]):
                continue
            ay, ax = y+dy+sy, x+dx+sx
            if protected[ay,ax].any():
                continue
            coverage = float(clean[ay,ax].mean())
            if coverage >= .88:
                options.append((coverage - .00010*(abs(dx)+3*abs(dy)), dx, dy))
    for _,dx,dy in sorted(options, reverse=True)[:12]:
        ds = sl((x+dx,y+dy,u+dx,v+dy))
        if (protected[ds] & mask).any() or clean[ds][mask].mean() < .87:
            continue
        donor = match(base[ds], mask, check)
        yield donor, dict(shift=[dx,dy], donor_box=[x+dx,y+dy,u+dx,v+dy])


def row_donors(base, box, mask, blocked, row):
    """Warp one whole neighboring stall by its measured four photo endpoints."""
    x,y,u,v = box
    yy, xx = np.indices(mask.shape, dtype=np.float32)
    target = np.float32(row['target'])
    for donor in row['neighbors']:
        transform = cv.getPerspectiveTransform(target, np.float32(donor))
        coords = cv.perspectiveTransform(np.dstack((xx+x, yy+y)), transform)
        bx,by = coords[...,0],coords[...,1]
        bad = cv.remap(blocked, bx, by, cv.INTER_NEAREST, borderMode=cv.BORDER_CONSTANT, borderValue=1)
        if bad[mask].any():
            continue
        yield cv.remap(base, bx, by, cv.INTER_LINEAR), dict(target=target.tolist(), donor=donor)


def clone(image, base, mask, points, interval):
    """Map the same stripe's texture down its rectified axis and back to photo."""
    strip, coords = stripe_profiles(base, *points)
    n = strip.shape[1]
    lo, hi = [int(np.rint(f*(n-1))) for f in interval]
    if hi-lo < 10:
        return None
    xy = np.rint(coords[:,lo:hi]).astype(int)
    if mask[xy[:,:,1],xy[:,:,0]].any():
        return None
    donor = lab(strip[:,lo:hi])
    signal = donor - np.median(donor[[0,1,19,20]], axis=0)[None]
    if np.median(signal[8:13,:,0].max(axis=0)) < 4:
        return None
    src = lab(image)
    a,b = np.asarray(points, np.float32)
    length = np.linalg.norm(b-a)
    ux,uy = (b-a)/length
    yy,xx = np.indices(mask.shape, dtype=np.float32)
    along = (xx-a[0])*ux + (yy-a[1])*uy
    across = -(xx-a[0])*uy + (yy-a[1])*ux
    zone = (along >= 0) & (along <= length) & (abs(across) < 6) & mask
    if not zone.any():
        return None
    dest_strip, _ = stripe_profiles(image,*points)
    dest_lab = lab(dest_strip)
    pavement = np.median(dest_lab[[0,1,19,20]], axis=0)[None]
    axis = along[zone]*(n-1)/length
    span = hi-lo-1
    reflect = span-abs(axis%(2*span)-span)
    across_zone = across[zone]
    sample = lambda im, p, q: cv.remap(im, p.astype(np.float32).reshape(-1,1), q.astype(np.float32).reshape(-1,1), cv.INTER_LINEAR)[:,0]
    target = sample(pavement, axis, np.zeros_like(axis)) + sample(signal, reflect, across_zone+10)
    weight = np.clip((6-abs(across_zone))/2, 0, 1)[:,None]
    src[zone] = (1-weight)*src[zone] + weight*target
    changed = image.copy()
    changed[zone] = to_bgr(src)[zone]
    return changed
