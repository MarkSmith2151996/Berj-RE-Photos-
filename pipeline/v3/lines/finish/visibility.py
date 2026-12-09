"""Visibility map: how clearly the photo sees the ground at every pixel.

2 = clear (open pavement), 1 = partly blocked (an object's edge margin, its shadow, the strip
along the lot edge), 0 = blocked (vehicles, people and other objects, poles, sign panels and
anything else in the keep mask, and everything outside the lot). Placement reads paint only
where the map is clear or partly blocked, and the review weighs clear areas above blocked ones.
All sizes are fractions of the photo width.
"""
import cv2 as cv
import numpy as np

BLOCKED, PARTLY, CLEAR = 0, 1, 2


def _disc(r):
    r = max(1, int(round(r)))
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def shadows(image, lot, objects, reach):
    """Pavement clearly darker than the pavement around it, touching an object: that object's shadow."""
    light = cv.cvtColor(image, cv.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    open_ = (lot & ~objects).astype(np.float32)
    k = int(reach * 6) | 1
    ref = cv.blur(light * open_, (k, k)) / np.maximum(cv.blur(open_, (k, k)), 1e-3)
    resid = (light - ref)[open_ > 0]
    mad = max(2., float(np.median(np.abs(resid - np.median(resid)))) * 1.4826)
    dark = ((light < ref - max(10., 2.5 * mad)) & lot & ~objects).astype(np.uint8)
    dark = cv.morphologyEx(dark, cv.MORPH_OPEN, _disc(reach * .15))
    n, lab = cv.connectedComponents(dark, connectivity=8)
    if n < 2: return np.zeros(lot.shape, bool)
    touch = cv.dilate(objects.astype(np.uint8), _disc(reach * .5)) > 0
    keep = np.zeros(n, bool); keep[np.unique(lab[touch & (lab > 0)])] = True; keep[0] = False
    out = keep[lab]
    # a shadow reaches about as far as its object is tall: never further than `reach` from it
    return out & (cv.dilate(objects.astype(np.uint8), _disc(reach * 2.5)) > 0)


def thin_parts(mask, width, share=.0045):
    """The parts of a mask thinner than `share` of the photo width (wires, guy lines)."""
    mask = mask.astype(bool)
    thick = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_OPEN, _disc(max(2., width * share * .5)))
    thick = (cv.dilate(thick, _disc(width * share * .35)) > 0) & mask
    return mask & ~thick


def build(image, lot, objects, keep, vehicle_margin=.0025, fixture_margin=.0015):
    """Per-pixel visibility (uint8: 0 blocked, 1 partly, 2 clear) and a short report.

    Margins are shares of the photo width. The map is worked out at reduced size (masks are never
    accurate to a pixel) and returned at full size.
    """
    H, W = lot.shape; f = max(1, W // 1760)
    small = lambda m: cv.resize(m.astype(np.uint8), (W // f, H // f), interpolation=cv.INTER_AREA) > 0
    objects, keep, lot_s = small(objects), small(keep), cv.resize(lot.astype(np.uint8), (W // f, H // f), interpolation=cv.INTER_NEAREST) > 0
    img = cv.resize(image, (W // f, H // f), interpolation=cv.INTER_AREA); w = W / f
    # a kept thing thinner than a stripe gap (an overhead wire) hides next to nothing: its own pixels are
    # "partly", with no margin, so the paint seen on both sides of it still counts as seen
    thin = thin_parts(keep, w); keep = keep & ~thin
    hard = (cv.dilate(objects.astype(np.uint8), _disc(w * vehicle_margin)) > 0) | \
           (cv.dilate(keep.astype(np.uint8), _disc(w * fixture_margin)) > 0)
    blocked = hard | ~lot_s
    band = (cv.dilate(objects.astype(np.uint8), _disc(w * vehicle_margin * 2.5)) > 0) | \
           (cv.dilate(keep.astype(np.uint8), _disc(w * fixture_margin * 2.5)) > 0) | thin
    edge = lot_s & ~(cv.erode(lot_s.astype(np.uint8), _disc(w * fixture_margin * 1.5)) > 0)
    shade = shadows(img, lot_s, objects | keep, w * .012)
    vis = np.full(lot_s.shape, CLEAR, np.uint8)
    vis[(band | edge | shade) & ~blocked] = PARTLY
    vis[blocked] = BLOCKED
    shadow_px = int((shade & ~blocked).sum()) * f * f
    vis = cv.resize(vis, (W, H), interpolation=cv.INTER_NEAREST)
    vis[~lot.astype(bool)] = BLOCKED
    lot = lot.astype(bool); area = max(1, int(lot.sum()))
    report = dict(lot_px=area, clear=round(float((vis[lot] == CLEAR).mean()), 4), partly=round(float((vis[lot] == PARTLY).mean()), 4),
                  blocked=round(float((vis[lot] == BLOCKED).mean()), 4), shadow_px=shadow_px,
                  margins_px=dict(vehicle=int(round(W * vehicle_margin)), fixture=int(round(W * fixture_margin))))
    return vis, report


def preview(image, vis, lot):
    """Colour picture of the map over the photo: green clear, amber partly blocked, red blocked (lot only)."""
    out = image.astype(np.float32)
    for value, col in ((CLEAR, (60, 200, 60)), (PARTLY, (0, 190, 255)), (BLOCKED, (40, 40, 230))):
        m = (vis == value) & lot
        out[m] = out[m] * .55 + np.array(col, np.float32) * .45
    out[~lot] *= .45
    return out.astype(np.uint8)


def share(vis, pts, level=CLEAR):
    """Share of the given photo points that are at least `level` visible (points off the frame count as blocked)."""
    q = np.rint(np.asarray(pts, float).reshape(-1, 2)).astype(int)
    if not len(q): return 0.
    h, w = vis.shape
    ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < w) & (q[:, 1] < h)
    hit = np.zeros(len(q), bool); hit[ok] = vis[q[ok, 1], q[ok, 0]] >= level
    return float(hit.mean())
