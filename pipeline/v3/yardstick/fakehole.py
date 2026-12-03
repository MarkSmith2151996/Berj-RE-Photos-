"""Fake-hole test: cut a car-sized hole into EMPTY real pavement where the truth is known,
fill it with each candidate method, and score the fill against the truth.
Usage: python fakehole_test.py <photo> <out_dir> <cx> <cy> <half_w> <half_h> <donor_dx> [donor_dy]
Scores: paint recall/precision (did the hidden lines come back, in the right place),
grain ratios by band, tone error, structural similarity, and seam strength."""
import sys, json, os
import numpy as np, cv2

def lab_l(bgr): return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)[..., 0] * 100 / 255
def band(l, a, b): return cv2.GaussianBlur(l, (0, 0), a) - cv2.GaussianBlur(l, (0, 0), b)
def paint(l, t=4.0):
    med = cv2.medianBlur(np.clip(l * 2.55, 0, 255).astype(np.uint8), 31).astype(np.float32) / 2.55
    return (l - med) > t
def dil(m, r): return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))).astype(bool)
def ssim_map(a, b):
    c1, c2 = (0.01*100)**2, (0.03*100)**2; g = lambda x: cv2.GaussianBlur(x, (0, 0), 1.5)
    ma, mb = g(a), g(b); va, vb, cab = g(a*a)-ma*ma, g(b*b)-mb*mb, g(a*b)-ma*mb
    return ((2*ma*mb+c1)*(2*cab+c2))/((ma*ma+mb*mb+c1)*(va+vb+c2))

def tone_from_surroundings(img, hole, sigma=14):
    """Low-frequency colour inside the hole, estimated only from pixels outside it (normalized convolution)."""
    w = (~hole).astype(np.float32); f = img.astype(np.float32); out = None
    for s in (sigma * 8, sigma * 3, sigma):          # coarse first, finer scales overwrite where they have support
        den = cv2.GaussianBlur(w, (0, 0), s)
        est = np.dstack([cv2.GaussianBlur(f[..., c] * w, (0, 0), s) for c in range(3)]) / np.maximum(den, 1e-6)[..., None]
        conf = np.clip((den - 0.05) / 0.25, 0, 1)[..., None]
        out = est if out is None else out * (1 - conf) + est * conf
    return out

def paste_with_tone(img, donor, hole, sigma=14, feather=3):
    """Keep the donor's detail, take tone from the hole's real surroundings, feather the edge."""
    d = donor.astype(np.float32)
    detail = d - np.dstack([cv2.GaussianBlur(d[..., c], (0, 0), sigma) for c in range(3)])
    fill = tone_from_surroundings(img, hole, sigma) + detail
    a = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), feather)[..., None]
    a = np.where(hole[..., None], np.maximum(a, 0.999), a * 0)  # change nothing outside the hole
    return np.clip(img * (1 - a) + fill * a, 0, 255).astype(np.uint8)

def row_period(l, box, hole):
    """Shift (dx, dy) that maps one stall line onto the next, from the paint pattern around the hole."""
    x0, y0, x1, y1 = box; p = paint(l[y0:y1, x0:x1]).astype(np.float32); p[dil(hole, 3)[y0:y1, x0:x1]] = 0; p = cv2.GaussianBlur(p, (0, 0), 1.5)
    best = (0, 0, -1)
    for dy in range(14, 70):
        for dx in range(-25, 26):
            a = p[max(0, dy):, max(0, dx):p.shape[1]+min(0, dx)]; b = p[:p.shape[0]-dy, max(0, -dx):p.shape[1]-max(0, dx)]
            h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1]); a, b = a[:h, :w], b[:h, :w]
            s = float((a*b).sum() / (np.sqrt((a*a).sum()*(b*b).sum()) + 1e-6))
            if s > best[2]: best = (dx, dy, s)
    return best

def stall_copy(img, hole, period):
    dx, dy = period; H, W = hole.shape; donor = img.copy(); todo = hole.copy(); ys, xs = np.where(hole)
    for k in (1, -1, 2, -2, 3, -3, 4, -4):
        sy, sx = ys + k*dy, xs + k*dx
        ok = (sy >= 0) & (sy < H) & (sx >= 0) & (sx < W); ok[ok] &= ~hole[sy[ok], sx[ok]]
        ok &= todo[ys, xs]
        donor[ys[ok], xs[ok]] = img[sy[ok], sx[ok]]; todo[ys[ok], xs[ok]] = False
    return donor, int(todo.sum())

def score(truth, fill, hole):
    lt, lf = lab_l(truth), lab_l(fill); inner = hole & ~dil(~hole, 2)
    pt, pf = paint(lt) & hole, paint(lf) & hole
    r = {"paint_px_truth": int(pt.sum()), "paint_px_fill": int(pf.sum()),
         "paint_recall": round(float((pt & dil(pf, 2)).sum() / max(1, pt.sum())), 2),
         "paint_precision": round(float((pf & dil(pt, 2)).sum() / pf.sum()), 2) if pf.sum() else None}
    plain = inner & ~dil(paint(lt), 3) & ~dil(paint(lf), 3)
    for name, (a, b) in {"grain_fine": (0.6, 1.5), "grain_mid": (1.5, 4), "blotch": (4, 12)}.items():
        r[name + "_ratio"] = round(float(band(lf, a, b)[plain].std() / band(lt, a, b)[plain].std()), 2)
    r["tone_error_L"] = round(float(np.abs(cv2.GaussianBlur(lf, (0, 0), 8) - cv2.GaussianBlur(lt, (0, 0), 8))[inner].mean()), 2)
    r["ssim"] = round(float(ssim_map(lt, lf)[inner].mean()), 3)
    edge = dil(hole, 2) & ~(hole & ~dil(~hole, 2)); g = lambda l: np.hypot(cv2.Sobel(l, cv2.CV_32F, 1, 0), cv2.Sobel(l, cv2.CV_32F, 0, 1))
    r["seam_ratio"] = round(float(g(lf)[edge].mean() / g(lt)[edge].mean()), 2)
    return r

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]; cx, cy, hw, hh, ddx = map(int, sys.argv[3:8]); ddy = int(sys.argv[8]) if len(sys.argv) > 8 else 0
    full = cv2.imread(src); pad = 170; x0, y0 = cx - hw - pad, cy - hh - pad
    img = full[y0:cy + hh + pad, x0:cx + hw + pad].copy(); H, W = img.shape[:2]
    hole = np.zeros((H, W), np.uint8)   # car-like blob: body ellipse plus a shadow lobe
    cv2.ellipse(hole, (W//2, H//2), (hw, hh), -8, 0, 360, 1, -1); cv2.ellipse(hole, (W//2 - hw//3, H//2 + hh//2), (hw*2//3, hh*2//3), -8, 0, 360, 1, -1)
    hole = hole.astype(bool); l = lab_l(img)
    masked = img.copy(); masked[hole] = (255, 0, 255)
    res = {"hole_px": int(hole.sum()), "crop": [x0, y0, W, H]}
    fills = {}
    fills["telea_inpaint"] = cv2.inpaint(img, hole.astype(np.uint8)*255, 6, cv2.INPAINT_TELEA)
    lineless = np.roll(np.roll(img, -ddx, axis=1), -ddy, axis=0)                      # same-depth asphalt from the lane beside the row
    fills["asphalt_only (texture right, no lines)"] = paste_with_tone(img, lineless, hole)
    per = row_period(l, (0, 0, W, H), hole)
    if os.environ.get('FAKEHOLE_PERIOD'):   # supply the stall shift from a line fit instead of the built-in guess
        dx_, dy_ = map(int, os.environ['FAKEHOLE_PERIOD'].split(',')); per = (dx_, dy_, -1.0)
    res["row_period_dx_dy_score"] = [per[0], per[1], round(per[2], 2)]
    donor, unfilled = stall_copy(img, hole, per[:2]); res["stall_copy_unfilled_px"] = unfilled
    fills["neighbor_stall_copy (asphalt + line together)"] = paste_with_tone(img, donor, hole)
    for k, f in fills.items():
        assert np.array_equal(f[~dil(hole, 12)], img[~dil(hole, 12)]), "changed pixels far outside the hole"
        res[k] = score(img, f, hole)
    print(json.dumps(res, indent=1))
    tiles = [img, masked] + list(fills.values()); z = 2
    cv2.imwrite(out + "/fakehole_compare.jpg", cv2.convertScaleAbs(np.hstack([cv2.resize(t, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC) for t in tiles]), alpha=1.5), [cv2.IMWRITE_JPEG_QUALITY, 88])
