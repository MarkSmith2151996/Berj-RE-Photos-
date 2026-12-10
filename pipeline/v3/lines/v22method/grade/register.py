"""Register the v22 screenshot (``source.png``) to the county aerial.

SIFT on both images (the aerial first shrunk to about the screenshot's scale), Lowe ratio test,
RANSAC similarity (``cv.estimateAffinePartial2D``), then a homography fitted on the similarity's
inliers (``cv.findHomography``). The scale is found by a coarse search: a few aerial shrink factors
are tried, the best one gives a first similarity, and the match is redone with the aerial shrunk to
exactly the screenshot's scale.

Coordinates everywhere are pixel centres at integer positions (x right, y down): native screenshot
pixels on one side, full-resolution aerial pixels on the other. ``H_v22_to_aerial`` maps the first
to the second.

The ground landmarks of ``landmarks.json`` are a cross-check, not an input: each is projected with
the homography and a small warped screenshot patch around it is correlated with the aerial; the
offset of the correlation peak is that landmark's residual.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np

RATIO = 0.75                 # Lowe ratio test
SIM_THRESH_PX = 3.0          # similarity RANSAC threshold, px at screenshot scale
H_THRESH_PX = 1.0            # homography RANSAC threshold on the similarity inliers, px at screenshot scale (picks the ground plane over roofs)
COARSE_SCALES = (0.36, 0.415, 0.47)   # aerial shrink factors tried first (expected ~1/2.41 = 0.415)
LANDMARK_PATCH_FT = 12.      # half-size of the screenshot patch correlated around a landmark
LANDMARK_SEARCH_FT = 8.      # how far the correlation peak may move
HELD_OUT_PX = 5.             # held-out pairs: matches not used for H, residual below this (aerial px)
INDEP_SRC_UP = 2.            # independent check: screenshot enlarged by this ...
INDEP_RATIO = .8             # ... FLANN ratio test ...
INDEP_THRESH_PX = 3.         # ... MAGSAC threshold in full aerial px


def read_overhead(overhead_dir: str | Path) -> tuple[np.ndarray, dict]:
    """The aerial (BGR uint8) and its overhead.json."""
    d = Path(overhead_dir)
    meta = json.loads((d / 'overhead.json').read_text())
    img = cv.imread(str(d / 'overhead.png'), cv.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(d / 'overhead.png')
    return img, meta


def apply_h(H: np.ndarray, pts) -> np.ndarray:
    """Apply a 3x3 homography to an (N, 2) array of points."""
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H, np.float64).T
    return q[:, :2] / q[:, 2:3]


def _gray(bgr: np.ndarray) -> np.ndarray:
    return cv.cvtColor(bgr, cv.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr


def _sift(gray: np.ndarray):
    return cv.SIFT_create().detectAndCompute(gray, None)


def _ratio_matches(d1: np.ndarray, d2: np.ndarray, ratio: float = RATIO) -> list[tuple[int, int]]:
    """Index pairs (query in d1, train in d2) that pass Lowe's ratio test."""
    if d1 is None or d2 is None or len(d1) < 2 or len(d2) < 2:
        return []
    knn = cv.BFMatcher(cv.NORM_L2).knnMatch(d1, d2, k=2)
    return [(m.queryIdx, m.trainIdx) for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance]


def _shrink(gray: np.ndarray, s: float) -> tuple[np.ndarray, float, float]:
    """Shrink by about s; returns the image and the exact x/y factors used."""
    h, w = gray.shape[:2]
    nw, nh = max(8, int(round(w * s))), max(8, int(round(h * s)))
    return cv.resize(gray, (nw, nh), interpolation=cv.INTER_AREA), nw / w, nh / h


def _match_at(src_kp, src_desc, aerial_gray: np.ndarray, s: float) -> dict:
    """Match the screenshot to the aerial shrunk by ``s``; similarity RANSAC in the shrunk frame."""
    small, sx, sy = _shrink(aerial_gray, s)
    kp, desc = _sift(small)
    pairs = _ratio_matches(src_desc, desc)
    out = dict(scale_tried=s, keypoints_aerial=len(kp), ratio_matches=len(pairs), inliers=0)
    if len(pairs) < 4:
        return out
    a = np.float64([src_kp[i].pt for i, _ in pairs])
    b_small = np.float64([kp[j].pt for _, j in pairs])
    sim, mask = cv.estimateAffinePartial2D(a, b_small, method=cv.RANSAC, ransacReprojThreshold=SIM_THRESH_PX,
                                           maxIters=20000, confidence=0.999)
    if sim is None:
        return out
    inl = mask.ravel().astype(bool)
    b_full = np.c_[(b_small[:, 0] + .5) / sx - .5, (b_small[:, 1] + .5) / sy - .5]
    out.update(inliers=int(inl.sum()), sim_small=sim, src=a, dst=b_full, sim_inliers=inl, sx=sx, sy=sy)
    return out


def _similarity_full(sim_small: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """The shrunk-frame similarity as a 3x3 map native -> full aerial."""
    return _small_to_full(sx, sy) @ np.vstack([sim_small, [0, 0, 1.]])


def _small_to_full(sx: float, sy: float) -> np.ndarray:
    """3x3 map from a shrunk aerial's pixel centres to the full aerial's."""
    return np.array([[1 / sx, 0, .5 / sx - .5], [0, 1 / sy, .5 / sy - .5], [0, 0, 1.]])


GUIDED_RADIUS_PX = 6.        # guided matching: candidate keypoints within this many native px of the prediction
GUIDED_RATIO = 0.85          # ratio test among those local candidates only


def _guided(src_kp, src_desc, aerial_gray: np.ndarray, A: np.ndarray, size: tuple[int, int]) -> dict:
    """Second pass: warp the aerial into the screenshot frame with the current map ``A`` (native -> aerial),
    then match each screenshot keypoint only against aerial keypoints near where ``A`` predicts it.

    Far fewer distractors than a whole-aerial match, so many more true pairs pass the ratio test.
    Returns native points and their full-aerial positions.
    """
    scale = math.sqrt(abs(np.linalg.det(A[:2, :2])))
    small, sx, sy = _shrink(aerial_gray, 1. / scale)
    A_small = np.linalg.inv(_small_to_full(sx, sy)) @ A          # native -> shrunk aerial
    warped = cv.warpPerspective(small, np.linalg.inv(A_small), size, flags=cv.INTER_LINEAR)
    kp, desc = _sift(warped)
    if desc is None or src_desc is None:
        return dict(src=np.zeros((0, 2)), dst=np.zeros((0, 2)))
    wpts = np.float64([k.pt for k in kp])
    spts = np.float64([k.pt for k in src_kp])
    pairs = []
    for i, p in enumerate(spts):
        near = np.flatnonzero(np.hypot(*(wpts - p).T) < GUIDED_RADIUS_PX)
        if len(near) == 0:
            continue
        dist = np.linalg.norm(desc[near] - src_desc[i], axis=1)
        o = np.argsort(dist)
        if len(o) == 1 or dist[o[0]] < GUIDED_RATIO * dist[o[1]]:
            pairs.append((i, int(near[o[0]])))
    a = spts[[i for i, _ in pairs]] if pairs else np.zeros((0, 2))
    w_native = wpts[[j for _, j in pairs]] if pairs else np.zeros((0, 2))
    return dict(src=a, dst=apply_h(A, w_native) if len(w_native) else w_native, candidates=len(pairs))


def _pct(v: np.ndarray, q: float) -> float | None:
    return float(np.percentile(v, q)) if len(v) else None


def register(source_bgr: np.ndarray, aerial_bgr: np.ndarray, pixel_ft: float,
             scales: tuple[float, ...] = COARSE_SCALES) -> dict:
    """Find ``H_v22_to_aerial`` and its statistics (see module docstring)."""
    src_gray, aer_gray = _gray(source_bgr), _gray(aerial_bgr)
    src_kp, src_desc = _sift(src_gray)
    coarse = [_match_at(src_kp, src_desc, aer_gray, s) for s in scales]
    best = max(coarse, key=lambda r: r['inliers'])
    if best['inliers'] < 6:
        raise RuntimeError(f'registration failed: {[(c["scale_tried"], c["inliers"]) for c in coarse]}')
    sim0 = _similarity_full(best['sim_small'], best['sx'], best['sy'])
    scale0 = math.sqrt(abs(np.linalg.det(sim0[:2, :2])))
    final = _match_at(src_kp, src_desc, aer_gray, 1. / scale0)       # aerial at the screenshot's own scale
    if final['inliers'] < best['inliers']:
        final = best
    sim1 = _similarity_full(final['sim_small'], final['sx'], final['sy'])
    shrink = final['sx']
    h, w = src_gray.shape
    g = _guided(src_kp, src_desc, aer_gray, sim1, (w, h))
    guided_used = len(g['src']) >= max(8, final['inliers'])
    if guided_used:
        a, b = g['src'], g['dst']
        A_scale = math.sqrt(abs(np.linalg.det(sim1[:2, :2])))
        sim_g, m = cv.estimateAffinePartial2D(a, b, method=cv.RANSAC, ransacReprojThreshold=SIM_THRESH_PX * A_scale,
                                              maxIters=20000, confidence=0.999)
        inl = m.ravel().astype(bool)
        sim = np.vstack([sim_g, [0, 0, 1.]])
        shrink = 1. / A_scale
    else:
        a, b, inl = final['src'], final['dst'], final['sim_inliers']
        sim = sim1
    H, hmask = cv.findHomography(a[inl], b[inl], cv.RANSAC, H_THRESH_PX / shrink)
    hin = hmask.ravel().astype(bool)
    H, _ = cv.findHomography(a[inl][hin], b[inl][hin], 0)       # least squares on the final inliers
    H = H / H[2, 2]
    src_in, dst_in = a[inl][hin], b[inl][hin]
    used = np.zeros(len(a), bool); used[np.flatnonzero(inl)[hin]] = True
    err_out = np.linalg.norm(apply_h(H, a[~used]) - b[~used], axis=1)
    near = err_out[err_out < HELD_OUT_PX]
    err_aer = np.linalg.norm(apply_h(H, src_in) - dst_in, axis=1)
    err_src = np.linalg.norm(apply_h(np.linalg.inv(H), dst_in) - src_in, axis=1)
    err_sim = np.linalg.norm(apply_h(sim, src_in) - dst_in, axis=1)
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    J = _jacobian(H, c)
    return dict(
        H_v22_to_aerial=H.tolist(),
        similarity_v22_to_aerial=sim.tolist(),
        source_size=[w, h],
        pixel_ft=pixel_ft,
        coarse_search=[dict(scale_tried=r['scale_tried'], ratio_matches=r['ratio_matches'], inliers=r['inliers'])
                       for r in coarse],
        final_shrink=final['sx'],
        ratio_matches=final['ratio_matches'],
        whole_aerial_similarity_inliers=final['inliers'],
        guided_pairs=len(g['src']),
        guided_used=bool(guided_used),
        similarity_inliers=int(inl.sum()),
        inliers=int(hin.sum()),
        scale_aerial_px_per_native_px=float(math.sqrt(abs(np.linalg.det(sim[:2, :2])))),
        rotation_deg=float(math.degrees(math.atan2(sim[1, 0], sim[0, 0]))),
        homography_scale_at_centre=float(math.sqrt(abs(np.linalg.det(J)))),
        homography_rotation_at_centre_deg=float(math.degrees(math.atan2(J[1, 0] - J[0, 1], J[0, 0] + J[1, 1]))),
        homography_anisotropy=_anisotropy(J),
        reprojection=dict(
            native_px=dict(median=_pct(err_src, 50), p90=_pct(err_src, 90), max=_pct(err_src, 100)),
            aerial_px=dict(median=_pct(err_aer, 50), p90=_pct(err_aer, 90), max=_pct(err_aer, 100)),
            ft=dict(median=_pct(err_aer * pixel_ft, 50), p90=_pct(err_aer * pixel_ft, 90),
                    max=_pct(err_aer * pixel_ft, 100)),
            similarity_only_aerial_px=dict(median=_pct(err_sim, 50), p90=_pct(err_sim, 90))),
        reprojection_note=f'reprojection is on the homography\'s own inliers (RANSAC threshold {H_THRESH_PX} native px), '
                          'so it cannot exceed that threshold; see held_out and independent_check',
        held_out=dict(rule=f'candidate pairs NOT used to fit H whose residual is below {HELD_OUT_PX} aerial px; every '
                           'pair under the RANSAC threshold was used, so this set is biased upward (near-misses); '
                           'independent_check is the unbiased residual',
                      candidates_not_used=int((~used).sum()), within=int(len(near)),
                      aerial_px=dict(median=_pct(near, 50), p90=_pct(near, 90), max=_pct(near, 100)),
                      ft=dict(median=_pct(near * pixel_ft, 50), p90=_pct(near * pixel_ft, 90))),
        inlier_points=dict(native=src_in.round(3).tolist(), aerial=dst_in.round(3).tolist()),
    )


def independent_check(H: np.ndarray, source_bgr: np.ndarray, aerial_bgr: np.ndarray, pixel_ft: float,
                      margin_px: int = 400) -> dict:
    """Residual of H on matches found by a different detector setup (not used to fit H).

    CLAHE on both images, the screenshot enlarged x2 and the aerial (cropped around H's footprint
    with a wide margin) shrunk to the same scale, SIFT, FLANN ratio 0.8, then a MAGSAC homography at
    3 aerial px: its inliers are an independent match set. Reports H's residual on them and how far
    H and the independent homography differ over the screenshot.
    """
    H = np.asarray(H, np.float64)
    h, w = source_bgr.shape[:2]
    fp = apply_h(H, [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    x0, y0 = np.maximum(0, np.floor(fp.min(0) - margin_px).astype(int))
    x1, y1 = np.ceil(fp.max(0) + margin_px).astype(int)
    crop = aerial_bgr[y0:y1, x0:x1]
    scale = math.sqrt(abs(np.linalg.det(_jacobian(H, np.array([(w - 1) / 2, (h - 1) / 2])))))
    s_aer = INDEP_SRC_UP / scale
    clahe = cv.createCLAHE(2.0, (8, 8))
    S = clahe.apply(cv.resize(_gray(source_bgr), None, fx=INDEP_SRC_UP, fy=INDEP_SRC_UP, interpolation=cv.INTER_CUBIC))
    A = clahe.apply(cv.resize(_gray(crop), None, fx=s_aer, fy=s_aer, interpolation=cv.INTER_AREA))
    sift = cv.SIFT_create(nfeatures=40000)
    k1, d1 = sift.detectAndCompute(S, None); k2, d2 = sift.detectAndCompute(A, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return dict(error='too few keypoints')
    knn = cv.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=100)).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < INDEP_RATIO * n.distance]
    if len(good) < 8:
        return dict(error='too few matches', ratio_matches=len(good))
    p1 = (np.float64([k1[g.queryIdx].pt for g in good]) + .5) / INDEP_SRC_UP - .5
    p2 = (np.float64([k2[g.trainIdx].pt for g in good]) + .5) / s_aer - .5 + [x0, y0]
    Hi, mask = cv.findHomography(p1, p2, cv.USAC_MAGSAC, INDEP_THRESH_PX, maxIters=100000, confidence=0.9999)
    if Hi is None:
        return dict(error='no independent homography', ratio_matches=len(good))
    inl = mask.ravel().astype(bool)
    e = np.linalg.norm(apply_h(H, p1[inl]) - p2[inl], axis=1)
    e_own = np.linalg.norm(apply_h(Hi, p1[inl]) - p2[inl], axis=1)
    g = np.stack(np.meshgrid(np.linspace(0, w - 1, 23), np.linspace(0, h - 1, 14)), -1).reshape(-1, 2)
    dH = np.linalg.norm(apply_h(H, g) - apply_h(Hi, g), axis=1)
    return dict(method='CLAHE, screenshot x2, aerial at the same scale, SIFT, FLANN ratio 0.8, MAGSAC 3 aerial px',
                ratio_matches=len(good), inliers=int(inl.sum()),
                residual_of_H_aerial_px=dict(median=_pct(e, 50), p90=_pct(e, 90), max=_pct(e, 100)),
                residual_of_H_ft=dict(median=_pct(e * pixel_ft, 50), p90=_pct(e * pixel_ft, 90)),
                residual_of_independent_H_aerial_px=dict(median=_pct(e_own, 50), p90=_pct(e_own, 90)),
                H_vs_independent_H_over_screenshot_aerial_px=dict(median=_pct(dH, 50), p90=_pct(dH, 90), max=_pct(dH, 100)),
                H_vs_independent_H_over_screenshot_ft=dict(median=_pct(dH * pixel_ft, 50), p90=_pct(dH * pixel_ft, 90),
                                                          max=_pct(dH * pixel_ft, 100)))


def _jacobian(H: np.ndarray, p: np.ndarray, eps: float = .5) -> np.ndarray:
    """Local 2x2 Jacobian of a homography at point p (central differences)."""
    cols = []
    for d in (np.array([eps, 0.]), np.array([0., eps])):
        cols.append((apply_h(H, p + d) - apply_h(H, p - d))[0] / (2 * eps))
    return np.array(cols).T


def _anisotropy(J: np.ndarray) -> float:
    """Ratio of the larger to the smaller singular value of the local Jacobian (1 = no shear/stretch)."""
    s = np.linalg.svd(J, compute_uv=False)
    return float(s[0] / max(s[1], 1e-12))


def landmark_residuals(H: np.ndarray, source_bgr: np.ndarray, aerial_bgr: np.ndarray, landmarks: list[dict],
                       pixel_ft: float, patch_ft: float = LANDMARK_PATCH_FT,
                       search_ft: float = LANDMARK_SEARCH_FT) -> list[dict]:
    """For each landmark: project it, correlate a warped screenshot patch with the aerial, report the offset.

    The residual (dx, dy) is where the screenshot's pattern around the landmark is actually found in
    the aerial minus where the homography puts it, in aerial px and ft. ``score`` is the normalised
    correlation at the peak; below ~0.5 the residual is not trustworthy (changed cars, repeated lines).
    """
    H = np.asarray(H, np.float64)
    rt = int(round(patch_ft / pixel_ft)); rs = int(round(search_ft / pixel_ft))
    src_g = _gray(source_bgr).astype(np.float32)
    aer_g = _gray(aerial_bgr)
    out = []
    for lm in landmarks:
        p = np.asarray(lm['point_native_xy'], np.float64)
        q = apply_h(H, p)[0]
        cx, cy = int(round(q[0])), int(round(q[1]))
        x0, y0 = cx - rt, cy - rt
        T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.]]) @ H
        tmpl = cv.warpPerspective(src_g, T, (2 * rt + 1, 2 * rt + 1), flags=cv.INTER_LINEAR)
        sx0, sy0 = cx - rt - rs, cy - rt - rs
        n = 2 * (rt + rs) + 1
        if sx0 < 0 or sy0 < 0 or sx0 + n > aer_g.shape[1] or sy0 + n > aer_g.shape[0]:
            out.append(dict(id=lm['id'], elevation_plane=lm.get('elevation_plane'), projected_aerial_px=q.tolist(),
                            error='outside aerial'))
            continue
        search = aer_g[sy0:sy0 + n, sx0:sx0 + n].astype(np.float32)
        r = cv.matchTemplate(search, tmpl, cv.TM_CCOEFF_NORMED)
        _, peak, _, (px_, py_) = cv.minMaxLoc(r)
        fx, fy = _subpixel(r, px_, py_)
        dx, dy = fx - rs, fy - rs
        out.append(dict(id=lm['id'], kind=lm.get('kind'), elevation_plane=lm.get('elevation_plane'),
                        native_xy=p.tolist(), projected_aerial_px=[round(float(q[0]), 2), round(float(q[1]), 2)],
                        dx_px=round(float(dx), 2), dy_px=round(float(dy), 2),
                        residual_px=round(float(math.hypot(dx, dy)), 2),
                        residual_ft=round(float(math.hypot(dx, dy) * pixel_ft), 2),
                        residual_native_px=round(float(math.hypot(dx, dy) / math.sqrt(abs(np.linalg.det(_jacobian(H, p))))), 2),
                        score=round(float(peak), 3),
                        at_search_edge=bool(px_ in (0, r.shape[1] - 1) or py_ in (0, r.shape[0] - 1))))
    return out


def _subpixel(r: np.ndarray, x: int, y: int) -> tuple[float, float]:
    """Parabolic sub-pixel refinement of a correlation peak."""
    def f(a, b, c):
        d = a - 2 * b + c
        return 0. if abs(d) < 1e-12 else .5 * (a - c) / d
    fx = x + (f(r[y, x - 1], r[y, x], r[y, x + 1]) if 0 < x < r.shape[1] - 1 else 0.)
    fy = y + (f(r[y - 1, x], r[y, x], r[y + 1, x]) if 0 < y < r.shape[0] - 1 else 0.)
    return float(fx), float(fy)


def footprint(H: np.ndarray, source_size: tuple[int, int], n_per_edge: int = 16) -> np.ndarray:
    """The screenshot's outer border (pixel edges) mapped into the aerial, as a closed-ring polygon."""
    w, h = source_size
    xs = np.linspace(-.5, w - .5, n_per_edge); ys = np.linspace(-.5, h - .5, n_per_edge)
    ring = np.r_[np.c_[xs, np.full_like(xs, -.5)], np.c_[np.full_like(ys, w - .5), ys],
                 np.c_[xs[::-1], np.full_like(xs, h - .5)], np.c_[np.full_like(ys, -.5), ys[::-1]]]
    return apply_h(H, ring)


def summarise_landmarks(res: list[dict], min_score: float = .5) -> dict:
    """Median/p90 landmark residuals in ft for ground points with a usable correlation.

    Below a peak score of ~0.5 the peak is unreliable on Fraser: parked cars changed between the two
    images, and along repeated stall lines the correlation can lock one pattern step off.
    """
    good = [r for r in res if 'residual_ft' in r and r['elevation_plane'] == 'ground' and r['score'] >= min_score
            and not r['at_search_edge']]
    v = np.array([r['residual_ft'] for r in good])
    return dict(ground_used=len(good), ground_total=sum(r.get('elevation_plane') == 'ground' for r in res),
                min_score=min_score, median_ft=_pct(v, 50), p90_ft=_pct(v, 90), max_ft=_pct(v, 100))


def save(reg: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(reg, indent=1))


def load(path: str | Path) -> dict:
    reg = json.loads(Path(path).read_text())
    reg['H_v22_to_aerial'] = np.asarray(reg['H_v22_to_aerial'], np.float64).tolist()
    return reg


def run(v22_dir: str | Path, overhead_dir: str | Path, aerial_bgr: np.ndarray | None = None,
        meta: dict | None = None) -> dict:
    """Register, then add the landmark cross-check and the aerial footprint; returns the registration dict."""
    v22_dir = Path(v22_dir)
    if aerial_bgr is None or meta is None:
        aerial_bgr, meta = read_overhead(overhead_dir)
    src = cv.imread(str(v22_dir / 'source.png'), cv.IMREAD_COLOR)
    reg = register(src, aerial_bgr, float(meta['pixel_ft']))
    H = np.asarray(reg['H_v22_to_aerial'])
    lms = json.loads((v22_dir / 'landmarks.json').read_text())['landmarks']
    res = landmark_residuals(H, src, aerial_bgr, lms, float(meta['pixel_ft']))
    reg['landmarks'] = res
    reg['landmarks_summary'] = summarise_landmarks(res)
    reg['independent_check'] = independent_check(H, src, aerial_bgr, float(meta['pixel_ft']))
    reg['footprint_aerial_px'] = footprint(H, tuple(reg['source_size'])).round(2).tolist()
    reg['overhead'] = dict(to_feet=meta['to_feet'], pixel_ft=meta['pixel_ft'], size=meta.get('size'))
    return reg
