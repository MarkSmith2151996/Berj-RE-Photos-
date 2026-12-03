"""RE-026 frozen conjunctive acceptance checks (SSIM is diagnostic only)."""
import cv2
import numpy as np

from .fakehole import band, dil, lab_l, paint, score

BANDS = {"grain_fine_ratio": (.6, 1.5), "grain_mid_ratio": (1.5, 4), "blotch_ratio": (4, 12)}


def continuity(image, hole, tracks):
    """Check a connected ridge from entry to exit (or supported termination).

    A track is (label, Nx2 pixel coordinates, polarity). Permit isolated gaps
    of at most two pixels; keep each test restricted to its own 7 px corridor.
    """
    l = lab_l(image)
    background = cv2.GaussianBlur(l, (0, 0), 4)
    rows = []
    for label, xy, polarity in tracks:
        trace = np.zeros(hole.shape, np.uint8)
        cv2.polylines(trace, [np.rint(xy).astype(np.int32)], False, 1, 1)
        core = trace.astype(bool) & hole
        if core.sum() < 4:
            continue
        zone = dil(trace, 3)
        ridge = ((l - background) * polarity >= (1.55 if polarity > 0 else 1.15)) & zone
        bridges = dil(ridge, 1) & zone
        _, labels = cv2.connectedComponents(bridges.astype(np.uint8), connectivity=8)
        ci = np.rint(xy).astype(int)
        valid = (ci[:, 0] >= 0) & (ci[:, 0] < hole.shape[1]) & (ci[:, 1] >= 0) & (ci[:, 1] < hole.shape[0])
        ci = ci[valid]
        hit = np.flatnonzero(hole[ci[:, 1], ci[:, 0]])
        if not len(hit):
            continue
        for run in np.split(hit, np.where(np.diff(hit) > 1)[0] + 1):
            if len(run) < 4:
                continue
            def labels_near(point):
                x, y = point
                local = labels[max(0, y-3):y+4, max(0, x-3):x+4]
                return set(np.unique(local)) - {0}
            first, last = run[0], run[-1]
            a = labels_near(ci[max(first-2, 0)])
            b = labels_near(ci[min(last+2, len(ci)-1)])
            rows.append({"track": label, "span_px": len(run), "connected": bool(a & b)})
    return rows


def verdict(values, *, expect_paint, structure_known=True):
    limits = {"grain_fine_ratio": (.85, 1.15), "grain_mid_ratio": (.85, 1.15),
              "blotch_ratio": (.80, 1.20), "tone_error_L": (0, 1.5), "seam_ratio": (0, 1.25)}
    if expect_paint:
        limits.update(paint_recall=(.8, 1), paint_precision=(.8, 1))
    failed = [k for k, (low, high) in limits.items()
              if values.get(k) is None or not low <= values[k] <= high]
    if not structure_known or any(not r["connected"] for r in values["continuity"]):
        failed.append("continuity")
    return {**values, "pass": not failed, "failed": failed}


def fake_score(truth, result, hole, tracks):
    expected = continuity(truth, hole, tracks)
    actual = continuity(result, hole, tracks)
    # Known physical/worn endpoints are not broken connections in the truth.
    check = [{**a, "truth_connected": e["connected"]} for e, a in zip(expected, actual, strict=True)]
    values = score(truth, result, hole)
    values["continuity"] = check
    adjudicated = verdict({**values, "continuity": [a for a in check if a["truth_connected"]]},
                         expect_paint=True, structure_known=any(a["truth_connected"] for a in check))
    return {**adjudicated, "continuity": check}


def real_score(image, edit, hole, excluded, traces, tracks, *, structure_known):
    """Compare body fill to clean same-depth ring; exclude known structure from texture."""
    l = lab_l(image)
    ring = dil(edit, 42) & ~dil(edit, 4) & ~excluded & ~dil(traces | paint(l), 4)
    yy, xx = np.where(hole)
    grid_y = np.arange(hole.shape[0])[:, None]
    ring &= (grid_y >= yy.min()) & (grid_y <= yy.max())
    inner = hole & ~dil(~hole, 4) & ~dil(traces, 4)
    inner &= ~excluded
    safe = dil(excluded, 7)
    ring &= ~safe
    inner &= ~safe
    out = {"ring_px": int(ring.sum()), "inner_px": int(inner.sum()),
           "continuity": continuity(image, edit, tracks)}
    def ratio(a, b):
        return float(a / b) if np.isfinite(a) and np.isfinite(b) and b > 1e-8 else None
    for name, (a, b) in BANDS.items():
        z = band(l, a, b)
        out[name] = ratio(z[inner].std(), z[ring].std()) if min(inner.sum(), ring.sum()) >= 40 else None
    support = ring.astype(np.float32)
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), 22)
    den = blur(support)
    use = inner & (den > .025)
    target = blur(l * support) / np.maximum(den, 1e-6)
    out["tone_supported_px"] = int(use.sum())
    out["tone_error_L"] = (float(np.abs(cv2.GaussianBlur(l, (0, 0), 8) - target)[use].mean())
                           if use.sum() >= max(40, inner.sum() * .25) else None)
    edge = dil(edit, 2) & ~(edit & ~dil(~edit, 2)) & ~dil(traces, 3) & ~safe
    g = np.hypot(cv2.Sobel(l, cv2.CV_32F, 1, 0), cv2.Sobel(l, cv2.CV_32F, 0, 1))
    out["seam_ratio"] = ratio(g[edge].mean(), g[ring].mean()) if edge.any() and ring.any() else None
    return verdict(out, expect_paint=False, structure_known=structure_known)
