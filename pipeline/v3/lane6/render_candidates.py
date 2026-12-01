"""Create A/B/C mask-contained Fraser candidates and review evidence."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np


def read(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(path)
    return image


def alpha_inside(mask: np.ndarray, erosion: int = 1, feather: float = 1.2) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    if erosion:
        binary = cv2.erode(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erosion * 2 + 1, erosion * 2 + 1)))
    soft = cv2.GaussianBlur(binary.astype(np.float32), (0, 0), feather)
    return np.clip(soft, 0, 1) * (mask > 0)


def paste(base: np.ndarray, candidate: np.ndarray, mask: np.ndarray, erosion: int = 1) -> tuple[np.ndarray, int]:
    alpha = alpha_inside(mask, erosion)[..., None]
    out = np.uint8(np.clip(base.astype(np.float32) * (1 - alpha) + candidate.astype(np.float32) * alpha, 0, 255))
    return out, int(np.count_nonzero(alpha[..., 0] > 0))


def color_match(candidate: np.ndarray, source: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """Robustly match candidate crop's non-edit context to source crop in Lab."""
    cand = cv2.cvtColor(candidate, cv2.COLOR_BGR2LAB).astype(np.float32)
    src = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
    background = mask == 0
    if int(background.sum()) < 100:
        raise ValueError("not enough unmasked pixels for color matching")
    details = []
    for channel in range(3):
        a = cand[..., channel][background]
        b = src[..., channel][background]
        ma, mb = float(np.median(a)), float(np.median(b))
        sa = float(np.median(np.abs(a - ma)) * 1.4826 + 1e-3)
        sb = float(np.median(np.abs(b - mb)) * 1.4826 + 1e-3)
        scale = float(np.clip(sb / sa, 0.8, 1.25))
        cand[..., channel] = np.clip((cand[..., channel] - ma) * scale + mb, 0, 255)
        details.append({"channel": channel, "source_median": mb, "candidate_median": ma, "scale": scale})
    result = cv2.cvtColor(np.uint8(cand), cv2.COLOR_LAB2BGR)
    return result, {"method": "outside-mask robust median/MAD Lab match", "channels": details}


def crop_box(image: np.ndarray, box: list[int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return image[y0:y1, x0:x1]


def metric_crop(image: np.ndarray) -> dict:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {"laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "mean_bgr": [float(x) for x in cv2.mean(image)[:3]]}


def main(shared: Path) -> dict:
    out = shared / "v3" / "fraser" / "lane6"
    base = read(shared / "RE-002" / "V1.png")
    daylight = shared / "RE-005" / "fresh-base" / "lighting-registered.png"
    orig = shared / "RE-005" / "fresh-base" / "original.jpg"
    wmask = read(out / "windows_mask.png", cv2.IMREAD_GRAYSCALE)
    gmask = read(out / "glass_mask.png", cv2.IMREAD_GRAYSCALE)
    lmask = read(out / "lamps_mask.png", cv2.IMREAD_GRAYSCALE)
    masks = {"windows": wmask, "glass": gmask, "lamps": lmask}
    h, w = base.shape[:2]

    # A: execute the RE-005 source-guided Lab transfer, then retain its effect
    # only inside verified window/glass masks with an inward-only feather.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from finish_v2 import finish
    raw_a = out / "guided_candidate_raw.png"
    finish(shared / "RE-002" / "V1.png", daylight, shared / "RE-002" / "V1.png", raw_a,
           grade_strength=0.0, daylight_lights=False)
    guided = read(raw_a)
    a_full = base.copy()
    a_full, _ = paste(a_full, guided, cv2.bitwise_or(wmask, gmask), erosion=1)
    cv2.imwrite(str(out / "candidate_A.png"), a_full, [cv2.IMWRITE_PNG_COMPRESSION, 2])

    # C: attenuate warm halo color/luminance toward local scene context, only
    # inside lamp pixels. A blurred local context avoids painting new geometry.
    inpainted = cv2.inpaint(base, lmask, 9, cv2.INPAINT_TELEA)
    c_full = base.copy()
    alpha_c = alpha_inside(lmask, erosion=0, feather=1.4)[..., None] * 0.50
    c_full = np.uint8(np.clip(base.astype(np.float32) * (1 - alpha_c) + inpainted.astype(np.float32) * alpha_c, 0, 255))
    cv2.imwrite(str(out / "candidate_C.png"), c_full, [cv2.IMWRITE_PNG_COMPRESSION, 2])

    zones = {
        "apartments": [3258, 1452, 4367, 1800],
        "dentist": [4673, 1994, 5269, 2291],
        "front_building": [676, 2255, 1742, 2611],
        "main_strip": [180, 1950, 2600, 2600],
    }
    region_masks = {
        "apartments": wmask.copy(), "dentist": wmask.copy(),
        "front_building": wmask.copy(), "main_strip": gmask.copy(),
    }
    for name, box in zones.items():
        x0, y0, x1, y1 = box
        selected = region_masks[name]
        keep = np.zeros_like(selected)
        keep[y0:y1, x0:x1] = selected[y0:y1, x0:x1]
        region_masks[name] = keep
        path = out / "region_masks" / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), keep, [cv2.IMWRITE_PNG_COMPRESSION, 2])

    reg_name = {"front_building": "B_registered_front_building_context.png"}
    candidate_stats = {}
    for name, box in zones.items():
        source_crop = crop_box(base, box)
        registered_path = out / reg_name.get(name, f"B_registered_{name}.png")
        candidate = read(registered_path)
        local_mask = crop_box(region_masks[name], box)
        matched, match_stats = color_match(candidate, source_crop, local_mask)
        full = base.copy()
        x0, y0, x1, y1 = box
        full_crop = source_crop.copy()
        full_crop, active = paste(full_crop, matched, local_mask, erosion=1)
        full[y0:y1, x0:x1] = full_crop
        cv2.imwrite(str(out / f"candidate_B_{name}.png"), full, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        candidate_stats[name] = {"bbox": box, "active_mask_pixels": int((local_mask > 0).sum()),
                                 "paste_pixels": active, "color_match": match_stats}

    # Exact containment checks, including the authored sign/text guard.
    sign_guard = read(shared / "RE-007" / "masks" / "semantic-signs.png", cv2.IMREAD_GRAYSCALE) > 0
    glyph_guard = read(shared / "RE-007" / "sign-glyphs.png", cv2.IMREAD_GRAYSCALE) > 0
    sign_guard |= glyph_guard
    authorized = (wmask > 0) | (gmask > 0) | (lmask > 0)
    files = {"A": out / "candidate_A.png", "C": out / "candidate_C.png"}
    files.update({f"B_{name}": out / f"candidate_B_{name}.png" for name in zones})
    identity = {}
    for name, path in files.items():
        image = read(path)
        changed = np.any(image != base, axis=2)
        identity[name] = {"changed_pixels": int(changed.sum()),
                          "changed_outside_authorized": int((changed & ~authorized).sum()),
                          "changed_sign_or_text": int((changed & sign_guard).sum())}

    scorecard = {}
    site_masks = {name: region_masks[name] for name in zones}
    site_masks["field_lamps"] = lmask
    candidate_for = {"apartments": files["B_apartments"], "dentist": files["B_dentist"],
                     "front_building": files["B_front_building"], "main_strip": files["B_main_strip"],
                     "field_lamps": files["C"]}
    for site, mask in site_masks.items():
        y, x = np.where(mask > 0)
        if not len(x):
            scorecard[site] = {"status": "empty_mask"}
            continue
        box = [max(0, int(x.min())-6), max(0, int(y.min())-6), min(w, int(x.max())+7), min(h, int(y.max())+7)]
        cut = crop_box(mask, box) > 0
        results = {"bbox": box, "mask_pixels": int(cut.sum()), "V1": metric_crop(crop_box(base, box))}
        results["A"] = metric_crop(crop_box(a_full, box))
        results["candidate"] = metric_crop(crop_box(read(candidate_for[site]), box))
        results["A_mean_abs_delta_inside_mask"] = float(np.abs(a_full.astype(np.int16)-base.astype(np.int16))[mask>0].mean())
        cand = read(candidate_for[site])
        results["candidate_mean_abs_delta_inside_mask"] = float(np.abs(cand.astype(np.int16)-base.astype(np.int16))[mask>0].mean())
        scorecard[site] = results

    # 100%-scale crops and randomized blind panel order (key retained separately).
    blind_key = {}
    review_files = []
    variants = {"V1": base, "A": a_full, "B_apartments": read(files["B_apartments"]),
                "B_dentist": read(files["B_dentist"]), "B_front_building": read(files["B_front_building"]),
                "B_main_strip": read(files["B_main_strip"]), "C": c_full}
    for site, box in zones.items():
        order = ["V1", "A", "B_" + site]
        if site == "front_building":
            order = ["V1", "A", "B_front_building"]
        if site == "main_strip":
            order = ["V1", "A", "B_main_strip"]
        if site == "apartments":
            order = ["A", "B_apartments", "V1"]
        if site == "dentist":
            order = ["B_dentist", "V1", "A"]
        strips = []
        labeled = []
        for panel, key in enumerate(order, 1):
            crop = crop_box(variants[key], box).copy()
            cv2.rectangle(crop, (0, 0), (max(1, crop.shape[1]), 28), (25, 25, 25), -1)
            cv2.putText(crop, str(panel), (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            strips.append(crop)
            raw = crop_box(variants[key], box)
            labeled.append(raw)
        blind = np.concatenate(strips, axis=1)
        path = out / f"blind_{site}.jpg"
        cv2.imwrite(str(path), blind, [cv2.IMWRITE_JPEG_QUALITY, 96])
        review = np.concatenate([crop_box(variants[key], box) for key in ("V1", "A", "B_"+site)], axis=1)
        cv2.imwrite(str(out / f"crop_{site}_100pct.png"), review, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        blind_key[site] = {str(i+1): key for i, key in enumerate(order)}
        review_files.append(str(path))

    f3 = [1014, 1416, 2492, 1733]
    crop3 = np.concatenate([crop_box(base, f3), crop_box(c_full, f3)], axis=1)
    cv2.imwrite(str(out / "crop_field_lamps_100pct.png"), crop3, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    cv2.imwrite(str(out / "blind_field_lamps.jpg"), crop3, [cv2.IMWRITE_JPEG_QUALITY, 96])
    blind_key["field_lamps"] = {"1": "V1", "2": "C"}
    (out / "blind_key.json").write_text(json.dumps(blind_key, indent=2) + "\n")
    metrics = {"frame": [w, h], "authorized_mask_pixels": int(authorized.sum()), "identity": identity,
               "scorecard": scorecard, "b_candidates": candidate_stats,
               "imagegen_calls": json.loads((out / "imagegen_receipts.json").read_text()),
               "vision_sheet_paths": review_files + [str(out / "blind_field_lamps.jpg")],
               "selection": "pending blind review"}
    (out / "candidate_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({"authorized_mask_pixels": metrics["authorized_mask_pixels"], "identity": identity,
                      "site_mask_pixels": {k: int(v.sum()) for k, v in site_masks.items()},
                      "review_sheets": metrics["vision_sheet_paths"]}))
    return metrics


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: render_candidates.py SHARED_PROJECT_ROOT")
    main(Path(sys.argv[1]))
