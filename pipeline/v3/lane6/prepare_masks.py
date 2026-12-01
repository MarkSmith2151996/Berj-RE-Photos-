"""Build auditable lighting masks from retained Fraser SAM/ADE and vision evidence."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

FRAME = (5280, 3956)


def image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    value = cv2.imread(str(path), flags)
    if value is None:
        raise FileNotFoundError(path)
    if value.shape[:2] != (FRAME[1], FRAME[0]):
        raise ValueError(f"unexpected full-frame size for {path}: {value.shape}")
    return value


def write_mask(path: Path, mask: np.ndarray) -> None:
    result = (mask > 0).astype(np.uint8) * 255
    if not cv2.imwrite(str(path), result, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise OSError(path)


def main(exchange: Path, old: Path, base_path: Path) -> dict:
    exchange.mkdir(parents=True, exist_ok=True)
    out = exchange / "lane6"
    out.mkdir(parents=True, exist_ok=True)
    base = image(base_path)
    original = image(old)
    h, w = base.shape[:2]
    # The task's RE-007 masks live beside v3/; derive the stable shared root.
    shared_root = exchange.parents[1]
    lane2_keep = exchange / "lane2" / "keep_mask.png"
    keep_path = lane2_keep if lane2_keep.exists() else exchange / "standin" / "keep_mask.png"
    keep = image(keep_path, cv2.IMREAD_GRAYSCALE) > 0
    zones_file = shared_root / "RE-007" / "protection" / "mask-zones.json"
    zones = json.loads(zones_file.read_text())["zones"]
    seed_path = shared_root / "RE-007" / "masks" / "semantic-glass.png"
    seeds = image(seed_path, cv2.IMREAD_GRAYSCALE) > 0
    signs = image(shared_root / "RE-007" / "masks" / "semantic-signs.png", cv2.IMREAD_GRAYSCALE) > 0
    glyphs = image(shared_root / "RE-007" / "sign-glyphs.png", cv2.IMREAD_GRAYSCALE) > 0
    sign_keep = signs | glyphs | keep
    poles = image(shared_root / "RE-007" / "masks" / "semantic-poles.png", cv2.IMREAD_GRAYSCALE) > 0
    wires = image(shared_root / "RE-007" / "protection" / "source-wires.png", cv2.IMREAD_GRAYSCALE) > 0
    # High-confidence SAM-snapped warm seeds were grown only by the 3px support
    # operation in the source workflow. Restrict to declared lighting facades.
    window_zone_mask = np.zeros((h, w), bool)
    window_regions = []
    for key in ("F1_apartment_lights", "F2_dentist_lights", "F4_front_building_lights"):
        x0, y0, x1, y1 = map(int, zones[key]["box_px"])
        window_zone_mask[y0:y1, x0:x1] = True
        window_regions.append({"id": key, "type": "lit_windows", "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                               "confidence": 0.96, "basis": "RE-007 source-warm seeds snapped to SAM2.1 masks; lighting-zone bounded"})
    windows = seeds & window_zone_mask & ~sign_keep

    glass = np.zeros((h, w), bool)
    glass_regions = []
    boxes = json.loads((out / "sam-glass-input.json").read_text())
    stage = json.loads((out / "glass_sam" / "sam-glass-stage.json").read_text())
    sam_by_id = {int(row["number"]): row for row in stage["jobs"]}
    for record in boxes:
        item = sam_by_id.get(int(record["number"]))
        x0, y0, x1, y1 = map(int, record["box"])
        if item is None or float(item["sam_iou"]) < 0.72:
            glass_regions.append({"id": f"glass-{record['number']}", "type": "storefront_glass",
                                  "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                                  "confidence": float(record["confidence"]),
                                  "sam_iou": float(item["sam_iou"]) if item else None,
                                  "description": record["description"], "status": "excluded_low_sam_iou",
                                  "reason": "SAM2.1 box IoU below 0.72; pixels left unchanged"})
            continue
        x, y = map(int, item["sam_origin"])
        local = cv2.imread(item["sam_mask"], cv2.IMREAD_GRAYSCALE)
        # Stored SAM masks are tile-sized rather than full-frame.
        if local.shape != (1024, 1024):
            raise ValueError(f"unexpected SAM tile {local.shape}")
        pane = np.zeros_like(local, dtype=bool)
        pane[y0-y:y1-y, x0-x:x1-x] = local[y0-y:y1-y, x0-x:x1-x] > 0
        global_pane = np.zeros((h, w), bool)
        global_pane[y:y+1024, x:x+1024] = pane
        global_pane &= ~sign_keep
        if global_pane.any():
            glass |= global_pane
            glass_regions.append({"id": f"glass-{record['number']}", "type": "storefront_glass",
                                  "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                                  "confidence": float(min(record["confidence"], item["sam_iou"])),
                                  "sam_iou": float(item["sam_iou"]), "description": record["description"],
                                  "status": "accepted",
                                  "basis": "Codex vision box + SAM2.1 box mask, clipped to box and sign keep"})

    # Lamp masks begin at the retained warm-pixel proposal inside the field-lamp
    # review region; include only nearby source-warm pixels that differ from V1.
    x0, y0, x1, y1 = map(int, zones["F3_field_lamp_glows"]["box_px"])
    zone = np.zeros((h, w), bool)
    zone[y0:y1, x0:x1] = True
    light = image(shared_root / "RE-007" / "protection" / "mask-light_pixels.png", cv2.IMREAD_GRAYSCALE) > 0
    seed = light & zone & ~sign_keep
    support = cv2.dilate(seed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (91, 91))) > 0
    hsv = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)
    base_hsv = cv2.cvtColor(base, cv2.COLOR_BGR2HSV)
    warm = (hsv[..., 0] >= 5) & (hsv[..., 0] <= 40) & (hsv[..., 1] >= 18) & (hsv[..., 2] >= 45)
    warm_delta = (original[..., 2].astype(np.int16) - original[..., 0].astype(np.int16)) > (
        base[..., 2].astype(np.int16) - base[..., 0].astype(np.int16) + 5)
    lamps = support & warm & warm_delta & zone & ~sign_keep & ~poles & ~wires & ~windows & ~glass

    write_mask(out / "windows_mask.png", windows)
    write_mask(out / "glass_mask.png", glass)
    write_mask(out / "lamps_mask.png", lamps)
    write_mask(out / "sign_guard_mask.png", sign_keep)

    # Record the smallest region polygon enclosing each connected target mask.
    for label, mask in (("windows", windows), ("glass", glass), ("lamps", lamps)):
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        components = [s for s in stats[1:] if int(s[cv2.CC_STAT_AREA]) >= 4]
        if label == "lamps":
            for index, stat in enumerate(sorted(components, key=lambda s: (int(s[cv2.CC_STAT_TOP]), int(s[cv2.CC_STAT_LEFT])))):
                x, y, bw, bh, area = map(int, stat)
                window_regions.append({"id": f"lamp-{index+1}", "type": "lamp_glow",
                                      "polygon": [[x, y], [x+bw, y], [x+bw, y+bh], [x, y+bh]],
                                      "confidence": 0.76, "pixels": area,
                                      "basis": "warm source/V1 chroma difference within 45px of RE-007 lamp pixels"})
    manifest = {"schema_version": 1, "frame": [w, h], "sign_guard_mask": "sign_guard_mask.png",
                "keep_source": str(keep_path),
                "regions": window_regions + glass_regions,
                "sources": {"windows": "RE-007 SAM-snapped warm glass supplement; F1/F2/F4 zone clipped",
                            "glass": "Codex vision boxes on v3 lane6 crop + local SAM2.1 box prompts",
                            "lamps": "RE-007 warm-light proposal, F3 zone and source-vs-V1 warm chroma difference"},
                "counts": {"vision_glass_boxes": len(boxes), "sam_glass_boxes": len(stage["jobs"]),
                           "accepted_glass_boxes": sum(row.get("status") == "accepted" for row in glass_regions),
                           "rejected_low_confidence_glass_boxes": sum(row.get("status") == "excluded_low_sam_iou" for row in glass_regions)}}
    (out / "windows.json").write_text(json.dumps(manifest, indent=2) + "\n")

    overlay = base.copy().astype(np.float32)
    for mask, color in ((windows, (35, 55, 245)), (glass, (245, 120, 25)), (lamps, (20, 235, 245))):
        overlay[mask] = overlay[mask] * 0.48 + np.array(color, np.float32) * 0.52
    overlay = np.uint8(np.clip(overlay, 0, 255))
    if not cv2.imwrite(str(out / "overlay.jpg"), overlay, [cv2.IMWRITE_JPEG_QUALITY, 93]):
        raise OSError(out / "overlay.jpg")

    report = {"frame": [w, h], "mask_pixels": {"windows": int(windows.sum()), "glass": int(glass.sum()), "lamps": int(lamps.sum())},
              "keep_overlap": {"windows": int((windows & keep).sum()), "glass": int((glass & keep).sum()), "lamps": int((lamps & keep).sum())},
              "sign_overlap": {"windows": int((windows & signs).sum()), "glass": int((glass & signs).sum()), "lamps": int((lamps & signs).sum())},
              "component_counts": {}, "accepted_glass_boxes": sum(row.get("status") == "accepted" for row in glass_regions),
              "low_confidence_glass_boxes": sum(row.get("status") == "excluded_low_sam_iou" for row in glass_regions),
              "lamp_seed_pixels_in_zone": int(seed.sum())}
    for label, mask in (("windows", windows), ("glass", glass), ("lamps", lamps)):
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        report["component_counts"][label] = int(sum(int(row[cv2.CC_STAT_AREA]) >= 4 for row in stats[1:]))
    (out / "mask_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: prepare_masks.py EXCHANGE OLD_ORIGINAL V1_BASE")
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
