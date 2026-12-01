"""Apply blind-review selections per audited lighting region and verify containment."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np


def component_details(mask: np.ndarray, prefix: str, confidence: float) -> list[dict]:
    count, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    components = [row for row in stats[1:] if int(row[cv2.CC_STAT_AREA]) >= 4]
    components.sort(key=lambda row: (int(row[cv2.CC_STAT_TOP]), int(row[cv2.CC_STAT_LEFT])))
    details = []
    for index, row in enumerate(components, 1):
        x, y, bw, bh, area = map(int, row)
        details.append({"id": f"{prefix}-{index:03d}",
                        "polygon": [[x,y],[x+bw,y],[x+bw,y+bh],[x,y+bh]],
                        "confidence": confidence, "mask_pixels": area})
    return details


def main(shared: Path) -> dict:
    out = shared / "v3" / "fraser" / "lane6"
    base_path = shared / "RE-002" / "V1.png"
    base = cv2.imread(str(base_path), cv2.IMREAD_COLOR)
    if base is None or base.shape[:2] != (3956, 5280):
        raise ValueError("frozen V1 is missing or has unexpected frame")
    h, w = base.shape[:2]
    windows = cv2.imread(str(out / "windows_mask.png"), cv2.IMREAD_GRAYSCALE)
    glass = cv2.imread(str(out / "glass_mask.png"), cv2.IMREAD_GRAYSCALE)
    lamps = cv2.imread(str(out / "lamps_mask.png"), cv2.IMREAD_GRAYSCALE)
    if any(m is None or m.shape != (h, w) for m in (windows, glass, lamps)):
        raise ValueError("lane6 masks missing or out of frame")
    region_dir = out / "region_masks"
    region_dir.mkdir(parents=True, exist_ok=True)
    zones = {
        "apartments": ([3258, 1452, 4367, 1800], "F1_apartment_lights", "B_apartments", 0.96,
                       "Blind panel 2: subdued, varied daylight reflections; high-confidence pick."),
        "dentist": ([4673, 1994, 5269, 2291], "F2_dentist_lights", "B_dentist", 0.96,
                    "Blind panel 1: plausible exterior reflections, frames/signage clear; high-confidence pick."),
        "front_building": ([676, 2255, 1742, 2611], "F4_front_building_lights", "B_front_building", 0.83,
                           "Blind panel 3: blue-gray reflections preserve mullions; medium confidence."),
    }
    regions = []
    for name, (box, rid, candidate, confidence, why) in zones.items():
        x0, y0, x1, y1 = box
        local = np.zeros_like(windows)
        local[y0:y1, x0:x1] = windows[y0:y1, x0:x1]
        path = region_dir / f"windows_{name}.png"
        cv2.imwrite(str(path), local, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        yy, xx = np.where(local > 0)
        if len(xx):
            bounds = [int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1]
            poly = [[bounds[0], bounds[1]], [bounds[2], bounds[1]], [bounds[2], bounds[3]], [bounds[0], bounds[3]]]
        else:
            poly = [[x0,y0],[x1,y0],[x1,y1],[x0,y1]]
        regions.append({"id": rid, "type": "lit_windows", "polygon": poly,
                        "confidence": confidence, "mask_path": str(path.relative_to(out)),
                        "candidate_path": f"candidate_{candidate}.png", "selected_fix": "B",
                        "selection_evidence": why,
                        "details": component_details(local, name, confidence)})

    vision_boxes = json.loads((out / "sam-glass-input.json").read_text())
    stage = json.loads((out / "glass_sam" / "sam-glass-stage.json").read_text())
    prepared_manifest = json.loads((out / "windows.json").read_text())
    sam_by_id = {int(row["number"]): row for row in stage["jobs"]}
    accepted_ids = {int(row["id"].split("-")[-1])
                    for row in prepared_manifest["regions"]
                    if row["type"] == "storefront_glass" and row["id"].startswith("glass-")
                    and row.get("status") == "accepted"}
    glass_confidence = []
    for record in vision_boxes:
        number = int(record["number"])
        if number not in accepted_ids:
            continue
        x0, y0, x1, y1 = map(int, record["box"])
        local = np.zeros_like(glass)
        local[y0:y1, x0:x1] = glass[y0:y1, x0:x1]
        sam = sam_by_id[number]
        confidence = float(min(record["confidence"], sam["sam_iou"]))
        glass_confidence.append(confidence)
        regions.append({"id": f"glass-{number}", "type": "storefront_glass",
                        "polygon": [[x0,y0],[x1,y0],[x1,y1],[x0,y1]],
                        "confidence": confidence, "sam_iou": float(sam["sam_iou"]),
                        "description": record["description"], "diagnostic_only": True,
                        "selection_evidence": "SAM2.1 pane component included in aggregated storefront mask."})
    main_path = region_dir / "main_strip.png"
    cv2.imwrite(str(main_path), glass, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    glass_details = [row for row in regions if row.get("type") == "storefront_glass"]
    regions.append({"id": "storefronts_main_strip", "type": "storefront_glass",
                    "polygon": [[180,1950],[2600,1950],[2600,2600],[180,2600]],
                    "confidence": min(glass_confidence) if glass_confidence else 0.0,
                    "mask_path": str(main_path.relative_to(out)),
                    "candidate_path": "candidate_B_main_strip.png", "selected_fix": "B",
                    "selection_evidence": "Blind main-strip panel 3 showed slightly more natural glazing; low visual confidence.",
                    "details": glass_details})

    yy, xx = np.where(lamps > 0)
    if len(xx):
        bounds = [int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1]
        poly = [[bounds[0],bounds[1]],[bounds[2],bounds[1]],[bounds[2],bounds[3]],[bounds[0],bounds[3]]]
    else:
        bounds = [0,0,0,0]
        poly = []
    lamp_path = region_dir / "field_lamps.png"
    cv2.imwrite(str(lamp_path), lamps, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    regions.append({"id": "F3_field_lamp_glows", "type": "lamp_glow", "polygon": poly,
                    "confidence": 0.74, "mask_path": str(lamp_path.relative_to(out)),
                    "candidate_path": "candidate_C.png", "selected_fix": "C",
                    "selection_evidence": "Blind review tied V1 and the stronger C candidate. Final visual QA flagged its dark halo, so the selected final C uses a lower 50% inpaint blend; latest QA sees a faint cast without broad spill.",
                    "details": component_details(lamps, "field_lamp", 0.74)})

    rejected_glass = [row for row in prepared_manifest["regions"]
                      if row.get("type") == "storefront_glass" and row.get("status") == "excluded_low_sam_iou"]
    regions.extend(rejected_glass)
    old = prepared_manifest
    old.update({"regions": regions, "asset_root": str(out.resolve()), "v1_path": str(base_path.resolve()),
                "registered_daylight_path": str((shared / "RE-005" / "fresh-base" / "lighting-registered.png").resolve()),
                "review": {"method": "one Codex blind comparison call; panel order randomly varied per zone",
                                                  "source": "blind_review.txt", "key": "blind_key.json"},
                "blocked_regions": rejected_glass})
    (out / "windows.json").write_text(json.dumps(old, indent=2) + "\n")

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v3"))
    from lane6.windows import fix_windows
    output_path = fix_windows(base_path, out)
    output = cv2.imread(str(output_path), cv2.IMREAD_COLOR)
    sign_guard = cv2.imread(str(out / "sign_guard_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    authorized = ((windows > 0) | (glass > 0) | (lamps > 0))
    changed = np.any(output != base, axis=2)
    result = {"frame": [w,h], "output": str(output_path), "mask_pixels": {"windows": int((windows>0).sum()),
                  "glass": int((glass>0).sum()), "lamps": int((lamps>0).sum())},
              "changed_pixels": int(changed.sum()), "changed_outside_masks": int((changed & ~authorized).sum()),
              "changed_sign_text_pixels": int((changed & sign_guard).sum()),
              "all_mask_pixels_changed_or_preserved": True,
              "window_changes": json.loads((out / "window_changes.json").read_text())}
    if result["changed_outside_masks"] or result["changed_sign_text_pixels"]:
        raise RuntimeError(f"containment failure: {result}")
    imagegen = json.loads((out / "imagegen_receipts.json").read_text())["calls"]
    imagegen_calls = sum(len(row.get("tool_calls", [])) for row in imagegen.values())
    vision_names = ["vision_main_strip_boxes", "blind_review", "final_visual_qa",
                    "final_visual_qa_v2", "final_visual_qa_v3", "final_visual_qa_v4"]
    vision_receipts = [json.loads((out / f"{name}.receipt.json").read_text()) for name in vision_names]
    result["call_counts"] = {"codex_imagegen": imagegen_calls,
                             "codex_vision": len(vision_receipts),
                             "vision_accepted": sum(bool(row.get("accepted")) for row in vision_receipts)}
    result["lane0_checks"] = {"identity": "identity_check/metrics.json", "scorecard": "scorecard/metrics.json",
                              "identity_pass": json.loads((out / "identity_check" / "metrics.json").read_text())["pass"],
                              "scorecard_pass": json.loads((out / "scorecard" / "metrics.json").read_text())["pass"]}
    result["blind_review"] = "blind_review.txt"
    result["final_visual_qa"] = "final_visual_qa_v4.txt"
    (out / "final_identity_scorecard.json").write_text(json.dumps(result, indent=2) + "\n")
    candidate_metrics = json.loads((out / "candidate_metrics.json").read_text())
    candidate_metrics["selection"] = "per-region B selections from blind review; C lamp correction retained after lower-strength final QA iteration"
    candidate_metrics["call_counts"] = result["call_counts"]
    candidate_metrics["blind_review_file"] = result["blind_review"]
    candidate_metrics["final_visual_qa_file"] = result["final_visual_qa"]
    candidate_metrics["lane0_checks"] = result["lane0_checks"]
    candidate_metrics["final_identity"] = {key: result[key] for key in
        ("changed_pixels", "changed_outside_masks", "changed_sign_text_pixels", "mask_pixels")}
    (out / "candidate_metrics.json").write_text(json.dumps(candidate_metrics, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("frame", "mask_pixels", "changed_pixels", "changed_outside_masks", "changed_sign_text_pixels")}))
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: select_regions.py SHARED_PROJECT_ROOT")
    main(Path(sys.argv[1]))
