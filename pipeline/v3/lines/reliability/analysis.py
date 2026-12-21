"""Post-label comparison helpers for ERT sidecars."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .core import EVIDENCE_STATES, LABELS, distribution


def compare_labels(
    sidecar: dict[str, Any], blind_key: dict[str, Any], labels: dict[str, Any]
) -> dict[str, Any]:
    """Join blinded labels after they are frozen and compute per-frame tables."""
    by_id = labels.get("labels", {})
    pieces_by_key: dict[tuple[str, int, int], dict[str, Any]] = {}
    for mark_id, mark in sidecar["marks"].items():
        for piece in mark["pieces"]:
            pieces_by_key[(mark_id, int(piece["segment_index"]), int(piece["piece_index"]))] = piece

    frame_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    joined = []
    for item in blind_key.get("items", []):
        blind_id = item["blind_id"]
        label = by_id.get(blind_id)
        if label not in LABELS:
            raise ValueError(f"missing or invalid blind label for {blind_id}")
        lookup = (item["mark_id"], int(item["segment_index"]), int(item["piece_index"]))
        record = pieces_by_key.get(lookup)
        if record is None:
            raise ValueError(f"ERT sidecar lacks blinded piece {lookup}")
        frame = item["frame"]
        if frame not in record["frames"]:
            raise ValueError(f"blind frame mismatch for {blind_id}: {frame}")
        joined_record = {
            "blind_id": blind_id,
            "frame": frame,
            "mark_id": item["mark_id"],
            "segment_index": int(item["segment_index"]),
            "piece_index": int(item["piece_index"]),
            "blind_label": label,
            "evidence_state": record["evidence_state"],
            "visibility": record["visibility"],
            "cover": record["cover"],
            "projected_width_px": record["projected_width_px"],
            "blur_sigma_px": record["blur_sigma_px"],
            "blur_attenuation": record["blur_attenuation"],
            "expected_colour": record["expected_colour"],
            "detector_answer": record["detector_answer"],
        }
        joined.append(joined_record)
        frame_records[frame].append(joined_record)

    confusion = {}
    for frame, frame_items in sorted(frame_records.items()):
        matrix = {state: {label: 0 for label in LABELS} for state in EVIDENCE_STATES}
        for item in frame_items:
            matrix[item["evidence_state"]][item["blind_label"]] += 1
        confusion[frame] = {
            "count": len(frame_items),
            "matrix_ert_state_by_blind_label": matrix,
            "state_distribution": distribution(frame_items),
            "label_distribution": {
                label: sum(item["blind_label"] == label for item in frame_items)
                for label in LABELS
            },
        }

    near_items = frame_records.get("near_control", [])
    near_visible = [item for item in near_items if item["blind_label"] == "visible paint"]
    near_support_share = (
        sum(item["evidence_state"] == "support" for item in near_visible) / len(near_visible)
        if near_visible
        else None
    )
    near_visible_abstain_share = (
        sum(item["evidence_state"] == "abstain" for item in near_visible) / len(near_visible)
        if near_visible
        else None
    )
    far_items = frame_records.get("far_control", [])
    far_abstain_share = (
        sum(item["evidence_state"] == "abstain" for item in far_items) / len(far_items)
        if far_items
        else None
    )
    contradiction = [item for items in frame_records.values() for item in items
                     if item["evidence_state"] == "possible contradiction"]
    contradiction_bare_share = (
        sum(item["blind_label"] == "bare pavement (no paint)" for item in contradiction)
        / len(contradiction)
        if contradiction
        else None
    )
    contradiction_nonbare_share = (
        sum(item["blind_label"] in {"visible paint", "hidden", "unreadable"} for item in contradiction)
        / len(contradiction)
        if contradiction
        else None
    )
    targets = {
        "near_visible_paint_support_at_least_80_percent": {
            "value": near_support_share,
            "pass": near_support_share is not None and near_support_share >= 0.8,
            "numerator": sum(item["evidence_state"] == "support" for item in near_visible),
            "denominator": len(near_visible),
        },
        "far_control_most_pieces_abstain": {
            "value": far_abstain_share,
            "pass": far_abstain_share is not None and far_abstain_share > 0.5,
            "numerator": sum(item["evidence_state"] == "abstain" for item in far_items),
            "denominator": len(far_items),
        },
        "possible_contradiction_at_least_70_percent_bare": {
            "value": contradiction_bare_share,
            "pass": contradiction_bare_share is not None and contradiction_bare_share >= 0.7,
            "numerator": sum(item["blind_label"] == "bare pavement (no paint)" for item in contradiction),
            "denominator": len(contradiction),
        },
        "possible_contradiction_mostly_not_bare_failure": {
            "value": contradiction_nonbare_share,
            "fail": contradiction_nonbare_share is not None and contradiction_nonbare_share > 0.5,
            "numerator": sum(item["blind_label"] in {"visible paint", "hidden", "unreadable"} for item in contradiction),
            "denominator": len(contradiction),
        },
        "near_visible_paint_abstains_on_most_failure": {
            "value": near_visible_abstain_share,
            "fail": near_visible_abstain_share is not None and near_visible_abstain_share > 0.5,
            "numerator": sum(item["evidence_state"] == "abstain" for item in near_visible),
            "denominator": len(near_visible),
        },
    }
    failed = any(item.get("fail", False) for item in targets.values())
    passed = all(
        targets[key]["pass"]
        for key in (
            "near_visible_paint_support_at_least_80_percent",
            "far_control_most_pieces_abstain",
            "possible_contradiction_at_least_70_percent_bare",
        )
    )
    result = "FAIL" if failed or not passed else "PASS"
    return {
        "label_piece_count": len(joined),
        "confusion_tables": confusion,
        "acceptance_targets": targets,
        "result": result,
        "result_basis": (
            "At least one predeclared failure condition occurred."
            if failed
            else "All predeclared PASS targets were met."
            if passed
            else "One or more predeclared PASS targets were missed; no missing-input HOLD condition occurred."
        ),
        "joined_pieces": joined,
    }
