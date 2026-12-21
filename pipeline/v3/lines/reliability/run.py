"""Run report-only ERT measurements and post-label comparisons on supplied files."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from pipeline.v3.slab.common import CLASSES, CODE
from pipeline.v3.lines.autotrace.paint import blocked_masks
from pipeline.v3.lines.droneagent.compare import marks as expand_drone_marks
from pipeline.v3.lines.magnet.align import Settings
from pipeline.v3.lines.magnet.evidence import PaintMap
from pipeline.v3.lines.magnet.io import insert_coarse, read_lines, retraces
from pipeline.v3.lines.natural.ground import Ground
from .analysis import compare_labels
from .core import EVIDENCE_STATES, RULE_VERSION, distribution, measure_mark, serializable_settings


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _read_layer(path: Path) -> np.ndarray:
    layer = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if layer is None:
        raise FileNotFoundError(path)
    return layer


def _alpha(layer: np.ndarray) -> np.ndarray:
    if layer.ndim == 3:
        return layer[..., -1] if layer.shape[2] == 4 else layer.max(axis=2)
    return layer


def _class_map(path: Path, shape: tuple[int, int]) -> tuple[np.ndarray, int]:
    raw = _read_layer(path)
    unknown = 0
    if raw.ndim == 3:
        rgb = raw[..., :3]
        result = np.zeros(shape, np.uint8)
        known = np.zeros(shape, bool)
        # Match magnet.__main__'s palette conversion exactly.
        for code, _, _, color in CLASSES:
            match = np.all(rgb == color[::-1], axis=-1)
            result[match] = code
            known |= match
        unknown = int((~known).sum())
        return result, unknown
    if raw.shape != shape:
        raise ValueError(f"class map {raw.shape} does not match photo {shape}")
    return raw.astype(np.uint8, copy=False), unknown


def _settings(path: Path) -> Settings:
    values = _json(path)["settings"]
    if "pavement_lab_delta" in values:
        values["pavement_lab_delta"] = tuple(values["pavement_lab_delta"])
    return Settings(**values)


def _masks(
    photo: np.ndarray,
    lot_path: Path,
    class_path: Path,
    objects_path: Path,
    wires_path: Path,
    vehicle_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    shape = photo.shape[:2]
    lot = _alpha(_read_layer(lot_path)) > 0
    classes, unknown = _class_map(class_path, shape)
    objects = _read_layer(objects_path)
    wires = _read_layer(wires_path)
    if any(layer.shape[:2] != shape for layer in (lot, classes, objects, wires)):
        raise ValueError("one or more masks do not match the native photo dimensions")

    # This is the RE-087 magnet.__main__ mask recipe with its absent hard mask
    # represented by the command's all-zero default.
    blocked = blocked_masks((0, 0, shape[1], shape[0]), classes, wires, objects)
    hidden_exact = np.logical_or.reduce(list(blocked.values())) | (classes == CODE["ground_fixture"])

    # Keep vehicle cover distinguishable from other hidden causes. The stored
    # raw-frame mask is combined with the RE-056 class-2 component used by the
    # magnet's exact hidden mask; no detector is created or run here.
    vehicle = _alpha(_read_layer(vehicle_path)) > 0
    vehicle |= blocked.get("vehicle", np.zeros(shape, bool))
    if vehicle.shape != shape:
        raise ValueError("vehicle mask does not match the native photo dimensions")
    stats = {
        "lot_pixels": int(lot.sum()),
        "hidden_exact_pixels": int(hidden_exact.sum()),
        "vehicle_pixels": int(vehicle.sum()),
        "class_map_unknown_color_pixels": unknown,
    }
    return lot, hidden_exact, vehicle, stats


def _source_lines(
    aerial_path: Path,
    drone_path: Path,
    coarse_path: Path,
    retrace_path: Path,
    ground: Ground,
    settings: Settings,
) -> tuple[list[Any], dict[str, str]]:
    """Rebuild the stored RE-087 input stroke set for paint-veto attribution."""
    aerial_doc = _json(aerial_path)
    drone_doc = _json(drone_path)
    coarse_doc = _json(coarse_path)
    retrace_doc = _json(retrace_path)

    aerial = read_lines(aerial_doc, "aerial")
    drone = read_lines(drone_doc, "drone", grids=True)
    replayed = retraces(retrace_doc)
    coarse, _ = insert_coarse(aerial, coarse_doc, ground, settings)

    colours: dict[str, str] = {}
    for row in aerial_doc.get("marks", []):
        if row.get("color"):
            colours[str(row["id"])] = str(row["color"])
    for row in expand_drone_marks(drone_doc):
        if row.get("color"):
            colours[str(row["id"])] = str(row["color"])
    selected_retraces = [
        row
        for row in retrace_doc.get("marks", [])
        if row.get("method") == "retrace"
        and (row.get("source") == "drone" or (row.get("source") == "native-strip" and row.get("owner") == "drone"))
    ]
    for row in selected_retraces:
        if row.get("color"):
            colours[f"retrace/{row['id']}"] = str(row["color"])
    for row in coarse_doc.get("marks", []):
        if row.get("color"):
            colours[f"coarse/{row['id']}"] = str(row["color"])

    lines = drone + replayed + aerial + coarse
    return lines, colours


def _source_record(line: Any, colours: dict[str, str]) -> dict[str, Any]:
    colour = colours.get(line.id, "unknown")
    return {
        "id": str(line.id),
        "kind": str(line.kind),
        "group": str(line.group),
        "color": colour,
        "pts": np.asarray(line.pts, dtype=float).tolist(),
        "source": str(line.source),
    }


def _veto_assessment(
    ledger: dict[str, Any],
    magnet_log: dict[str, Any],
    source_lines: list[Any],
    source_colours: dict[str, str],
    ground: Ground,
    paint_map: PaintMap,
    lot: np.ndarray,
    hidden: np.ndarray,
    vehicle: np.ndarray,
    blur_bands: list[dict[str, Any]],
    frames: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    by_id: dict[str, list[Any]] = defaultdict(list)
    by_source_id: dict[tuple[str, str], Any] = {}
    for line in source_lines:
        by_id[str(line.id)].append(line)
        by_source_id[(str(line.source), str(line.id))] = line

    def choose(ident: str, source: str | None = None) -> Any | None:
        if source is not None and (source, ident) in by_source_id:
            return by_source_id[(source, ident)]
        candidates = by_id.get(ident, [])
        return candidates[0] if len(candidates) == 1 else None

    decisions: list[dict[str, Any]] = []
    veto_pieces: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    relevant_actions = {
        "fill dropped: clear pavement without paint",
        "dropped: off pavement",
        "fill dropped: off pavement",
    }
    for item in ledger.get("inputs", []):
        ident = str(item.get("id", ""))
        actions = [action for action in item.get("actions", []) if action in relevant_actions]
        if not actions:
            continue
        line = choose(ident, item.get("source"))
        if line is None:
            missing.append({"source_id": ident, "source": item.get("source"), "actions": actions})
            continue
        mark = _source_record(line, source_colours)
        records = measure_mark(mark, ground, paint_map, lot, hidden, vehicle, blur_bands, frames)
        state_counts = Counter(record["evidence_state"] for record in records)
        # Mark-level ledger decisions have no native piece rule of their own.
        # Majority of the mark's 1-ft pieces is the transparent summary; ties
        # resolve to abstain, while the per-piece rows remain authoritative.
        dominant = max(EVIDENCE_STATES, key=lambda state: (state_counts[state], state == "abstain")) if records else None
        for action in actions:
            decisions.append({
                "source_id": ident,
                "group": str(line.group),
                "source": str(line.source),
                "decision": action,
                "piece_count": len(records),
                "state_counts": {state: state_counts[state] for state in EVIDENCE_STATES},
                "majority_ert_state": dominant,
                "outputs": item.get("outputs", []),
            })
            for record in records:
                if record["frames"]:
                    veto_pieces.append({"decision": action, "source_id": ident, "group": str(line.group), **record})

    row_veto_groups = []
    for row in ledger.get("rows", []):
        if row.get("action") != "refused by paint":
            continue
        group = str(row.get("group", "unknown"))
        seen = []
        for ident in row.get("seen_lines", []):
            line = choose(str(ident))
            if line is None:
                missing.append({"source_id": str(ident), "source": "row_follow", "actions": ["refused by paint"]})
                continue
            mark = _source_record(line, source_colours)
            records = measure_mark(mark, ground, paint_map, lot, hidden, vehicle, blur_bands, frames)
            seen.append(str(ident))
            for record in records:
                if record["frames"]:
                    veto_pieces.append({"decision": "row-follow move refused by paint", "source_id": str(ident), "group": group, **record})
        row_veto_groups.append({"group": group, "seen_lines": seen, "paint_before": row.get("paint_before"), "paint_after": row.get("paint_after"), "reason": row.get("reason")})

    alignment_veto_groups = []
    for group, group_log in magnet_log.get("groups", {}).items():
        if group_log.get("reason") != "paint support fell":
            continue
        members = [
            line for line in source_lines
            if str(line.group) == str(group) and not bool(getattr(line, "glyph", False))
        ]
        seen_ids = []
        for line in members:
            mark = _source_record(line, source_colours)
            records = measure_mark(mark, ground, paint_map, lot, hidden, vehicle, blur_bands, frames)
            seen_ids.append(str(line.id))
            for record in records:
                if record["frames"]:
                    veto_pieces.append({"decision": "group pose refused: paint support fell", "source_id": str(line.id), "group": str(group), **record})
        alignment_veto_groups.append({"group": str(group), "candidate": group_log.get("candidate"), "before": group_log.get("before"), "after_candidate": group_log.get("after_candidate"), "source_ids": seen_ids})

    fill_decisions = [
        decision for decision in decisions
        if decision["decision"] in {"fill dropped: clear pavement without paint", "fill dropped: off pavement"}
    ]
    measured_fill = [decision for decision in fill_decisions if decision["majority_ert_state"] is not None]
    abstain_fill = sum(decision["majority_ert_state"] == "abstain" for decision in measured_fill)
    state_totals = Counter()
    for decision in measured_fill:
        state_totals.update(decision["state_counts"])
    frame_group_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for piece in veto_pieces:
        for frame in piece.get("frames", []):
            frame_group_counts[frame][piece["decision"]] += 1
    return {
        "decision_count_by_type": dict(Counter(decision["decision"] for decision in decisions)),
        "decisions": decisions,
        "vetoed_pieces_in_frames": veto_pieces,
        "row_follow_refusals": row_veto_groups,
        "alignment_paint_support_refusals": alignment_veto_groups,
        "missing_source_geometry": missing,
        "fill_dropped_abstain_share": {
            "decision_level_rule": "A fill-dropped mark is called abstain when a strict majority of its one-foot pieces are abstain; a tie resolves to abstain.",
            "abstain_decisions": abstain_fill,
            "measured_fill_decisions": len(measured_fill),
            "all_fill_decisions_in_ledger": len(fill_decisions),
            "share_of_measured_decisions": abstain_fill / len(measured_fill) if measured_fill else None,
            "piece_state_counts_across_measured_fill_decisions": {state: state_totals[state] for state in EVIDENCE_STATES},
            "piece_level_abstain_share": state_totals["abstain"] / sum(state_totals.values()) if sum(state_totals.values()) else None,
        },
        "per_frame_veto_piece_counts": {frame: dict(counts) for frame, counts in sorted(frame_group_counts.items())},
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    photo_path = Path(args.photo)
    photo = cv.imread(str(photo_path), cv.IMREAD_COLOR)
    if photo is None:
        raise FileNotFoundError(photo_path)
    height, width = photo.shape[:2]
    ground = Ground.load(Path(args.camera))
    settings = _settings(Path(args.magnet_log))
    lot, hidden, vehicle, mask_stats = _masks(
        photo,
        Path(args.lot),
        Path(args.class_map),
        Path(args.objects),
        Path(args.wires),
        Path(args.vehicle_mask),
    )
    paint_map = PaintMap(photo, ground, None, settings, (lot, hidden))

    marks_doc = _json(Path(args.marks))
    frames_doc = _json(Path(args.frames))
    frames = frames_doc["frames"]
    blur_doc = _json(Path(args.blur_measure))
    blur_bands = blur_doc["bands"]
    source_paths = {
        "photo": photo_path,
        "camera": Path(args.camera),
        "marks": Path(args.marks),
        "result": Path(args.result),
        "ledger": Path(args.ledger),
        "magnet_log": Path(args.magnet_log),
        "colour_evidence": Path(args.colour_evidence),
        "lot": Path(args.lot),
        "class_map": Path(args.class_map),
        "objects": Path(args.objects),
        "wires": Path(args.wires),
        "vehicle_mask": Path(args.vehicle_mask),
        "blur_measure": Path(args.blur_measure),
        "frames": Path(args.frames),
    }
    source_hashes = {
        name: {"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
        for name, path in source_paths.items()
    }

    by_mark: dict[str, dict[str, Any]] = {}
    for mark in marks_doc["marks"]:
        mark_id = str(mark["id"])
        if mark_id in by_mark:
            raise ValueError(f"duplicate mark ID: {mark_id}")
        pieces = measure_mark(mark, ground, paint_map, lot, hidden, vehicle, blur_bands, frames)
        by_mark[mark_id] = {
            "kind": mark.get("kind"),
            "renderer_type": mark.get("type"),
            "group": mark.get("group"),
            "row": mark.get("row"),
            "zone": mark.get("zone"),
            "expected_colour": str(mark.get("color", mark.get("colour", "unknown"))).lower(),
            "piece_count": len(pieces),
            "pieces": pieces,
        }
    all_records = [piece for mark in by_mark.values() for piece in mark["pieces"]]
    frame_records = {
        frame: [piece for piece in all_records if frame in piece["frames"]]
        for frame in frames
    }
    sidecar = {
        "task": "RE-102",
        "rule_version": RULE_VERSION,
        "rule": {
            "piece_length_ft_max": 1.0,
            "nominal_physical_width_in": 4.0,
            "width_function": "natural.visibility.photo_width_px(camera_h, ground_midpoint, tangent, 4/12)",
            "blur_source": "stored RE-090/measures.json photo_sigma_px bands, log-resolution interpolation via natural.visibility.min_width_px / 2.355",
            "attenuation": "erf(W_px / (2 * sqrt(2) * sigma_px))",
            "visibility_order": [
                "not eligible if cover is not lot",
                "can't see if W < 1 px or attenuation < 0.25",
                "limited if expected colour is blue or attenuation is in [0.25, 0.5)",
                "could see if expected colour is white/yellow, W >= 1 px and attenuation >= 0.5",
                "other/unrecognized colour is limited",
            ],
            "state_rule": {
                "support": "could see and PaintMap hit",
                "possible contradiction": "could see and no PaintMap hit",
                "abstain": "limited or can't see, independent of PaintMap answer",
                "not eligible": "covered/outside lot/outside frame",
            },
            "circularity_guard": "Visibility is fully assigned before PaintMap.at is called; detector flags never alter W, sigma, attenuation, cover, colour, or visibility.",
        },
        "native_photo_wh": [width, height],
        "input_hashes": source_hashes,
        "settings_source": "RE-087/magnet_log.json settings object",
        "paint_map_settings": serializable_settings(settings),
        "mask_recipe": {
            "lot": "RE-036/lot.png > 0",
            "hidden_exact": "magnet.__main__.run full-frame class-map palette conversion + blocked_masks(cls,wires,objects) + ground_fixture; absent hard map is all-zero default",
            "vehicle": "stored RE-056/out/work/map/vehicle.png OR RE-056 class-2 blocked mask; vehicle is separated from other hidden cover for reporting",
            "statistics": mask_stats,
        },
        "blur_bands": blur_bands,
        "frame_selection": frames_doc,
        "marks": by_mark,
        "whole_photo": distribution(all_records),
        "frame_distributions": {frame: distribution(records) for frame, records in frame_records.items()},
    }

    out = Path(args.out)
    _write_json(out / "ert_sidecar.json", sidecar)
    _write_json(out / "ert_summary.json", {"whole_photo": sidecar["whole_photo"], "frames": sidecar["frame_distributions"], "rule_version": RULE_VERSION})

    comparison = None
    if args.blind_key and args.blind_labels:
        comparison = compare_labels(sidecar, _json(Path(args.blind_key)), _json(Path(args.blind_labels)))
        _write_json(out / "label_comparison.json", comparison)

    veto_assessment = None
    if all((args.ledger, args.aerial_source, args.drone_source, args.coarse_source, args.retraces_source)):
        source_lines, source_colours = _source_lines(
            Path(args.aerial_source), Path(args.drone_source), Path(args.coarse_source), Path(args.retraces_source), ground, settings
        )
        veto_assessment = _veto_assessment(
            _json(Path(args.ledger)),
            _json(Path(args.magnet_log)),
            source_lines,
            source_colours,
            ground,
            paint_map,
            lot,
            hidden,
            vehicle,
            blur_bands,
            frames,
        )
        for key, path_arg in (("aerial_source", args.aerial_source), ("drone_source", args.drone_source), ("coarse_source", args.coarse_source), ("retraces_source", args.retraces_source)):
            path = Path(path_arg)
            veto_assessment.setdefault("source_hashes", {})[key] = {"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
        _write_json(out / "veto_assessment.json", veto_assessment)

    result = {
        "sidecar_path": str(out / "ert_sidecar.json"),
        "summary_path": str(out / "ert_summary.json"),
        "mark_count": len(by_mark),
        "piece_count": len(all_records),
        "whole_photo": sidecar["whole_photo"],
        "frame_distributions": sidecar["frame_distributions"],
        "label_comparison": None if comparison is None else {
            "result": comparison["result"],
            "result_basis": comparison["result_basis"],
            "acceptance_targets": comparison["acceptance_targets"],
        },
        "veto_assessment_path": None if veto_assessment is None else str(out / "veto_assessment.json"),
    }
    _write_json(out / "run_summary.json", result)
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "photo", "camera", "marks", "result", "ledger", "magnet-log", "colour-evidence",
        "lot", "class-map", "objects", "wires", "vehicle-mask", "blur-measure", "frames", "out",
    ):
        p.add_argument(f"--{arg}", required=True, type=Path)
    for arg in ("blind-key", "blind-labels", "aerial-source", "drone-source", "coarse-source", "retraces-source"):
        p.add_argument(f"--{arg}", type=Path)
    return p


def main() -> None:
    args = parser().parse_args()
    print(json.dumps(run(args), indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
