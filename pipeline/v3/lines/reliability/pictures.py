"""Make private report visuals from a completed ERT sidecar and blind review."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from pipeline.v3.lines.magnet.evidence import PaintMap
from pipeline.v3.lines.natural.ground import Ground

from .core import RULE_VERSION
from .run import _alpha, _json, _masks, _settings, _write_json

STATE_COLOURS_BGR = {
    "support": (160, 0, 160),
    "possible contradiction": (0, 140, 255),
    "abstain": (128, 128, 128),
}
HIT_COLOUR_BGR = (255, 255, 0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(path), image, [cv.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(f"could not write {path}")


def _save_chat_jpeg(path: Path, image: np.ndarray, max_width: int = 1800) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = image.shape[:2]
    if w > max_width:
        image = cv.resize(image, (max_width, max(1, round(h * max_width / w))), interpolation=cv.INTER_AREA)
    if not cv.imwrite(str(path), image, [cv.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError(f"could not write {path}")


def _rounded_xy(ground: Ground, points: list[list[float]], width: int, height: int) -> list[tuple[int, int]] | None:
    xy = ground.to_photo(np.asarray(points, dtype=float))
    if not np.isfinite(xy).all():
        return None
    xy = np.rint(xy).astype(int)
    if not ((xy[:, 0] >= -10) & (xy[:, 0] < width + 10) & (xy[:, 1] >= -10) & (xy[:, 1] < height + 10)).all():
        return None
    return [(int(x), int(y)) for x, y in xy]


def _draw_hatched(image: np.ndarray, start: tuple[int, int], end: tuple[int, int]) -> None:
    cv.line(image, start, end, (245, 245, 245), 6, cv.LINE_AA)
    cv.line(image, start, end, (0, 0, 0), 3, cv.LINE_AA)
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = max(1.0, float(np.hypot(dx, dy)))
    nx, ny = -dy / length, dx / length
    ticks = max(1, int(length // 5))
    for fraction in np.linspace(0.15, 0.85, ticks):
        x = start[0] + fraction * dx
        y = start[1] + fraction * dy
        a = (int(round(x - 3 * nx)), int(round(y - 3 * ny)))
        b = (int(round(x + 3 * nx)), int(round(y + 3 * ny)))
        cv.line(image, a, b, (0, 0, 0), 2, cv.LINE_AA)


def _state_overlay(
    photo: np.ndarray,
    sidecar: dict[str, Any],
    ground: Ground,
    frame_name: str | None = None,
) -> np.ndarray:
    h, w = photo.shape[:2]
    marks_layer = np.zeros_like(photo)
    for mark in sidecar["marks"].values():
        for piece in mark["pieces"]:
            if frame_name is not None and frame_name not in piece["frames"]:
                continue
            points = _rounded_xy(ground, [piece["ground_start_ft"], piece["ground_end_ft"]], w, h)
            if points is None:
                continue
            start, end = points
            state = piece["evidence_state"]
            if state == "not eligible":
                _draw_hatched(marks_layer, start, end)
            else:
                cv.line(marks_layer, start, end, STATE_COLOURS_BGR[state], 3, cv.LINE_AA)
    active = np.any(marks_layer != 0, axis=2)
    out = photo.copy()
    out[active] = cv.addWeighted(photo[active], 0.42, marks_layer[active], 0.58, 0)
    return out


def _hit_overlay(photo: np.ndarray, hit: np.ndarray) -> np.ndarray:
    tint = np.zeros_like(photo)
    tint[hit] = HIT_COLOUR_BGR
    active = hit.astype(bool)
    out = photo.copy()
    out[active] = cv.addWeighted(photo[active], 0.38, tint[active], 0.62, 0)
    return out


def _crop(image: np.ndarray, rect: list[int]) -> np.ndarray:
    x0, y0, x1, y1 = map(int, rect)
    return image[max(0, y0):min(image.shape[0], y1), max(0, x0):min(image.shape[1], x1)].copy()


def _case_selection(comparison: dict[str, Any], maximum: int = 12) -> list[dict[str, Any]]:
    items = comparison.get("joined_pieces", [])
    priority = {"visible paint": 0, "hidden": 1, "unreadable": 2, "bare pavement (no paint)": 3}
    bad = [item for item in items if item["evidence_state"] == "possible contradiction"]
    bad.sort(key=lambda item: (priority[item["blind_label"]], -float(item["projected_width_px"]), item["blind_id"]))
    selected = [{"category": "worst-contradiction", **item} for item in bad[:maximum]]
    near = [
        item for item in items
        if item["frame"] == "near_control"
        and item["evidence_state"] == "support"
        and item["blind_label"] == "visible paint"
    ]
    near.sort(key=lambda item: (-float(item["projected_width_px"]), item["blind_id"]))
    selected.extend({"category": "near-support-control", **item} for item in near[:6])
    far = [item for item in items if item["frame"] == "far_control" and item["evidence_state"] == "abstain"]
    far.sort(key=lambda item: (priority[item["blind_label"]], item["blind_id"]))
    selected.extend({"category": "far-abstain-control", **item} for item in far[:6])
    seen: set[str] = set()
    unique = []
    for item in selected:
        if item["blind_id"] not in seen:
            seen.add(item["blind_id"])
            unique.append(item)
    return unique


def make_pictures(
    photo_path: Path,
    camera_path: Path,
    magnet_log_path: Path,
    lot_path: Path,
    class_map_path: Path,
    objects_path: Path,
    wires_path: Path,
    vehicle_path: Path,
    sidecar_path: Path,
    comparison_path: Path,
    blind_manifest_path: Path,
    private_root: Path,
    shared_out: Path,
) -> dict[str, Any]:
    """Write lossless private PNGs and their bounded-size JPEG review copies."""
    photo = cv.imread(str(photo_path), cv.IMREAD_COLOR)
    if photo is None:
        raise FileNotFoundError(photo_path)
    sidecar = _json(sidecar_path)
    comparison = _json(comparison_path)
    manifest = _json(blind_manifest_path)
    ground = Ground.load(camera_path)
    settings = _settings(magnet_log_path)
    lot, hidden, _, mask_stats = _masks(photo, lot_path, class_map_path, objects_path, wires_path, vehicle_path)
    paint = PaintMap(photo, ground, None, settings, (lot, hidden))

    visual_root = private_root / "visuals"
    png_root = visual_root / "png"
    jpg_root = visual_root / "chat"
    crop_root = png_root / "crops"
    jpg_crop_root = jpg_root / "crops"
    for folder in (png_root, jpg_root, crop_root, jpg_crop_root):
        folder.mkdir(parents=True, exist_ok=True)

    full_context = png_root / "raw-full-context.png"
    _save_png(full_context, photo)
    full_jpg = jpg_root / "raw-full-context.jpg"
    _save_chat_jpeg(full_jpg, photo)

    whole_state = _state_overlay(photo, sidecar, ground)
    whole_state_path = png_root / "whole-photo-ert-state.png"
    _save_png(whole_state_path, whole_state)
    whole_state_jpg = jpg_root / "whole-photo-ert-state.jpg"
    _save_chat_jpeg(whole_state_jpg, whole_state)

    hit_full = _hit_overlay(photo, paint.hit)
    hit_full_path = png_root / "whole-photo-detector-hits.png"
    _save_png(hit_full_path, hit_full)
    hit_full_jpg = jpg_root / "whole-photo-detector-hits.jpg"
    _save_chat_jpeg(hit_full_jpg, hit_full)

    frame_paths: dict[str, dict[str, str]] = {}
    for frame_name, frame in sidecar["frame_selection"]["frames"].items():
        rect = frame["photo_bbox_xyxy"]
        context_crop = _crop(photo, rect)
        state_crop = _crop(_state_overlay(photo, sidecar, ground, frame_name), rect)
        hit_crop = _crop(hit_full, rect)
        files = {
            "raw_full_frame_context": str(full_context),
            "raw_frame_window_png": str(png_root / f"{frame_name}-raw-window.png"),
            "state_overlay_png": str(png_root / f"{frame_name}-ert-state.png"),
            "detector_hit_overlay_png": str(png_root / f"{frame_name}-detector-hits.png"),
            "raw_frame_window_jpg": str(jpg_root / f"{frame_name}-raw-window.jpg"),
            "state_overlay_jpg": str(jpg_root / f"{frame_name}-ert-state.jpg"),
            "detector_hit_overlay_jpg": str(jpg_root / f"{frame_name}-detector-hits.jpg"),
        }
        _save_png(Path(files["raw_frame_window_png"]), context_crop)
        _save_png(Path(files["state_overlay_png"]), state_crop)
        _save_png(Path(files["detector_hit_overlay_png"]), hit_crop)
        _save_chat_jpeg(Path(files["raw_frame_window_jpg"]), context_crop)
        _save_chat_jpeg(Path(files["state_overlay_jpg"]), state_crop)
        _save_chat_jpeg(Path(files["detector_hit_overlay_jpg"]), hit_crop)
        frame_paths[frame_name] = files

    # Each selected case reuses the untouched raw native and nearest-neighbour 4x crops
    # created before ERT; only a small external caption identifies why it is shown.
    blind_files = {item["id"]: item for item in manifest["items"]}
    cases = _case_selection(comparison)
    case_index = []
    for index, item in enumerate(cases, 1):
        blind_id = item["blind_id"]
        source = blind_files[blind_id]
        prefix = f"case-{index:02d}-{item['category']}-{blind_id}"
        native_source = private_root / "blind" / source["native"]
        zoom_source = private_root / "blind" / source["four_x"]
        native_out = crop_root / f"{prefix}-native.png"
        zoom_out = crop_root / f"{prefix}-4x.png"
        shutil.copy2(native_source, native_out)
        shutil.copy2(zoom_source, zoom_out)
        native = cv.imread(str(native_out), cv.IMREAD_COLOR)
        zoom = cv.imread(str(zoom_out), cv.IMREAD_COLOR)
        native_jpg = jpg_crop_root / f"{prefix}-native.jpg"
        zoom_jpg = jpg_crop_root / f"{prefix}-4x.jpg"
        _save_chat_jpeg(native_jpg, native)
        _save_chat_jpeg(zoom_jpg, zoom)
        case_index.append({
            "case": index,
            "category": item["category"],
            "blind_id": blind_id,
            "frame": item["frame"],
            "mark_id": item["mark_id"],
            "ert_state": item["evidence_state"],
            "blind_label": item["blind_label"],
            "native_png": str(native_out),
            "four_x_png": str(zoom_out),
            "native_jpg": str(native_jpg),
            "four_x_jpg": str(zoom_jpg),
        })

    legend = np.full((240, 760, 3), 245, np.uint8)
    cv.putText(legend, f"ERT states — {RULE_VERSION}", (24, 36), cv.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2, cv.LINE_AA)
    legend_rows = [
        ("support", STATE_COLOURS_BGR["support"]),
        ("possible contradiction", STATE_COLOURS_BGR["possible contradiction"]),
        ("abstain", STATE_COLOURS_BGR["abstain"]),
        ("not eligible (black hatch)", (0, 0, 0)),
        ("PaintMap hit pixels (cyan)", HIT_COLOUR_BGR),
    ]
    for index, (label, colour) in enumerate(legend_rows):
        y = 76 + index * 31
        cv.rectangle(legend, (26, y - 14), (72, y + 7), colour, -1)
        if label.startswith("not eligible"):
            for x in range(28, 70, 9):
                cv.line(legend, (x, y + 6), (x + 14, y - 13), (255, 255, 255), 2, cv.LINE_AA)
        cv.putText(legend, label, (90, y + 4), cv.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv.LINE_AA)
    legend_png = png_root / "ert-legend.png"
    legend_jpg = jpg_root / "ert-legend.jpg"
    _save_png(legend_png, legend)
    _save_chat_jpeg(legend_jpg, legend)

    all_paths = [full_context, whole_state_path, hit_full_path, full_jpg, whole_state_jpg, hit_full_jpg, legend_png, legend_jpg]
    for frame in frame_paths.values():
        all_paths.extend(Path(value) for key, value in frame.items() if key != "raw_full_frame_context")
    for case in case_index:
        all_paths.extend(Path(case[key]) for key in ("native_png", "four_x_png", "native_jpg", "four_x_jpg"))
    artifact_list = [
        {"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
        for path in all_paths
    ]
    index = {
        "rule_version": RULE_VERSION,
        "private_root": str(visual_root),
        "raw_full_frame_context": str(full_context),
        "whole_photo_state_overlay": str(whole_state_path),
        "whole_photo_detector_hit_overlay": str(hit_full_path),
        "legend": {"png": str(legend_png), "jpg": str(legend_jpg)},
        "frames": frame_paths,
        "worst_cases_and_controls": case_index,
        "chat_jpeg_max_width_px": 1800,
        "mask_statistics": mask_stats,
        "artifacts": artifact_list,
    }
    _write_json(shared_out / "pictures.json", index)
    return index
