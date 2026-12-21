"""Independent, report-only measurements for whether a 4-inch paint piece is visible.

The visibility classification is computed from projected width, measured blur,
cover and the supplied mark colour. Detector output is read only after that
classification and is used only to select an ERT evidence state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil, erf, sqrt
from typing import Any, Iterable

import numpy as np

from pipeline.v3.lines.magnet.evidence import PaintMap
from pipeline.v3.lines.natural.ground import Ground
from pipeline.v3.lines.natural.visibility import min_width_px, photo_width_px, resolution

RULE_VERSION = "RE-102-ERT-v1"
WIDTH_FT = 4.0 / 12.0
PIECE_STEP_FT = 1.0
VISIBILITY_STATES = ("could see", "limited", "can't see", "not eligible")
EVIDENCE_STATES = ("support", "possible contradiction", "abstain", "not eligible")
LABELS = ("visible paint", "hidden", "unreadable", "bare pavement (no paint)")


@dataclass(frozen=True)
class Piece:
    """One projected part of a marking, no longer than one ground foot."""

    segment_index: int
    piece_index: int
    start_ft: np.ndarray
    end_ft: np.ndarray
    midpoint_ft: np.ndarray
    tangent: np.ndarray
    length_ft: float


def mark_points(mark: dict[str, Any]) -> np.ndarray:
    """Return a mark's ground-foot polyline from the supported stored schemas."""
    for key in ("pts", "ground_ft", "points"):
        if key in mark:
            points = np.asarray(mark[key], dtype=float)
            if points.ndim == 2 and points.shape[1] == 2:
                return points
    raise ValueError(f"mark {mark.get('id', '<unknown>')!r} has no ground-foot polyline")


def mark_pieces(mark: dict[str, Any], step_ft: float = PIECE_STEP_FT) -> list[Piece]:
    """Split all polyline segments into equal pieces no longer than ``step_ft``.

    Closed ``fill``/``outline`` marks include their closing edge when the input
    does not repeat the first vertex. The piece IDs are stable as segment and
    within-segment indexes and do not depend on any detector result.
    """
    if step_ft <= 0:
        raise ValueError("step_ft must be positive")
    points = mark_points(mark)
    if len(points) < 2:
        return []
    segments = list(zip(points[:-1], points[1:]))
    kind = str(mark.get("kind", mark.get("type", ""))).lower()
    if kind in {"fill", "outline"} and np.linalg.norm(points[-1] - points[0]) > 1e-9:
        segments.append((points[-1], points[0]))

    result: list[Piece] = []
    for segment_index, (start, end) in enumerate(segments):
        vector = np.asarray(end - start, dtype=float)
        length = float(np.linalg.norm(vector))
        if length <= 1e-9:
            continue
        count = max(1, int(ceil(length / step_ft)))
        tangent = vector / length
        for piece_index in range(count):
            fraction0 = piece_index / count
            fraction1 = (piece_index + 1) / count
            piece_start = start + fraction0 * vector
            piece_end = start + fraction1 * vector
            result.append(
                Piece(
                    segment_index=segment_index,
                    piece_index=piece_index,
                    start_ft=piece_start,
                    end_ft=piece_end,
                    midpoint_ft=(piece_start + piece_end) / 2,
                    tangent=tangent,
                    length_ft=length / count,
                )
            )
    return result


def blur_sigma_function(photo_bands: Iterable[dict[str, Any]]):
    """Interpolate RE-090's stored measured σ by camera resolution.

    ``visibility.min_width_px`` is the existing log-resolution interpolation of
    measured 2.355σ. Dividing by 2.355 returns the same local measured σ.
    """
    bands = [
        {
            "ppf_mid": float(band["ppf_mid"]),
            "sigma_px": float(band.get("sigma_px", band.get("photo_sigma_px"))),
        }
        for band in photo_bands
        if band.get("sigma_px", band.get("photo_sigma_px")) is not None
    ]
    if not bands:
        raise ValueError("blur measurement has no finite photo sigma bands")
    fwhm = min_width_px(bands, scale=1.0)
    return lambda ppf: np.asarray(fwhm(ppf), dtype=float) / 2.355


def classify_visibility(
    cover: str, width_px: float, attenuation: float, colour: str
) -> str:
    """Apply the frozen ERT visibility rule without reading detector output."""
    if cover != "lot":
        return "not eligible"
    if width_px < 1.0 or attenuation < 0.25:
        return "can't see"
    colour = str(colour).strip().lower()
    if colour == "blue" or 0.25 <= attenuation < 0.5:
        return "limited"
    if colour in {"white", "yellow"} and width_px >= 1.0 and attenuation >= 0.5:
        return "could see"
    return "limited"


def evidence_state(visibility: str, paint_found: bool) -> str:
    """Combine a pre-detector visibility class with PaintMap's hit flag."""
    if visibility == "not eligible":
        return "not eligible"
    if visibility != "could see":
        return "abstain"
    return "support" if paint_found else "possible contradiction"


def _mask_values(mask: np.ndarray, photo_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read a full-photo binary mask at rounded native-photo coordinates."""
    height, width = mask.shape[:2]
    finite = np.isfinite(photo_xy).all(axis=1)
    inside = finite & (photo_xy[:, 0] >= 0) & (photo_xy[:, 0] < width)
    inside &= (photo_xy[:, 1] >= 0) & (photo_xy[:, 1] < height)
    x = np.clip(np.rint(np.nan_to_num(photo_xy[:, 0])).astype(int), 0, width - 1)
    y = np.clip(np.rint(np.nan_to_num(photo_xy[:, 1])).astype(int), 0, height - 1)
    values = np.zeros(len(photo_xy), dtype=bool)
    values[inside] = mask[y[inside], x[inside]].astype(bool)
    return values, inside


def _frame_memberships(photo_xy: np.ndarray, frames: dict[str, dict[str, Any]]) -> list[list[str]]:
    result: list[list[str]] = [[] for _ in range(len(photo_xy))]
    for name, frame in frames.items():
        x0, y0, x1, y1 = map(float, frame["photo_bbox_xyxy"])
        inside = (
            (photo_xy[:, 0] >= x0)
            & (photo_xy[:, 0] < x1)
            & (photo_xy[:, 1] >= y0)
            & (photo_xy[:, 1] < y1)
        )
        for index in np.flatnonzero(inside):
            result[int(index)].append(name)
    return result


def measure_mark(
    mark: dict[str, Any],
    ground: Ground,
    paint_map: PaintMap,
    lot_mask: np.ndarray,
    hidden_mask: np.ndarray,
    vehicle_mask: np.ndarray,
    photo_bands: Iterable[dict[str, Any]],
    frames: dict[str, dict[str, Any]] | None = None,
    step_ft: float = PIECE_STEP_FT,
) -> list[dict[str, Any]]:
    """Measure a mark piecewise; eligibility is decided before the detector read."""
    pieces = mark_pieces(mark, step_ft=step_ft)
    if not pieces:
        return []
    midpoints = np.asarray([piece.midpoint_ft for piece in pieces], dtype=float)
    tangents = np.asarray([piece.tangent for piece in pieces], dtype=float)
    photo_xy = ground.to_photo(midpoints)
    widths = photo_width_px(ground.h, midpoints, tangents, WIDTH_FT)
    ppf = resolution(ground.h, midpoints)
    sigma = blur_sigma_function(photo_bands)(ppf)
    attenuation = np.asarray(
        [erf(float(w) / (2.0 * sqrt(2.0) * float(s))) for w, s in zip(widths, sigma)],
        dtype=float,
    )

    lot_values, in_photo = _mask_values(lot_mask, photo_xy)
    hidden_values, _ = _mask_values(hidden_mask, photo_xy)
    vehicle_values, _ = _mask_values(vehicle_mask, photo_xy)

    covers: list[str] = []
    for index in range(len(pieces)):
        if not in_photo[index]:
            covers.append("outside frame")
        elif vehicle_values[index]:
            covers.append("vehicle")
        elif hidden_values[index]:
            covers.append("hidden")
        elif not lot_values[index]:
            covers.append("outside lot")
        else:
            covers.append("lot")

    colour = str(mark.get("color", mark.get("colour", "unknown"))).lower()
    visibility = [
        classify_visibility(covers[i], float(widths[i]), float(attenuation[i]), colour)
        for i in range(len(pieces))
    ]

    # Detector evidence is evaluated only after all ERT visibility classes exist.
    bare, hit, detector_lot = paint_map.at(midpoints)
    bare = np.asarray(bare, dtype=bool).reshape(-1)
    hit = np.asarray(hit, dtype=bool).reshape(-1)
    detector_lot = np.asarray(detector_lot, dtype=bool).reshape(-1)
    memberships = _frame_memberships(photo_xy, frames or {})

    records: list[dict[str, Any]] = []
    for index, piece in enumerate(pieces):
        detector_answer = (
            "hit" if hit[index] else "bare" if bare[index] else "lot"
        )
        records.append(
            {
                "segment_index": piece.segment_index,
                "piece_index": piece.piece_index,
                "ground_start_ft": piece.start_ft.tolist(),
                "ground_end_ft": piece.end_ft.tolist(),
                "ground_midpoint_ft": piece.midpoint_ft.tolist(),
                "photo_midpoint_px": photo_xy[index].tolist(),
                "piece_length_ft": float(piece.length_ft),
                "projected_width_px": float(widths[index]),
                "resolution_px_per_ft": float(ppf[index]),
                "blur_sigma_px": float(sigma[index]),
                "blur_attenuation": float(attenuation[index]),
                "cover": covers[index],
                "expected_colour": colour,
                "visibility": visibility[index],
                "detector_answer": detector_answer,
                "detector_flags": {
                    "hit": bool(hit[index]),
                    "bare": bool(bare[index]),
                    "lot": bool(detector_lot[index]),
                },
                "evidence_state": evidence_state(visibility[index], bool(hit[index])),
                "frames": memberships[index],
            }
        )
    return records


def distribution(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Count ERT and detector fields over a record iterable."""
    states = {state: 0 for state in EVIDENCE_STATES}
    visibility = {state: 0 for state in VISIBILITY_STATES}
    answers = {answer: 0 for answer in ("hit", "bare", "lot")}
    covers: dict[str, int] = {}
    count = 0
    for record in records:
        count += 1
        states[record["evidence_state"]] += 1
        visibility[record["visibility"]] += 1
        answers[record["detector_answer"]] += 1
        covers[record["cover"]] = covers.get(record["cover"], 0) + 1
    return {
        "pieces": count,
        "evidence_states": states,
        "visibility_classes": visibility,
        "detector_answers": answers,
        "cover": dict(sorted(covers.items())),
    }


def serializable_settings(settings: Any) -> dict[str, Any]:
    """Return the exact dataclass settings with JSON-safe tuple fields."""
    values = asdict(settings)
    for key, value in values.items():
        if isinstance(value, tuple):
            values[key] = list(value)
    return values
