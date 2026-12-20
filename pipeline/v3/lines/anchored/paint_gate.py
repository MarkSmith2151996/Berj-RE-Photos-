"""Optionally accept changed trace lines only when nearby visible paint supports them.

The match operates in ground feet. The photo-to-ground camera map supplies local pixels per
foot; distance, angle and uncertainty limits are then scaled at each line. Paint candidates are
detected in a small top-down crop after the stored slab classes have excluded vehicles, shadows,
temporary objects, fixtures (including curbs) and wires.

The CLI is opt-in. Without ``--paint-gate`` it copies the candidate file byte for byte.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import shutil
from typing import Any

import cv2 as cv
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LineString, Point, box

from ...slab.common import CODE
from ..natural.ground import Frame, Ground
from ..natural.topdown import detect


@dataclass(frozen=True)
class Settings:
    """Per-line observation limits, expressed in camera pixels or physical feet."""

    distance_uncertainty_scale: float = 2.5
    max_distance_ft: float = .75
    angle_uncertainty_scale: float = 2.0
    max_angle_deg: float = 10.0
    min_overlap: float = .50
    uncertainty_px: float = 1.0
    detector_resolution_ft: float = .10
    crop_margin_ft: float = 8.0
    min_component_cells: int = 12
    min_component_length_ft: float = .50
    min_component_aspect: float = 2.5


COLOUR_CODE = {"white": 1, "yellow": 2, "blue": 3}
CODE_COLOUR = {value: key for key, value in COLOUR_CODE.items()}
LINE_KINDS = {"divider", "stall_line", "zone_edge", "stripe"}
BLOCKED_CLASSES = (CODE["vehicle"], CODE["shadow"], CODE["temporary"], CODE["fixture"], CODE["wire"])


def _points(record: dict[str, Any]) -> np.ndarray | None:
    """Read a ground-space polyline from a trace record, if it is usable."""
    pts = record.get("ground_ft")
    if pts is None or len(pts) < 2:
        return None
    arr = np.asarray(pts, dtype=float).reshape(-1, 2)
    if not np.isfinite(arr).all() or np.linalg.norm(np.diff(arr, axis=0), axis=1).sum() <= 1e-6:
        return None
    return arr


def _line(record: dict[str, Any]) -> LineString | None:
    pts = _points(record)
    return LineString(pts) if pts is not None else None


def _angle(a: LineString, b: LineString) -> float:
    """Undirected angle between whole-stroke headings, in degrees."""
    ap, bp = np.asarray(a.coords), np.asarray(b.coords)
    av, bv = ap[-1] - ap[0], bp[-1] - bp[0]
    aa, ba = math.atan2(av[1], av[0]), math.atan2(bv[1], bv[0])
    return abs((math.degrees(aa - ba) + 90.0) % 180.0 - 90.0)


def _sample(line: LineString, step: float = .20) -> np.ndarray:
    n = max(1, int(math.ceil(line.length / step)))
    return np.asarray([line.interpolate(line.length * i / n).coords[0] for i in range(n + 1)], dtype=float)


def _overlap(a: LineString, b: LineString) -> float:
    """Length overlap along the first line's axis, divided by the shorter length."""
    pa, pb = np.asarray(a.coords), np.asarray(b.coords)
    d = pa[-1] - pa[0]
    norm = float(np.linalg.norm(d))
    if norm <= 1e-9:
        return 0.0
    d /= norm
    aa, bb = pa @ d, pb @ d
    shared = max(0.0, min(float(aa.max()), float(bb.max())) - max(float(aa.min()), float(bb.min())))
    return min(1.0, shared / max(1e-9, min(a.length, b.length)))


def camera_ppf(camera: Ground, ground_points: np.ndarray) -> float | None:
    """Geometric-mean local photo pixels per foot at the centre of a ground polyline."""
    centre = np.asarray(ground_points, dtype=float).reshape(-1, 2).mean(axis=0, keepdims=True)
    photo = camera.to_photo(centre)
    lo, hi = camera.ppf(photo)
    value = float(np.sqrt(lo[0] * hi[0]))
    return value if math.isfinite(value) and value > 0 else None


def line_limits(length_ft: float, ppf: float, settings: Settings = Settings()) -> dict[str, float]:
    """Convert fixed image-space error bands into bounded local ground-space limits."""
    ppf = max(float(ppf), 1e-6)
    uncertainty = settings.uncertainty_px / ppf
    dist = min(settings.max_distance_ft, settings.distance_uncertainty_scale * uncertainty)
    angle = min(settings.max_angle_deg,
                math.degrees(math.atan2(settings.angle_uncertainty_scale * uncertainty,
                                        max(float(length_ft), uncertainty))))
    return dict(distance_ft=dist, angle_deg=angle, uncertainty_ft=uncertainty)


def pair_metrics(line: dict[str, Any], observed: dict[str, Any], camera: Ground,
                 settings: Settings = Settings()) -> dict[str, Any] | None:
    """Measure one candidate against one colour-compatible observed stroke.

    A distant or differently coloured stroke is not a match candidate. The diagnostic nearest
    line is only returned by ``match_lines`` when it is inside a twice-limit search window.
    """
    if line.get("color") != observed.get("color"):
        return None
    a, b = _line(line), _line(observed)
    pa = _points(line)
    if a is None or b is None or pa is None:
        return None
    ppf = camera_ppf(camera, pa)
    if ppf is None:
        return None
    limits = line_limits(a.length, ppf, settings)
    angle = _angle(a, b)
    overlap = _overlap(a, b)
    axis = np.asarray(a.coords[-1]) - np.asarray(a.coords[0])
    axis /= max(float(np.linalg.norm(axis)), 1e-9)
    qa, qb = np.asarray(a.coords), np.asarray(b.coords)
    alo, ahi = float((qa @ axis).min()), float((qa @ axis).max())
    blo, bhi = float((qb @ axis).min()), float((qb @ axis).max())
    lo, hi = max(alo, blo), min(ahi, bhi)
    sample_a, sample_b = _sample(a), _sample(b)
    use_a = sample_a[(sample_a @ axis >= lo - limits["distance_ft"]) &
                     (sample_a @ axis <= hi + limits["distance_ft"])]
    use_b = sample_b[(sample_b @ axis >= lo - limits["distance_ft"]) &
                     (sample_b @ axis <= hi + limits["distance_ft"])]
    if len(use_a) + len(use_b):
        distances = [Point(p).distance(b) for p in use_a]
        distances.extend(Point(p).distance(a) for p in use_b)
        # Both directions are represented; the median is robust to a cropped stroke endpoint.
        distance = float(np.median(distances))
    else:
        distance = float(a.distance(b))
    ok_distance = distance <= limits["distance_ft"]
    ok_angle = angle <= limits["angle_deg"]
    ok_overlap = overlap >= settings.min_overlap
    return dict(distance_ft=distance, angle_deg=angle, overlap=overlap, ppf=ppf,
                distance_limit_ft=limits["distance_ft"], angle_limit_deg=limits["angle_deg"],
                uncertainty_ft=limits["uncertainty_ft"], matched=bool(ok_distance and ok_angle and ok_overlap),
                reason=("matched" if ok_distance and ok_angle and ok_overlap else
                        "distance" if not ok_distance else "angle" if not ok_angle else "overlap"))


def match_lines(lines: list[dict[str, Any]], observed: list[dict[str, Any]], camera: Ground,
                settings: Settings = Settings()) -> dict[str, dict[str, Any]]:
    """One-to-one line/stroke assignment under hard distance, angle and overlap limits."""
    usable = [x for x in lines if x.get("kind") in LINE_KINDS and _points(x) is not None]
    details: dict[str, dict[str, Any]] = {x["id"]: dict(matched=False, distance_ft=None, angle_deg=None,
                                                          overlap=None, uncertainty_ft=None, reason="no evidence")
                                            for x in usable}
    if not usable or not observed:
        return details
    bad = 1e6
    costs = np.full((len(usable), len(observed)), bad, dtype=float)
    metrics: dict[tuple[int, int], dict[str, Any]] = {}
    diagnostics: dict[int, tuple[float, dict[str, Any]]] = {}
    for i, line in enumerate(usable):
        for j, stroke in enumerate(observed):
            m = pair_metrics(line, stroke, camera, settings)
            if m is None:
                continue
            # No candidate outside the physical, camera-scaled gate is eligible for assignment.
            search = max(m["distance_limit_ft"] * 2.0, settings.uncertainty_px / m["ppf"])
            if m["distance_ft"] <= search:
                rank = m["distance_ft"] / max(m["distance_limit_ft"], 1e-6) + \
                       m["angle_deg"] / max(m["angle_limit_deg"], 1e-6) + (1.0 - m["overlap"])
                if i not in diagnostics or rank < diagnostics[i][0]:
                    diagnostics[i] = (rank, m)
            if m["matched"]:
                costs[i, j] = m["distance_ft"] / max(m["distance_limit_ft"], 1e-6) + \
                              m["angle_deg"] / max(m["angle_limit_deg"], 1e-6) + (1.0 - m["overlap"])
                metrics[(i, j)] = m
    if costs.size:
        rows, cols = linear_sum_assignment(costs)
        for i, j in zip(rows, cols):
            if costs[i, j] < bad:
                details[usable[i]["id"]] = dict(metrics[(i, j)], observed_id=observed[j]["id"])
    for i, line in enumerate(usable):
        if details[line["id"]]["matched"] or i not in diagnostics:
            continue
        _, m = diagnostics[i]
        details[line["id"]] = {k: v for k, v in m.items() if k != "observed_id"}
    return details


def _changed(prior: dict, candidate: dict) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    old = {x["id"]: x for x in prior.get("lines", [])}
    new = {x["id"]: x for x in candidate.get("lines", [])}
    changes = {i: (old.get(i), new.get(i)) for i in sorted(set(old) | set(new)) if old.get(i) != new.get(i)}
    return old, new, changes


def _bbox_of_records(records: list[dict], pad: float) -> list[float] | None:
    points = [_points(x) for x in records]
    points = [p for p in points if p is not None]
    if not points:
        return None
    all_points = np.concatenate(points)
    return [float(all_points[:, 0].min() - pad), float(all_points[:, 1].min() - pad),
            float(all_points[:, 0].max() + pad), float(all_points[:, 1].max() + pad)]


def _merge_boxes(records: list[dict], pad: float) -> list[list[float]]:
    """Merge nearby changed-line crops so detector work remains local and bounded."""
    boxes = []
    for rec in records:
        b = _bbox_of_records([rec], pad)
        if b:
            boxes.append(b)
    merged: list[list[float]] = []
    for b in boxes:
        shape = box(*b)
        hit = [i for i, old in enumerate(merged) if shape.intersects(box(*old))]
        if not hit:
            merged.append(b)
            continue
        all_boxes = [b] + [merged[i] for i in hit]
        union = box(min(x[0] for x in all_boxes), min(x[1] for x in all_boxes),
                    max(x[2] for x in all_boxes), max(x[3] for x in all_boxes))
        for i in reversed(hit):
            del merged[i]
        merged.append([*union.bounds])
    # A second merge closes chains where a newly merged box touches an earlier region.
    while True:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                if box(*merged[i]).intersects(box(*merged[j])):
                    u = box(*merged[i]).union(box(*merged[j])).bounds
                    merged[i] = list(u); del merged[j]; changed = True; break
            if changed:
                break
        if not changed:
            break
    return merged


def _component_strokes(det: np.ndarray, frame: Frame, settings: Settings, prefix: str) -> list[dict]:
    out = []
    for code, colour in CODE_COLOUR.items():
        n, labels, stats, _ = cv.connectedComponentsWithStats((det == code).astype(np.uint8), 8)
        for idx in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[idx])
            if area < settings.min_component_cells:
                continue
            yy, xx = np.nonzero(labels[y:y + h, x:x + w] == idx)
            xy = np.column_stack([xx + x, yy + y]).astype(float)
            vals, vecs = np.linalg.eigh(np.cov(xy.T))
            axis_px = vecs[:, int(np.argmax(vals))]
            proj = xy @ axis_px
            lo, hi = np.quantile(proj, [.01, .99])
            if hi - lo < settings.min_component_length_ft / frame.res:
                continue
            ratio = (hi - lo) / max(1.0, 2.0 * math.sqrt(max(float(vals.min()), 0.0)))
            if ratio < settings.min_component_aspect:
                continue
            centre = xy.mean(axis=0)
            ends = frame.to_ground(np.asarray([centre + lo * axis_px, centre + hi * axis_px]))
            out.append(dict(id=f"{prefix}-{colour}-{idx:05d}", color=colour,
                            kind="observed_stroke", ground_ft=ends.tolist(), area_cells=area,
                            detector="topdown ridge mask; blocked classes removed"))
    return out


def extract_observed(photo_path: Path, camera_path: Path, lot_path: Path, map_path: Path,
                     changed_records: list[dict], settings: Settings = Settings(),
                     debug_dir: Path | None = None) -> tuple[list[dict], list[dict]]:
    """Detect painted strokes only around changed lines and return component evidence + crop receipts."""
    photo = cv.imread(str(photo_path), cv.IMREAD_COLOR)
    if photo is None:
        raise FileNotFoundError(photo_path)
    lot = cv.imread(str(lot_path), cv.IMREAD_GRAYSCALE)
    if lot is None:
        raise FileNotFoundError(lot_path)
    cls = np.asarray(Image.open(map_path))
    if lot.shape != photo.shape[:2] or cls.shape != photo.shape[:2]:
        raise ValueError("photo, lot mask and class map must share the native photo frame")
    camera = Ground.load(camera_path)
    regions = _merge_boxes(changed_records, settings.crop_margin_ft)
    all_strokes, receipts = [], []
    for region_no, bounds in enumerate(regions):
        x0, y0, x1, y1 = bounds
        res = settings.detector_resolution_ft
        origin = np.floor(np.array([x0, y0]) / res) * res
        size = np.ceil((np.array([x1, y1]) - origin) / res).astype(int) + 1
        frame = Frame(origin, res, size)
        td = frame.from_photo_img(photo, camera, cv.INTER_CUBIC)
        tl = frame.from_photo_img((lot > 0).astype(np.uint8) * 255, camera, cv.INTER_NEAREST) > 0
        blocked = np.isin(cls, BLOCKED_CLASSES).astype(np.uint8) * 255
        tb = frame.from_photo_img(blocked, camera, cv.INTER_NEAREST) > 0
        inside = frame.from_photo_img(np.full(photo.shape[:2], 255, np.uint8), camera, cv.INTER_NEAREST) > 0
        step = 16
        yy, xx = np.mgrid[0:frame.h:step, 0:frame.w:step]
        ground = frame.to_ground(np.column_stack([xx.ravel(), yy.ravel()]))
        lo, hi = camera.ppf(camera.to_photo(ground))
        ppf = cv.resize(np.sqrt(lo * hi).reshape(yy.shape).astype(np.float32), (frame.w, frame.h))
        grow = max(3, int(round(6.0 / res)) | 1)
        near = cv.dilate(tl.astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0
        det = detect(td, near & inside, tb, ppf)
        strokes = _component_strokes(det, frame, settings, f"region{region_no:02d}")
        all_strokes.extend(strokes)
        receipts.append(dict(region=region_no, ground_bounds=[round(float(v), 3) for v in bounds],
                             frame_size=[frame.w, frame.h], resolution_ft=res,
                             blocked_cells=int(tb.sum()), paint_components=len(strokes),
                             detector_cells=int(np.count_nonzero(det))))
        if debug_dir:
            debug_dir.mkdir(parents=True, exist_ok=True)
            cv.imwrite(str(debug_dir / f"region-{region_no:02d}-topdown.jpg"), td,
                       [cv.IMWRITE_JPEG_QUALITY, 92])
            cv.imwrite(str(debug_dir / f"region-{region_no:02d}-blocked.png"), tb.astype(np.uint8) * 255)
            cv.imwrite(str(debug_dir / f"region-{region_no:02d}-det.png"), det)
        del td, tl, tb, inside, ppf, det, frame
    return all_strokes, receipts


def _shared_corners(lines: list[dict], camera: Ground, settings: Settings) -> list[dict]:
    """Old endpoints used by two or more line records, including cross-group links."""
    endpoints: list[tuple[str, str | None, np.ndarray, float | None]] = []
    for rec in lines:
        pts = _points(rec)
        if pts is None:
            continue
        group = rec.get("group") or rec.get("row")
        for p in (pts[0], pts[-1]):
            ppf = camera_ppf(camera, p.reshape(1, 2))
            uncertainty = None if ppf is None else settings.uncertainty_px / ppf
            endpoints.append((str(rec["id"]), str(group) if group else None, p, uncertainty))
    corners = []
    parent = list(range(len(endpoints)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[rb] = ra

    for i, a in enumerate(endpoints):
        for j in range(i + 1, len(endpoints)):
            b = endpoints[j]
            if a[3] is None or b[3] is None:
                near = float(np.linalg.norm(a[2] - b[2])) <= 1e-6
            else:
                near = float(np.linalg.norm(a[2] - b[2])) <= 2.0 * max(a[3], b[3])
            if near:
                union(i, j)
    clusters: dict[int, list[tuple[str, str | None, np.ndarray, float | None]]] = {}
    for i, endpoint in enumerate(endpoints):
        clusters.setdefault(root(i), []).append(endpoint)
    for cluster in clusters.values():
        ids = sorted({item[0] for item in cluster})
        if len(ids) < 2:
            continue
        coords = np.asarray([item[2] for item in cluster])
        values = [item[3] for item in cluster]
        groups = sorted({item[1] for item in cluster if item[1]})
        corners.append(dict(group=groups[0] if len(groups) == 1 else ", ".join(groups),
                            groups=groups, ids=ids, point=coords.mean(axis=0).tolist(),
                            uncertainty_ft=None if any(v is None for v in values) else max(values)))
    return corners


def _corner_gap(corner: dict, records_by_id: dict[str, dict]) -> float:
    p = np.asarray(corner["point"], dtype=float)
    endpoints = []
    for ident in corner["ids"]:
        rec = records_by_id.get(ident)
        pts = _points(rec) if rec else None
        if pts is None:
            return float("inf")
        endpoints.append(pts[int(np.argmin(np.linalg.norm(pts - p, axis=1)))])
    if len(endpoints) < 2:
        return 0.0
    return max(float(np.linalg.norm(a - b)) for i, a in enumerate(endpoints) for b in endpoints[i + 1:])


def gate_trace(prior: dict, candidate: dict, observed: list[dict], camera: Ground,
               settings: Settings = Settings()) -> tuple[dict, list[dict], dict]:
    """Keep changed trace lines only on hard-gated paint evidence with significant improvement."""
    old, new, changes = _changed(prior, candidate)
    old_match = match_lines(list(old.values()), observed, camera, settings)
    new_match = match_lines(list(new.values()), observed, camera, settings)
    out = deepcopy(prior)
    out_lines = {ident: deepcopy(rec) for ident, rec in old.items()}
    ledger = []
    for ident, (before_line, after_line) in changes.items():
        before = old_match.get(ident)
        after = new_match.get(ident)
        row = dict(id=ident, before=before, after=after, status="rejected", reason="prior retained")
        if after_line is None:
            row["reason"] = "candidate removed prior line; no new paint observation proves removal"
        elif not after or not after.get("matched"):
            row["reason"] = "candidate has no stroke inside camera-scaled distance, angle and overlap limits"
        elif before_line is None:
            old_observed = {m.get("observed_id") for m in old_match.values() if m.get("matched")}
            if after.get("observed_id") in old_observed:
                row["reason"] = "candidate reuses an observed stroke already explained by a prior line"
            else:
                out_lines[ident] = deepcopy(after_line)
                row.update(status="kept", reason="new line has unique observed paint evidence")
        elif not before or not before.get("matched"):
            out_lines[ident] = deepcopy(after_line)
            row.update(status="kept", reason="new line matches observed paint; prior line has no match")
        else:
            uncertainty = max(float(before.get("uncertainty_ft") or 0),
                              float(after.get("uncertainty_ft") or 0))
            improvement = float(before["distance_ft"]) - float(after["distance_ft"])
            row["uncertainty_ft"] = uncertainty
            row["distance_improvement_ft"] = improvement
            if improvement > uncertainty:
                out_lines[ident] = deepcopy(after_line)
                row.update(status="kept", reason="paint distance improves by more than local one-pixel uncertainty")
            else:
                row["reason"] = "paint-distance gain does not exceed local one-pixel uncertainty"
        ledger.append(row)

    # Keep old deletions and new additions only when their corresponding line decisions passed.
    accepted = {row["id"] for row in ledger if row["status"] == "kept"}
    candidate_zone_by_id = {z["id"]: z for z in candidate.get("zones", [])}
    old_zone_ids = {z["id"] for z in prior.get("zones", [])}
    zone_members: dict[str, set[str]] = {}
    for ident, (_, after_line) in changes.items():
        if after_line and after_line.get("zone"):
            zone_members.setdefault(after_line["zone"], set()).add(ident)
    accepted_zone_ids = {zid for zid, members in zone_members.items() if members and members <= accepted}
    zones = {z["id"]: deepcopy(z) for z in prior.get("zones", [])}
    for zid in accepted_zone_ids - old_zone_ids:
        if zid in candidate_zone_by_id:
            zones[zid] = deepcopy(candidate_zone_by_id[zid])
    # Zones whose same ID changed are only updated when their changed line members all passed.
    for zid, z in candidate_zone_by_id.items():
        if zid not in old_zone_ids:
            continue
        if prior.get("zones", []) and next((x for x in prior["zones"] if x["id"] == zid), None) != z:
            members = {i for i, pair in changes.items()
                       if (pair[0] and pair[0].get("zone") == zid) or
                       (pair[1] and pair[1].get("zone") == zid)}
            if members and members <= accepted:
                zones[zid] = deepcopy(z)
    out["lines"] = list(out_lines.values())
    out["zones"] = list(zones.values())
    old_grid_ids = {str(g.get("id")): g for g in prior.get("grids", [])}
    candidate_grid_ids = {str(g.get("id")): g for g in candidate.get("grids", [])}
    grids = deepcopy(old_grid_ids)
    for gid, grid in candidate_grid_ids.items():
        if gid not in old_grid_ids:
            refs = set(grid.get("zones", []))
            if refs and refs <= accepted_zone_ids | old_zone_ids and refs & accepted_zone_ids:
                grids[gid] = deepcopy(grid)
        elif grid != old_grid_ids[gid]:
            refs = set(grid.get("zones", []))
            members = {i for i, pair in changes.items()
                       if (pair[0] and pair[0].get("zone") in refs) or
                       (pair[1] and pair[1].get("zone") in refs)}
            if members and members <= accepted:
                grids[gid] = deepcopy(grid)
    out["grids"] = list(grids.values())
    # Shared corners are part of the prior geometry contract. Roll back a group if an accepted move breaks one.
    prior_corners = _shared_corners(list(old.values()), camera, settings)
    output_by_id = {rec["id"]: rec for rec in out["lines"]}
    reverted_groups = set()
    reverted_ids = set()
    corner_rows = []
    for corner in prior_corners:
        gap = _corner_gap(corner, output_by_id)
        ppf = camera_ppf(camera, np.asarray([corner["point"]], dtype=float))
        tolerance = None if ppf is None else 2.0 * settings.uncertainty_px / ppf
        available = tolerance is not None
        passed = bool(available and gap <= tolerance)
        corner_rows.append(dict(corner, uncertainty_ft=None if ppf is None else settings.uncertainty_px / ppf,
                                tolerance_ft=tolerance, gap_ft=gap, measurement_available=available,
                                passed=passed, prior_retained=not available))
        if not passed:
            reverted_groups.update(corner.get("groups", []))
            reverted_ids.update(corner["ids"])
    if reverted_groups or reverted_ids:
        for row in ledger:
            prior_line = old.get(row["id"])
            group = (prior_line or {}).get("group") or (prior_line or {}).get("row")
            if (group in reverted_groups or row["id"] in reverted_ids) and row["status"] == "kept":
                out_lines[row["id"]] = deepcopy(prior_line) if prior_line else out_lines.pop(row["id"], None)
                row.update(status="rejected", reason="group reverted to preserve a shared prior corner")
        out["lines"] = [rec for rec in out_lines.values() if rec is not None]
        output_by_id = {rec["id"]: rec for rec in out["lines"]}
        corner_rows = []
        for corner in prior_corners:
            gap = _corner_gap(corner, output_by_id)
            ppf = camera_ppf(camera, np.asarray([corner["point"]], dtype=float))
            tolerance = None if ppf is None else 2.0 * settings.uncertainty_px / ppf
            corner_rows.append(dict(corner, uncertainty_ft=None if ppf is None else settings.uncertainty_px / ppf,
                                    tolerance_ft=tolerance, gap_ft=gap,
                                    measurement_available=tolerance is not None,
                                    passed=None if tolerance is None else gap <= tolerance,
                                    prior_retained=tolerance is None))
    report = dict(settings=asdict(settings), changed_lines=len(changes),
                  kept=sum(r["status"] == "kept" for r in ledger),
                  rejected=sum(r["status"] == "rejected" for r in ledger),
                  shared_corners=len(corner_rows),
                  corner_failures=sum(r["passed"] is False for r in corner_rows),
                  corners_without_uncertainty=sum(not r["measurement_available"] for r in corner_rows),
                  corners=corner_rows)
    return out, ledger, report


def run(prior_path: Path, candidate_path: Path, out_path: Path, ledger_path: Path,
        enabled: bool = False, photo_path: Path | None = None, camera_path: Path | None = None,
        lot_path: Path | None = None, map_path: Path | None = None,
        debug_dir: Path | None = None, settings: Settings = Settings()) -> dict[str, Any]:
    """CLI entry. Off is a byte-preserving copy; on detects and gates each changed trace line."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    if not enabled:
        shutil.copyfile(candidate_path, out_path)
        receipt = dict(enabled=False, candidate_bytes_preserved=True, changed_lines=0, kept=0, rejected=0)
        ledger_path.write_text(json.dumps(receipt, indent=2) + "\n")
        return receipt
    required = {"photo": photo_path, "camera": camera_path, "lot": lot_path, "map": map_path}
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError("paint gate needs " + ", ".join(missing))
    prior = json.loads(prior_path.read_text())
    candidate = json.loads(candidate_path.read_text())
    old, new, changes = _changed(prior, candidate)
    changed_records = [rec for pair in changes.values() for rec in pair if rec is not None]
    observed, receipts = extract_observed(photo_path, camera_path, lot_path, map_path, changed_records,
                                          settings, debug_dir)
    camera = Ground.load(camera_path)
    gated, rows, summary = gate_trace(prior, candidate, observed, camera, settings)
    out_path.write_text(json.dumps(gated, indent=1) + "\n")
    ledger_path.write_text(json.dumps(dict(enabled=True, detection=receipts, observed=observed,
                                           summary=summary, lines=rows), indent=1, allow_nan=False) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--paint-gate", action="store_true", default=False,
                        help="enable the evidence gate; omitted means byte-preserving pass-through")
    parser.add_argument("--photo", type=Path)
    parser.add_argument("--camera", type=Path)
    parser.add_argument("--lot", type=Path)
    parser.add_argument("--map", type=Path)
    parser.add_argument("--debug-dir", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(run(args.prior, args.candidate, args.out, args.ledger, args.paint_gate,
                         args.photo, args.camera, args.lot, args.map, args.debug_dir), indent=2))


if __name__ == "__main__":
    main()
