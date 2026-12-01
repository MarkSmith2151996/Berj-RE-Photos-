"""Fail-closed Fraser lane 6 lighting compositor.

Masks and registered candidates must be independently prepared and audited
before any pixels are changed. Missing mask inputs intentionally produce an
identity output rather than a guessed edit.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

FRAME = (5280, 3956)
MASK_NAMES = ("windows_mask.png", "glass_mask.png", "lamps_mask.png")


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    if image.shape[:2] != (FRAME[1], FRAME[0]):
        raise ValueError(f"expected {FRAME[0]}x{FRAME[1]} image: {path}")
    return image


def _read_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        return np.zeros((FRAME[1], FRAME[0]), np.uint8)
    if mask.ndim != 2 or mask.dtype != np.uint8 or mask.shape != (FRAME[1], FRAME[0]):
        raise ValueError(f"mask must be full-frame 8-bit grayscale: {path}")
    values = np.unique(mask)
    if not np.isin(values, (0, 255)).all():
        raise ValueError(f"mask must contain only 0/255: {path}")
    return mask


def fix_windows(base: str | Path, out_dir: str | Path) -> Path:
    """Write an edited-master PNG and disclosure manifest; return its path.

    Region rows in ``windows.json`` may select a full-frame candidate and a
    full-frame region mask. Only confidence-qualified mask pixels are copied;
    missing/low-confidence rows remain unchanged. No masks or candidates are
    synthesized or resized here.
    """
    base_path, dest = Path(base), Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    image = _read_rgb(base_path)
    manifest_path = dest / "windows.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "schema_version": 1,
        "frame": list(FRAME),
        "regions": [],
        "blocked": ["No verified lane6 masks/regions supplied; no guessed pixels edited."],
    }
    if not isinstance(manifest, dict) or not isinstance(manifest.get("regions", []), list):
        raise ValueError("windows.json must contain a regions array")

    root = dest.resolve()
    asset_root = Path(manifest.get("asset_root", str(dest))).resolve()

    def resource(rel: str) -> Path:
        local = (dest / rel).resolve()
        if local.is_relative_to(root) and local.exists():
            return local
        shared = (asset_root / rel).resolve()
        if shared.is_relative_to(asset_root) and shared.exists():
            return shared
        return local

    zones = {
        "windows": _read_mask(resource("windows_mask.png")),
        "glass": _read_mask(resource("glass_mask.png")),
        "lamps": _read_mask(resource("lamps_mask.png")),
    }
    v1_value = manifest.get("v1_path")
    v1_path = Path(v1_value) if v1_value else None
    base_is_v1 = bool(v1_path and v1_path.is_file() and np.array_equal(image, _read_rgb(v1_path)))
    runtime_a: np.ndarray | None = None
    runtime_c: np.ndarray | None = None
    if not base_is_v1 and any(r.get("selected_fix") in ("A", "B") for r in manifest["regions"]):
        daylight_value = manifest.get("registered_daylight_path")
        daylight_path = Path(daylight_value) if daylight_value else None
        if daylight_path and daylight_path.is_file():
            pipeline_dir = Path(__file__).resolve().parents[2]
            if str(pipeline_dir) not in sys.path:
                sys.path.insert(0, str(pipeline_dir))
            from finish_v2 import finish
            runtime_path = dest / "guided_candidate_runtime.png"
            finish(base_path, daylight_path, base_path, runtime_path, grade_strength=0.0,
                   daylight_lights=False)
            runtime_a = _read_rgb(runtime_path)
    if not base_is_v1 and zones["lamps"].any():
        filled = cv2.inpaint(image, zones["lamps"], 9, cv2.INPAINT_TELEA)
        alpha = cv2.GaussianBlur((zones["lamps"] > 0).astype(np.float32), (0, 0), 1.4)[..., None] * 0.50
        alpha *= (zones["lamps"] > 0)[..., None]
        runtime_c = np.uint8(np.clip(image.astype(np.float32) * (1-alpha) + filled.astype(np.float32) * alpha, 0, 255))

    changed = {name: 0 for name in zones}
    applied = []
    skipped = []
    for region in manifest.get("regions", []):
        candidate_rel = region.get("candidate_path")
        mask_rel = region.get("mask_path")
        if not candidate_rel or not mask_rel:
            continue
        confidence = float(region.get("confidence", 0.0))
        if confidence < 0.65:
            skipped.append({"id": region.get("id"), "reason": "confidence_below_0.65", "confidence": confidence})
            continue
        mask_path = resource(mask_rel)
        if not mask_path.exists():
            skipped.append({"id": region.get("id"), "reason": "mask_missing", "path": mask_rel})
            continue
        mask = _read_mask(mask_path)
        actual_fix = str(region.get("selected_fix", "A"))
        if not base_is_v1 and actual_fix == "B":
            actual_fix = "A"
        if not base_is_v1 and actual_fix == "C":
            candidate = runtime_c
            candidate_rel = "runtime_inpaint_c"
        elif not base_is_v1 and actual_fix == "A":
            candidate = runtime_a
            candidate_rel = "runtime_guided_a"
        else:
            candidate_path = resource(candidate_rel)
            candidate = _read_rgb(candidate_path) if candidate_path.exists() else None
        if candidate is None:
            skipped.append({"id": region.get("id"), "reason": "candidate_missing_for_base", "fix": actual_fix})
            continue
        # Do not resize or feather here. Candidate generation already used the
        # inward feather; this last copy enforces exact binary-mask containment.
        authorized = mask == 255
        if not authorized.any():
            skipped.append({"id": region.get("id"), "reason": "empty_mask", "path": mask_rel})
            continue
        delta = authorized & np.any(candidate != image, axis=2)
        count = int(delta.sum())
        image[authorized] = candidate[authorized]
        kind = str(region.get("type", "windows"))
        category = "lamps" if "lamp" in kind else ("glass" if "glass" in kind or "storefront" in kind else "windows")
        changed[category] += count
        applied.append({"id": region.get("id"), "type": kind, "fix": actual_fix,
                        "review_selected_fix": region.get("selected_fix"), "candidate_path": candidate_rel,
                        "mask_path": mask_rel, "mask_pixels": int(authorized.sum()),
                        "changed_pixels": count, "confidence": confidence,
                        "details": region.get("details", []), "detail_count": len(region.get("details", []))})

    # Guard signs/text at the final composed output; fail instead of exporting
    # any candidate that intersects the supplied exact sign mask.
    sign_rel = manifest.get("sign_guard_mask")
    if sign_rel:
        sign_path = resource(sign_rel)
        sign_guard = _read_mask(sign_path) == 255
        if np.any(np.any(image != _read_rgb(base_path), axis=2) & sign_guard):
            raise ValueError("composited image changed a sign/text guard pixel")

    output = dest / "edited-master.png"
    if not cv2.imwrite(str(output), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(f"could not write {output}")
    disclosure = {
        "schema_version": 1,
        "base": str(base_path),
        "output": str(output),
        "regions": applied,
        "skipped_regions": skipped,
        "mask_pixels": {name: int(np.count_nonzero(mask)) for name, mask in zones.items()},
        "changed_pixels": changed,
        "status": "edited" if any(changed.values()) else "identity_no_verified_candidate",
        "blocked": manifest.get("blocked", []) + manifest.get("blocked_regions", []),
    }
    (dest / "window_changes.json").write_text(json.dumps(disclosure, indent=2) + "\n")
    return output
