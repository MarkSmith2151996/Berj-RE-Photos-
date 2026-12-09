#!/usr/bin/env python3
"""Legacy RE-002/RE-005 finishing and shared source-quality measurements.

The RE-007 default CLI uses daylight_stack.finish_stack; this module's existing
finish implementation remains available through run.py --legacy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

DAYLIGHT_WARM_SATURATION = 0.10
DAYLIGHT_WARM_VALUE = 0.60

def finish(original_path: Path, lighting_path: Path, reference_path: Path, output_path: Path,
           grade_strength: float = 0.35, restore_masks: dict[str, np.ndarray] | None = None,
           daylight_lights: bool = True, *, radius: int = 17, sky_sigma: float = 9.0,
           sky_structure: bool = False) -> dict:
    """Low band from the generated daylight image, fine detail from the original.

    ``radius`` (the Lab split) and ``sky_sigma`` (the sky blend edge) are pixel
    sizes tuned on a 5280-wide photo; callers on another size pass them scaled.
    ``sky_structure`` keeps thin dark things the original shows against the sky
    (bare branches, wires, pole and spire tips) out of the replaced sky, so they
    come from the original's detail instead of the generation's soft copy.
    """
    original = cv2.imread(str(original_path))
    lighting = cv2.imread(str(lighting_path))
    reference = cv2.imread(str(reference_path))
    if original is None or lighting is None or reference is None:
        raise ValueError("Could not read one or more input images")
    h, w = original.shape[:2]
    lighting = cv2.resize(lighting, (w, h), interpolation=cv2.INTER_CUBIC)
    reference = cv2.resize(reference, (w, h), interpolation=cv2.INTER_AREA)
    # Edge-aware detail transfer: guided-filter each generated Lab channel using
    # the original image as guide, so low-frequency chroma cannot bleed across
    # high-contrast object boundaries.
    src = cv2.cvtColor(original, cv2.COLOR_BGR2LAB).astype(np.float32)
    gen = cv2.cvtColor(lighting, cv2.COLOR_BGR2LAB).astype(np.float32)
    guide = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    def guided(channel: np.ndarray, radius: int = radius, eps: float = 0.01) -> np.ndarray:
        mean_i = cv2.boxFilter(guide, -1, (2*radius+1, 2*radius+1))
        mean_p = cv2.boxFilter(channel, -1, (2*radius+1, 2*radius+1))
        corr_i = cv2.boxFilter(guide*guide, -1, (2*radius+1, 2*radius+1))
        corr_ip = cv2.boxFilter(guide*channel, -1, (2*radius+1, 2*radius+1))
        var_i = corr_i - mean_i*mean_i
        cov_ip = corr_ip - mean_i*mean_p
        a = cov_ip / (var_i + eps)
        b = mean_p - a*mean_i
        return cv2.boxFilter(a, -1, (2*radius+1, 2*radius+1))*guide + cv2.boxFilter(b, -1, (2*radius+1, 2*radius+1))
    out_lab = src.copy()
    for channel in range(3):
        low_src = guided(src[..., channel])
        low_gen = guided(gen[..., channel])
        out_lab[..., channel] = np.clip(low_gen + src[..., channel] - low_src, 0, 255)
    detail = cv2.cvtColor(np.uint8(out_lab), cv2.COLOR_LAB2BGR)
    # Coarse automatic sky outline: upper image, blue/bright pixels; soften tree boundary.
    hsv = cv2.cvtColor(lighting, cv2.COLOR_BGR2HSV)
    yy = np.arange(h)[:, None]
    sky = ((yy < int(h * .48)) & (hsv[..., 0] > 78) & (hsv[..., 0] < 135) & (hsv[..., 1] > 20))
    thin_pixels, relit = 0, None
    thin = None
    if sky_structure:
        # Dark detail narrower than the Lab split, measured on the original against its own sky.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
        hat = cv2.morphologyEx(cv2.cvtColor(original, cv2.COLOR_BGR2GRAY), cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
        near_sky = cv2.dilate(sky.astype(np.uint8), kernel) > 0
        level = hat[sky]
        spread = float(1.4826*np.median(np.abs(level - np.median(level)))) if level.size else 0.0
        thin = (hat > max(12.0, float(np.median(level)) + 6*spread if level.size else 12.0)) & near_sky
        # Only detail rooted in the scene counts: grain and cloud filaments float free in the sky.
        # A branch or wire reaches, through other dark things, something solid well clear of the sky.
        shade = cv2.cvtColor(lighting, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
        dark = ~sky & (shade < (float(np.median(shade[sky])) if sky.any() else 255.0) - 25)
        count, labels = cv2.connectedComponents((thin | dark).astype(np.uint8), connectivity=8)
        rooted = np.zeros(count, bool)
        rooted[np.unique(labels[dark & ~near_sky])] = True
        rooted[0] = False
        thin &= rooted[labels]
        thin_pixels = int((thin & sky).sum())
        sky = sky & ~thin
    # Let the generated sky occupy the sky-colored region only; keep a smooth boundary.
    sky_mask = cv2.GaussianBlur(sky.astype(np.float32), (0, 0), sky_sigma)[..., None]
    if thin is not None:
        sky_mask = sky_mask * (1 - cv2.GaussianBlur(thin.astype(np.float32), (0, 0), max(.7, sky_sigma/4))[..., None])
    detail = np.uint8(np.clip(detail.astype(np.float32) * (1 - sky_mask) + lighting * sky_mask, 0, 255))
    if thin is not None and thin.any():
        # The transfer leaves such detail pale and sky-coloured against a sky that changed
        # underneath it. Where it lost more than half its depth, give it the depth it had in the
        # original, measured from the new sky right around it and scaled to the relit solid scene
        # (a dusk silhouette is not black at noon), and that scene's colour, muted.
        lab = cv2.cvtColor(detail, cv2.COLOR_BGR2LAB).astype(np.float32)
        level = lab[..., 0]
        scene = ~sky & ~thin & ~near_sky & (np.arange(h)[:, None] < int(h * .48) + 2*radius)
        if sky.any():
            scene &= level < float(np.median(level[sky])) - 25
        if scene.sum() > 500:
            relit = float(np.median(level[scene]))
            around = cv2.morphologyEx(level, cv2.MORPH_CLOSE, kernel)
            faded = thin & (around - level < .5 * hat)
            weight = cv2.GaussianBlur(faded.astype(np.float32), (0, 0), .7)
            # The original's depth is rescaled so its deepest detail lands on the relit scene level:
            # the detail keeps its own light and shade instead of one flat tone.
            scale = float(np.clip((np.median(around[thin]) - relit) / max(1.0, np.percentile(hat[thin], 90)), 0, 1))
            lab[..., 0] = level * (1 - weight) + np.minimum(level, np.maximum(around - scale * hat, relit)) * weight
            # Colour follows depth: a pixel left as bright as the sky keeps the sky's colour.
            depth = weight * np.clip((around - lab[..., 0]) / np.maximum(around - relit, 1), 0, 1)
            for channel in (1, 2):
                tone = 128 + .5 * (float(np.median(lab[..., channel][scene])) - 128)
                lab[..., channel] = lab[..., channel] * (1 - depth) + tone * depth
            touched = weight > .004      # every other pixel stays bit-identical (no Lab round trip)
            detail[touched] = cv2.cvtColor(np.uint8(np.clip(lab, 0, 255)), cv2.COLOR_LAB2BGR)[touched]
            thin_pixels = int(faded.sum())
    # Mild global look match using channel means/stds; bounded strength avoids overfitting.
    strength = float(np.clip(grade_strength, 0, 1))
    ref = reference.astype(np.float32)
    cur = detail.astype(np.float32)
    for c in range(3):
        mu, sd = cur[..., c].mean(), cur[..., c].std() + 1e-5
        rmu, rsd = ref[..., c].mean(), ref[..., c].std() + 1e-5
        matched = (cur[..., c] - mu) * np.clip(rsd / sd, .7, 1.3) + rmu
        cur[..., c] = cur[..., c] * (1-strength) + matched * strength
    # Small source-detail recovery offsets interpolation softening without
    # changing broad color or geometry; answer-key areas are restored afterward.
    cur += 0.025 * (cur - cv2.GaussianBlur(cur, (0, 0), 0.8))
    light_pixel_count = 0
    if daylight_lights and restore_masks is not None:
        light_pixels = restore_masks["light_pixels"] > 0
        light_pixel_count = int(light_pixels.sum())
        hsv_result = cv2.cvtColor(np.uint8(np.clip(cur, 0, 255)), cv2.COLOR_BGR2HSV)
        hsv_result[..., 1][light_pixels] = np.uint8(hsv_result[..., 1][light_pixels] * DAYLIGHT_WARM_SATURATION)
        hsv_result[..., 2][light_pixels] = np.uint8(hsv_result[..., 2][light_pixels] * DAYLIGHT_WARM_VALUE)
        cur = cv2.cvtColor(hsv_result, cv2.COLOR_HSV2BGR).astype(np.float32)
    # Protected/no-touch zones receive the identical daylight base; no rectangle
    # restore or broad feather is applied, avoiding the former dark boundary band.
    cv2.imwrite(str(output_path), np.uint8(np.clip(cur, 0, 255)))
    return {"output": str(output_path), "grade_strength": strength, "smoothing": "original-guided Lab low-frequency transfer with original high-frequency detail",
            "daylight_lights": bool(daylight_lights), "light_candidate_pixels_modified": light_pixel_count,
            "radius": radius, "sky_sigma": sky_sigma, "sky_structure": bool(sky_structure), "sky_structure_pixels": thin_pixels, "sky_structure_floor_l": relit,
            "sky_mask_fraction": float(sky.mean()), "sky_mask_method": "upper-48%-bounded HSV blue threshold"}


def grid_regions(shape: tuple[int, int], rows: int = 3, columns: int = 3) -> dict[str, tuple[int, int, int, int]]:
    """Photo-agnostic measurement windows: an even grid plus the full frame."""
    h, w = shape[:2]
    regions = {f"r{i+1}c{j+1}": (w*j//columns, h*i//rows, w*(j+1)//columns, h*(i+1)//rows)
               for i in range(rows) for j in range(columns)}
    regions["full_image"] = (0, 0, w, h)
    return regions


def quality(original: np.ndarray, candidate: np.ndarray,
            regions: dict[str, tuple[int, int, int, int]] | None = None) -> dict:
    """Sharpness and edge agreement against the source.

    ``regions`` maps names to xyxy windows in this photo's frame; omitted, the
    Fraser review windows are used (they only exist in a 5280x3956 frame).
    """
    gray = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)
    source_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if regions is None:
        regions = {"pylon_sign": (1530,2030,2250,2910), "savvy_building": (3530,2780,w,h),
                   "parking_lot": (1700,2850,4600,3900), "school_field": (0,1000,3200,1950), "full_image": (0,0,w,h)}
    results = {}
    for name, (x0,y0,x1,y1) in regions.items():
        a, b = source_gray[y0:y1,x0:x1], gray[y0:y1,x0:x1]
        ea, eb = cv2.Canny(a,70,160).astype(np.float32), cv2.Canny(b,70,160).astype(np.float32)
        corr = float(np.corrcoef(ea.ravel(), eb.ravel())[0,1]) if ea.size and ea.std() and eb.std() else 0.0
        results[name] = {"laplacian_variance": float(cv2.Laplacian(b,cv2.CV_64F).var()), "edge_correlation": corr}
    return results


def main() -> None:
    p=argparse.ArgumentParser()
    p.add_argument("original",type=Path); p.add_argument("lighting",type=Path); p.add_argument("reference",type=Path)
    p.add_argument("output",type=Path); p.add_argument("--grade-strength",type=float,default=.35)
    a=p.parse_args(); print(json.dumps(finish(a.original,a.lighting,a.reference,a.output,a.grade_strength),indent=2))

if __name__ == "__main__": main()
