#!/usr/bin/env python3
"""Deterministic Fraser finishing: transfer lighting, protect detail, and grade."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def finish(original_path: Path, lighting_path: Path, reference_path: Path, output_path: Path,
           grade_strength: float = 0.35) -> dict:
    original = cv2.imread(str(original_path))
    lighting = cv2.imread(str(lighting_path))
    reference = cv2.imread(str(reference_path))
    if original is None or lighting is None or reference is None:
        raise ValueError("Could not read one or more input images")
    h, w = original.shape[:2]
    lighting = cv2.resize(lighting, (w, h), interpolation=cv2.INTER_CUBIC)
    reference = cv2.resize(reference, (w, h), interpolation=cv2.INTER_AREA)
    # Transfer smooth Lab illumination/chroma while retaining source high-frequency structure.
    src = cv2.cvtColor(original, cv2.COLOR_BGR2LAB).astype(np.float32)
    gen = cv2.cvtColor(lighting, cv2.COLOR_BGR2LAB).astype(np.float32)
    base = cv2.GaussianBlur(src, (0, 0), 17)
    target = cv2.GaussianBlur(gen, (0, 0), 17)
    out_lab = src.copy()
    out_lab[..., 0] = np.clip(target[..., 0] + src[..., 0] - base[..., 0], 0, 255)
    out_lab[..., 1:] = np.clip(target[..., 1:] + (src[..., 1:] - base[..., 1:]) * 0.5, 0, 255)
    detail = cv2.cvtColor(np.uint8(out_lab), cv2.COLOR_LAB2BGR)
    # Coarse automatic sky outline: upper image, blue/bright pixels; soften tree boundary.
    hsv = cv2.cvtColor(lighting, cv2.COLOR_BGR2HSV)
    yy = np.arange(h)[:, None]
    sky = ((yy < int(h * .48)) & (hsv[..., 0] > 78) & (hsv[..., 0] < 135) & (hsv[..., 1] > 20))
    # Let the generated sky occupy the sky-colored region only; keep a smooth boundary.
    sky_mask = cv2.GaussianBlur(sky.astype(np.float32), (0, 0), 9)[..., None]
    detail = np.uint8(np.clip(detail.astype(np.float32) * (1 - sky_mask) + lighting * sky_mask, 0, 255))
    # Mild global look match using channel means/stds; bounded strength avoids overfitting.
    strength = float(np.clip(grade_strength, 0, 1))
    ref = reference.astype(np.float32)
    cur = detail.astype(np.float32)
    for c in range(3):
        mu, sd = cur[..., c].mean(), cur[..., c].std() + 1e-5
        rmu, rsd = ref[..., c].mean(), ref[..., c].std() + 1e-5
        matched = (cur[..., c] - mu) * np.clip(rsd / sd, .7, 1.3) + rmu
        cur[..., c] = cur[..., c] * (1-strength) + matched * strength
    cv2.imwrite(str(output_path), np.uint8(np.clip(cur, 0, 255)))
    return {"output": str(output_path), "grade_strength": strength, "blur_sigma": 17,
            "sky_mask_fraction": float(sky.mean()), "sky_mask_method": "upper-48%-bounded HSV blue threshold"}


def quality(original: np.ndarray, candidate: np.ndarray) -> dict:
    gray = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)
    source_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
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
