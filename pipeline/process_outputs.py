#!/usr/bin/env python3
"""Normalize generated outputs, register them, restore OCR-detected sign text, and make review sheets."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def register(source_path: Path, generated_path: Path, output_path: Path) -> dict[str, object]:
    source = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    generated = cv2.imread(str(generated_path), cv2.IMREAD_COLOR)
    if source is None or generated is None:
        raise ValueError("Could not decode source or generated image")
    height, width = source.shape[:2]
    generated = cv2.resize(generated, (width, height), interpolation=cv2.INTER_CUBIC)
    # Feature match at reduced resolution for speed, then scale the homography back.
    scale = min(1.0, 1400 / max(width, height))
    src_small = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gen_small = cv2.resize(generated, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(nfeatures=10000)
    kp_src, desc_src = sift.detectAndCompute(cv2.cvtColor(src_small, cv2.COLOR_BGR2GRAY), None)
    kp_gen, desc_gen = sift.detectAndCompute(cv2.cvtColor(gen_small, cv2.COLOR_BGR2GRAY), None)
    if desc_src is None or desc_gen is None:
        raise ValueError("SIFT could not find descriptors for registration")
    pairs = cv2.BFMatcher().knnMatch(desc_gen, desc_src, k=2)
    good = [m for m, n in pairs if m.distance < 0.72 * n.distance]
    if len(good) < 8:
        raise ValueError(f"Insufficient homography matches: {len(good)}")
    p_gen = np.float32([kp_gen[m.queryIdx].pt for m in good])
    p_src = np.float32([kp_src[m.trainIdx].pt for m in good])
    h_small, inliers = cv2.findHomography(p_gen, p_src, cv2.RANSAC, 4.0)
    if h_small is None:
        raise ValueError("Homography estimation failed")
    scale_matrix = np.diag([1 / scale, 1 / scale, 1])
    homography = scale_matrix @ h_small @ np.linalg.inv(scale_matrix)
    warped = cv2.warpPerspective(generated, homography, (width, height), flags=cv2.INTER_CUBIC)
    # Constrained dense local refinement accommodates small residual warps without large jumps.
    original_gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(original_gray, warped_gray, None, 0.5, 4, 31, 3, 5, 1.2, 0)
    flow = np.clip(flow, -6.0, 6.0)
    map_x, map_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    aligned = cv2.remap(warped, map_x + flow[..., 0], map_y + flow[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), aligned)
    inlier_count = int(inliers.sum()) if inliers is not None else 0
    return {"matches": len(good), "homography_inliers": inlier_count, "inlier_fraction": inlier_count / len(good), "local_flow_clamp_px": 6}


def restore_sign_text(source_path: Path, registered_path: Path, output_path: Path, boxes_path: Path) -> dict[str, object]:
    source = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    target = cv2.imread(str(registered_path), cv2.IMREAD_COLOR)
    h, w = source.shape[:2]
    # OCR records words and bounds; only high-confidence text in the property portion is restored.
    result = subprocess.run(["tesseract", str(source_path), "stdout", "--psm", "11", "tsv"], capture_output=True, text=True, check=True)
    lines = result.stdout.splitlines()
    if not lines:
        raise ValueError("Tesseract returned no OCR data")
    boxes: list[dict[str, object]] = []
    mask = np.zeros((h, w), dtype=np.uint8)
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) < 12:
            continue
        text = fields[11].strip()
        try:
            confidence = float(fields[10])
            left, top, bw, bh = map(int, fields[6:10])
        except ValueError:
            continue
        if confidence < 50 or len(text) < 2 or top < int(h * 0.42) or bw < 5 or bh < 5:
            continue
        # Preserve only glyph footprints, not whole sign backgrounds, to avoid importing dusk color.
        pad = max(1, round(min(bw, bh) * 0.12))
        x0, y0 = max(0, left - pad), max(0, top - pad)
        x1, y1 = min(w, left + bw + pad), min(h, top + bh + pad)
        mask[y0:y1, x0:x1] = 255
        boxes.append({"text": text, "confidence": confidence, "box": [left, top, bw, bh]})
    # Blur masks slightly and color-match source strokes to the registered daylight target.
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=1.4).astype(np.float32) / 255.0
    source_f = source.astype(np.float32)
    target_f = target.astype(np.float32)
    ys, xs = np.where(mask > 0.08)
    if len(xs):
        # Per-channel histogram shift is deliberately modest to preserve legibility and hue.
        for channel in range(3):
            delta = float(np.median(target_f[ys, xs, channel] - source_f[ys, xs, channel]))
            source_f[..., channel] = np.clip(source_f[..., channel] + delta, 0, 255)
    alpha = mask[..., None]
    restored = np.clip(target_f * (1 - alpha) + source_f * alpha, 0, 255).astype(np.uint8)
    cv2.imwrite(str(output_path), restored)
    boxes_path.write_text(json.dumps(boxes, indent=2))
    return {"ocr_text_regions": len(boxes), "boxes_file": str(boxes_path)}


def make_contact_sheet(images: list[tuple[str, Path]], output: Path, cell: tuple[int, int] = (660, 495)) -> None:
    columns = 2
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell[0], rows * (cell[1] + 42)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (label, path) in enumerate(images):
        image = Image.open(path).convert("RGB")
        image.thumbnail(cell, Image.Resampling.LANCZOS)
        x, y = (index % columns) * cell[0], (index // columns) * (cell[1] + 42)
        sheet.paste(image, (x, y + 32))
        draw.text((x + 8, y + 8), label, fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=92)


def seam_variants(base_path: Path, seam_path: Path, output_full: Path, output_bands: Path, width: int) -> dict[str, object]:
    base = cv2.imread(str(base_path), cv2.IMREAD_COLOR)
    seam = cv2.imread(str(seam_path), cv2.IMREAD_COLOR)
    if base is None or seam is None or base.shape != seam.shape:
        raise ValueError("Base and full seam-fix images must have matching decoded dimensions")
    height, image_width = base.shape[:2]
    output_full.parent.mkdir(parents=True, exist_ok=True)
    output_bands.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_full), seam)
    mask = np.zeros((height, image_width), dtype=np.float32)
    lines_x = [image_width // 4, image_width // 2, 3 * image_width // 4]
    lines_y = [height // 4, height // 2, 3 * height // 4]
    half = width // 2
    for x in lines_x:
        mask[:, max(0, x - half):min(image_width, x + half)] = 1.0
    for y in lines_y:
        mask[max(0, y - half):min(height, y + half), :] = 1.0
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(2.0, width / 5))
    blended = (base.astype(np.float32) * (1 - mask[..., None]) + seam.astype(np.float32) * mask[..., None]).clip(0, 255).astype(np.uint8)
    cv2.imwrite(str(output_bands), blended)
    return {"seam_lines": {"vertical_x": lines_x, "horizontal_y": lines_y}, "kept_band_width_px": width, "feather_sigma_px": max(2.0, width / 5)}


def pack_seams(base_path: Path, packed_path: Path, manifest_path: Path, band_width: int, kept_width: int) -> dict[str, object]:
    image = Image.open(base_path).convert("RGB")
    width, height = image.size
    broad = band_width
    seam_boxes = []
    for x in (width // 4, width // 2, 3 * width // 4):
        seam_boxes.append((max(0, x - broad // 2), 0, min(width, x + broad // 2), height))
    for y in (height // 4, height // 2, 3 * height // 4):
        seam_boxes.append((0, max(0, y - broad // 2), width, min(height, y + broad // 2)))
    cell_w, cell_h, gap = 960, 600, 24
    canvas = Image.new("RGB", (2 * cell_w + 3 * gap, 3 * cell_h + 4 * gap), "#f2f2f2")
    placements = []
    for i, box in enumerate(seam_boxes):
        strip = image.crop(box)
        strip.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
        cell_x, cell_y = gap + (i % 2) * (cell_w + gap), gap + (i // 2) * (cell_h + gap)
        offset = ((cell_w - strip.width) // 2, (cell_h - strip.height) // 2)
        canvas.paste(strip, (cell_x + offset[0], cell_y + offset[1]))
        placements.append({"box": list(box), "cell": [cell_x, cell_y, cell_w, cell_h], "strip_size": list(strip.size), "orientation": "vertical" if i < 3 else "horizontal"})
    packed_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(packed_path)
    record = {"source_size": [width, height], "broad_band_width_px": broad, "kept_center_width_px": kept_width, "placements": placements}
    manifest_path.write_text(json.dumps(record, indent=2))
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p_reg = sub.add_parser("register")
    p_reg.add_argument("source", type=Path)
    p_reg.add_argument("generated", type=Path)
    p_reg.add_argument("output", type=Path)
    p_rest = sub.add_parser("restore-text")
    p_rest.add_argument("source", type=Path)
    p_rest.add_argument("registered", type=Path)
    p_rest.add_argument("output", type=Path)
    p_rest.add_argument("boxes", type=Path)
    p_seams = sub.add_parser("seam-variants")
    p_seams.add_argument("base", type=Path)
    p_seams.add_argument("seam_fix", type=Path)
    p_seams.add_argument("full", type=Path)
    p_seams.add_argument("bands", type=Path)
    p_seams.add_argument("--width", type=int, default=160)
    p_pack = sub.add_parser("pack-seams")
    p_pack.add_argument("base", type=Path)
    p_pack.add_argument("packed", type=Path)
    p_pack.add_argument("manifest", type=Path)
    p_pack.add_argument("--band-width", type=int, default=640)
    p_pack.add_argument("--kept-width", type=int, default=160)
    args = parser.parse_args()
    if args.command == "register":
        print(json.dumps(register(args.source, args.generated, args.output), indent=2))
    elif args.command == "restore-text":
        print(json.dumps(restore_sign_text(args.source, args.registered, args.output, args.boxes), indent=2))
    elif args.command == "seam-variants":
        print(json.dumps(seam_variants(args.base, args.seam_fix, args.full, args.bands, args.width), indent=2))
    else:
        print(json.dumps(pack_seams(args.base, args.packed, args.manifest, args.band_width, args.kept_width), indent=2))


if __name__ == "__main__":
    main()
