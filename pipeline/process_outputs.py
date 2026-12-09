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


def register(source_path: Path, generated_path: Path, output_path: Path, *,
             border_mode: int = cv2.BORDER_CONSTANT) -> dict[str, object]:
    """Warp a generation onto its source photo.

    ``border_mode`` fills the frame edge the warped generation does not reach. The default
    (black) is the original behaviour; ``cv2.BORDER_REPLICATE`` extends the nearest generated
    pixels instead, so a small shift does not leave a dark sliver along an edge.
    """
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
    warped = cv2.warpPerspective(generated, homography, (width, height), flags=cv2.INTER_CUBIC, borderMode=border_mode)
    reach = cv2.warpPerspective(np.full((height, width), 255, np.uint8), homography, (width, height), flags=cv2.INTER_NEAREST)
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
    return {"matches": len(good), "homography_inliers": inlier_count, "inlier_fraction": inlier_count / len(good), "local_flow_clamp_px": 6,
            "uncovered_fraction": float((reach == 0).mean())}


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


def apply_packed_seams(base_path: Path, fixed_pack_path: Path, manifest_path: Path, output_path: Path) -> dict[str, object]:
    base = Image.open(base_path).convert("RGB")
    manifest = json.loads(manifest_path.read_text())
    width, height = manifest["source_size"]
    fixed = Image.open(fixed_pack_path).convert("RGB").resize(Image.open(manifest_path.parent / "C3-packed.png").size, Image.Resampling.LANCZOS)
    kept = int(manifest["kept_center_width_px"])
    feather = max(8, kept // 4)
    result = np.asarray(base, dtype=np.float32).copy()
    masks = np.zeros((height, width), dtype=np.float32)
    for item in manifest["placements"]:
        x0, y0, x1, y1 = item["box"]
        cx, cy, cw, ch = item["cell"]
        sw, sh = item["strip_size"]
        sx, sy = cx + (cw - sw) // 2, cy + (ch - sh) // 2
        content = fixed.crop((sx, sy, sx + sw, sy + sh))
        if item["orientation"] == "vertical":
            strip = content.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
            center = (x0 + x1) // 2
            left, right = max(x0, center - kept // 2), min(x1, center + kept // 2)
            arr = np.asarray(strip, dtype=np.float32)[:, left - x0:right - x0]
            ys, xs = y0, 0
            target_box = (left, y0, right, y1)
        else:
            strip = content.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
            center = (y0 + y1) // 2
            top, bottom = max(y0, center - kept // 2), min(y1, center + kept // 2)
            arr = np.asarray(strip, dtype=np.float32)[top - y0:bottom - y0, :, :]
            target_box = (x0, top, x1, bottom)
        tx0, ty0, tx1, ty1 = target_box
        th, tw = ty1 - ty0, tx1 - tx0
        if arr.shape[:2] != (th, tw):
            raise ValueError("Packed seam strip extraction failed geometry check")
        ramp = np.ones((th, tw), dtype=np.float32)
        if item["orientation"] == "vertical":
            ramp[:,:feather] = np.linspace(0.0, 1.0, min(feather, tw), dtype=np.float32)[None,:]
            ramp[:,-feather:] = np.linspace(1.0, 0.0, min(feather, tw), dtype=np.float32)[None,:]
        else:
            ramp[:feather,:] = np.linspace(0.0, 1.0, min(feather, th), dtype=np.float32)[:,None]
            ramp[-feather:,:] = np.linspace(1.0, 0.0, min(feather, th), dtype=np.float32)[:,None]
        region = result[ty0:ty1, tx0:tx1]
        result[ty0:ty1, tx0:tx1] = region * (1 - ramp[...,None]) + arr * ramp[...,None]
        masks[ty0:ty1, tx0:tx1] = np.maximum(masks[ty0:ty1, tx0:tx1], ramp)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(result, 0, 255).astype(np.uint8)).save(output_path)
    return {"output": str(output_path), "kept_center_width_px": kept, "feather_px": feather, "applied_regions": len(manifest["placements"])}


def make_edit_crop(base_path: Path, box: tuple[int, int, int, int], crop_path: Path, context_path: Path) -> None:
    image = Image.open(base_path).convert("RGB")
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    context_path.parent.mkdir(parents=True, exist_ok=True)
    image.crop(box).save(crop_path)
    overview = image.copy()
    overview.thumbnail((1024, 768), Image.Resampling.LANCZOS)
    sx, sy = overview.width / image.width, overview.height / image.height
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(overview)
    draw.rectangle((round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)), outline=(255, 0, 0), width=5)
    overview.save(context_path)


def apply_edit_crop(base_path: Path, edit_path: Path, box: tuple[int, int, int, int], output_path: Path, feather: int = 32) -> None:
    base = Image.open(base_path).convert("RGB")
    x0, y0, x1, y1 = box
    edit = Image.open(edit_path).convert("RGB").resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
    alpha = Image.new("L", edit.size, 255)
    draw = ImageDraw.Draw(alpha)
    for d in range(feather):
        value = round(255 * (d + 1) / feather)
        draw.rectangle((d, d, edit.width - d - 1, edit.height - d - 1), outline=value)
    from PIL import ImageFilter
    alpha = alpha.filter(ImageFilter.GaussianBlur(max(1, feather / 3)))
    base.paste(edit, (x0, y0), alpha)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    base.save(output_path)


def create_blind_review(paths: list[Path], output: Path) -> dict[str, object]:
    if len(paths) != 7:
        raise ValueError("Blind review requires exactly seven images labeled A-G")
    output.mkdir(parents=True, exist_ok=True)
    images = {chr(ord("A") + i): Image.open(path).convert("RGB") for i, path in enumerate(paths)}
    expected = images["A"].size
    if any(image.size != expected for image in images.values()):
        raise ValueError("Blind-review images must all have the same original dimensions")
    for label, image in images.items():
        image.save(output / f"{label}.png")
    cell_w, cell_h = 960, 720
    sheet = Image.new("RGB", (2 * cell_w, 4 * (cell_h + 48)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (label, image) in enumerate(images.items()):
        thumb = image.copy()
        thumb.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
        x, y = (index % 2) * cell_w, (index // 2) * (cell_h + 48)
        sheet.paste(thumb, (x, y + 40))
        draw.text((x + 12, y + 12), label, fill="black")
    sheet.save(output / "contact-sheet.jpg", quality=94)
    crops = {
        "pylon": (1530, 2030, 2250, 2910),
        "savvy_building": (3530, 2780, expected[0], expected[1]),
        "field_school": (0, 1000, 3200, 1950),
        "seam_crossing": (1100, 1400, 1540, 1840),
    }
    for name, box in crops.items():
        crop_w, crop_h, gap = 600, 420, 36
        strip = Image.new("RGB", (2 * crop_w, 4 * (crop_h + gap)), "white")
        d = ImageDraw.Draw(strip)
        for idx, (label, image) in enumerate(images.items()):
            crop = image.crop(box)
            crop.thumbnail((crop_w, crop_h), Image.Resampling.LANCZOS)
            x, y = (idx % 2) * crop_w, (idx // 2) * (crop_h + gap)
            d.text((x + 8, y + 5), label, fill="black")
            strip.paste(crop, (x + (crop_w - crop.width) // 2, y + 28 + (crop_h - crop.height) // 2))
        strip.save(output / f"comparison-{name}.jpg", quality=94)
    (output / "score_form.csv").write_text(
        "version,overall look,sky and time of day,cars removed cleanly,signs and logos intact,visible seams,natural colors,winner\n"
        + "\n".join(f"{label},,,,,,," for label in images)
        + "\n"
    )
    key = {
        "A": "Stage 1 A — one-shot full image",
        "B": "Stage 1 B — 4×4 overlapping tile composite",
        "C": "Stage 1 C1 — full seam-fix image retained",
        "D": "Stage 1 C2 — seam-fix bands retained only",
        "E": "Stage 1 C3 — packed seam bands, centers composited",
        "F": "Stage 2 — selected C2 + localized vehicle removal",
        "G": "Berj target-look reference edit",
    }
    (output / "answer_key.json").write_text(json.dumps(key, indent=2))
    return {"full_size_images": len(images), "image_size": list(expected), "contact_sheet": str(output / "contact-sheet.jpg"), "comparison_crops": list(crops), "score_form": str(output / "score_form.csv"), "answer_key": str(output / "answer_key.json")}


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
    p_apply = sub.add_parser("apply-packed-seams")
    p_apply.add_argument("base", type=Path)
    p_apply.add_argument("fixed", type=Path)
    p_apply.add_argument("manifest", type=Path)
    p_apply.add_argument("output", type=Path)
    p_crop = sub.add_parser("edit-crop")
    p_crop.add_argument("base", type=Path)
    p_crop.add_argument("box", type=int, nargs=4)
    p_crop.add_argument("crop", type=Path)
    p_crop.add_argument("context", type=Path)
    p_paste = sub.add_parser("paste-crop")
    p_paste.add_argument("base", type=Path)
    p_paste.add_argument("edit", type=Path)
    p_paste.add_argument("box", type=int, nargs=4)
    p_paste.add_argument("output", type=Path)
    p_blind = sub.add_parser("blind-review")
    p_blind.add_argument("output", type=Path)
    p_blind.add_argument("images", nargs=7, type=Path)
    args = parser.parse_args()
    if args.command == "register":
        print(json.dumps(register(args.source, args.generated, args.output), indent=2))
    elif args.command == "restore-text":
        print(json.dumps(restore_sign_text(args.source, args.registered, args.output, args.boxes), indent=2))
    elif args.command == "seam-variants":
        print(json.dumps(seam_variants(args.base, args.seam_fix, args.full, args.bands, args.width), indent=2))
    else:
        if args.command == "pack-seams":
            print(json.dumps(pack_seams(args.base, args.packed, args.manifest, args.band_width, args.kept_width), indent=2))
        elif args.command == "apply-packed-seams":
            print(json.dumps(apply_packed_seams(args.base, args.fixed, args.manifest, args.output), indent=2))
        elif args.command == "edit-crop":
            make_edit_crop(args.base, tuple(args.box), args.crop, args.context)
        else:
            if args.command == "paste-crop":
                apply_edit_crop(args.base, args.edit, tuple(args.box), args.output)
            else:
                print(json.dumps(create_blind_review(args.images, args.output), indent=2))


if __name__ == "__main__":
    main()
