#!/usr/bin/env python3
"""Create contextual tile inputs and feather-blend generated image tiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def prepare(source: Path, output: Path, grid: int, overlap: float) -> dict[str, object]:
    image = Image.open(source).convert("RGB")
    width, height = image.size
    output.mkdir(parents=True, exist_ok=True)
    tile_w = round(width / grid * (1 + overlap))
    tile_h = round(height / grid * (1 + overlap))
    overview = image.copy()
    overview.thumbnail((1024, 768), Image.Resampling.LANCZOS)
    scale_x, scale_y = overview.width / width, overview.height / height
    tiles = []
    for row in range(grid):
        for col in range(grid):
            x0 = max(0, round(col * width / grid - (tile_w - width / grid) / 2))
            y0 = max(0, round(row * height / grid - (tile_h - height / grid) / 2))
            x1, y1 = min(width, x0 + tile_w), min(height, y0 + tile_h)
            x0, y0 = max(0, x1 - tile_w), max(0, y1 - tile_h)
            crop = image.crop((x0, y0, x1, y1))
            box = (
                round(x0 * scale_x), round(y0 * scale_y),
                round(x1 * scale_x), round(y1 * scale_y),
            )
            context = overview.copy()
            draw = ImageDraw.Draw(context)
            draw.rectangle(box, outline=(255, 0, 0), width=max(2, overview.width // 250))
            prefix = f"r{row + 1}c{col + 1}"
            tile_path, context_path = output / f"{prefix}-tile.png", output / f"{prefix}-context.png"
            crop.save(tile_path)
            context.save(context_path)
            tiles.append({"row": row, "col": col, "box": [x0, y0, x1, y1], "tile": str(tile_path), "context": str(context_path)})
    manifest = {"source": str(source), "source_size": [width, height], "grid": grid, "overlap_fraction": overlap, "tiles": tiles}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def blend(manifest_path: Path, generated_dir: Path, output_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text())
    width, height = manifest["source_size"]
    sums = np.zeros((height, width, 3), dtype=np.float32)
    weights = np.zeros((height, width), dtype=np.float32)
    for tile_info in manifest["tiles"]:
        row, col = tile_info["row"], tile_info["col"]
        generated = Image.open(generated_dir / f"r{row + 1}c{col + 1}.png").convert("RGB")
        x0, y0, x1, y1 = tile_info["box"]
        generated = generated.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
        w, h = generated.size
        overlap_x = round(w * manifest["overlap_fraction"] / (1 + manifest["overlap_fraction"]))
        overlap_y = round(h * manifest["overlap_fraction"] / (1 + manifest["overlap_fraction"]))
        mask = Image.new("L", (w, h), 255)
        draw = ImageDraw.Draw(mask)
        fx, fy = max(1, overlap_x), max(1, overlap_y)
        for step in range(fx):
            value = round((step + 1) * 255 / fx)
            if x0 > 0:
                draw.line((step, 0, step, h - 1), fill=value)
            if x1 < width:
                draw.line((w - 1 - step, 0, w - 1 - step, h - 1), fill=value)
        for step in range(fy):
            value = round((step + 1) * 255 / fy)
            if y0 > 0:
                draw.line((0, step, w - 1, step), fill=value)
            if y1 < height:
                draw.line((0, h - 1 - step, w - 1, h - 1 - step), fill=value)
        # Smooth feather ramps by filtering the mask after the directional edge ramps.
        from PIL import ImageFilter
        mask = mask.filter(ImageFilter.GaussianBlur(radius=max(1, min(fx, fy) // 4)))
        weight = np.asarray(mask, dtype=np.float32) / 255.0
        values = np.asarray(generated, dtype=np.float32)
        sums[y0:y1, x0:x1] += values * weight[..., None]
        weights[y0:y1, x0:x1] += weight
    result = np.zeros_like(sums, dtype=np.uint8)
    valid = weights > 1e-6
    result[valid] = np.clip(sums[valid] / weights[valid, None], 0, 255).astype(np.uint8)
    Image.fromarray(result).save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p_prepare = sub.add_parser("prepare")
    p_prepare.add_argument("source", type=Path)
    p_prepare.add_argument("output", type=Path)
    p_prepare.add_argument("--grid", type=int, default=4)
    p_prepare.add_argument("--overlap", type=float, default=0.10)
    p_blend = sub.add_parser("blend")
    p_blend.add_argument("manifest", type=Path)
    p_blend.add_argument("generated_dir", type=Path)
    p_blend.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare(args.source, args.output, args.grid, args.overlap), indent=2))
    else:
        blend(args.manifest, args.generated_dir, args.output)


if __name__ == "__main__":
    main()
