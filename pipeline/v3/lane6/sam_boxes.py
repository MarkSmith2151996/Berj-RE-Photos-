"""Run SAM 2.1 box prompts for high-confidence vision-identified glass panes."""
from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor


def main(image_path: Path, inventory_path: Path, out_dir: Path) -> None:
    """Predict box-supported masks, caching embeddings per 1024px context."""
    torch.set_num_threads(6)
    cv2.setNumThreads(6)
    out_dir.mkdir(parents=True, exist_ok=True)
    image = Image.open(image_path).convert("RGB")
    processor = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-tiny", local_files_only=True)
    model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-tiny", local_files_only=True).eval()
    jobs = json.loads(inventory_path.read_text())
    prior_context = None
    embeddings = None
    results = []
    started = time.time()
    for job in jobs:
        x0, y0, x1, y1 = map(int, job["box"])
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        tx = max(0, min(image.width - 1024, (cx // 768) * 768 - 128))
        ty = max(0, min(image.height - 1024, (cy // 768) * 768 - 128))
        if x0 < tx or y0 < ty or x1 > tx + 1024 or y1 > ty + 1024:
            tx = max(0, min(image.width - 1024, cx - 512))
            ty = max(0, min(image.height - 1024, cy - 512))
        context = [tx, ty, tx + 1024, ty + 1024]
        if context != prior_context:
            crop = image.crop((tx, ty, tx + 1024, ty + 1024))
            encoded = processor(images=crop, return_tensors="pt")
            with torch.inference_mode():
                embeddings = model.get_image_embeddings(encoded["pixel_values"])
            del encoded
            prior_context = context
        box = [[x0 - tx, y0 - ty, x1 - tx, y1 - ty]]
        encoded_box = processor(input_boxes=[box], original_sizes=[[1024, 1024]], return_tensors="pt")
        with torch.inference_mode():
            prediction = model(input_boxes=encoded_box["input_boxes"], image_embeddings=embeddings)
            masks = processor.post_process_masks(prediction.pred_masks, encoded_box["original_sizes"])[0]
        best = int(prediction.iou_scores.flatten().argmax())
        mask = masks.reshape(-1, 1024, 1024)[best].cpu().numpy().astype(np.uint8) * 255
        path = out_dir / f"object-{int(job['number'])}-sam.png"
        if not cv2.imwrite(str(path), mask):
            raise OSError(path)
        results.append({**job, "sam_mask": str(path), "sam_origin": [tx, ty],
                        "sam_iou": float(prediction.iou_scores.flatten()[best]), "sam_context": context})
        del masks, prediction, encoded_box
    result = {"model": "facebook/sam2.1-hiera-tiny", "seconds": time.time() - started,
              "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              "threads": torch.get_num_threads(), "jobs": results}
    (out_dir / "sam-glass-stage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"completed": len(results), "seconds": result["seconds"],
                      "peak_rss_mb": result["peak_rss_mb"], "threads": result["threads"]}))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: sam_boxes.py IMAGE INVENTORY OUT_DIR")
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
