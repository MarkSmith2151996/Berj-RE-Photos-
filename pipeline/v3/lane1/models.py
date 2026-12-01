"""Bounded CLI workers. Models are loaded once per sequential tile/crop chunk."""
import json
import os
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

THREADS = int(os.getenv('RE011_THREADS', '12'))
torch.set_num_threads(THREADS)
cv2.setNumThreads(THREADS)
MODELS = Path(os.getenv('RE011_MODELS', '/tmp/opencode/re011-models'))
NAMES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle',
         'awning-tricycle', 'bus', 'motor', 'others']


def detector(frame, kind, support):
    from ultralytics import YOLO
    started = time.monotonic()
    if kind == 'visdrone':
        from safetensors.torch import load_file
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.utils import YAML
        from ultralytics.utils.checks import check_yaml
        cfg = YAML.load(check_yaml('yolo11.yaml'))
        cfg['scale'] = 'm'
        model = YOLO('yolo11m.yaml')
        model.model = DetectionModel(cfg, nc=len(NAMES), verbose=False)
        model.model.load_state_dict(load_file(str(MODELS/'model.safetensors')), strict=True)
        model.model.names = dict(enumerate(NAMES))
        model.model.args = {'task': 'detect'}
    else:
        model = YOLO(str(Path(__file__).resolve().parents[3]/'.deps/yolo11m-seg.pt'))
    load_seconds = time.monotonic()-started
    rows, times = [], []
    h, w = frame.shape[:2]
    size = 1280
    def starts(n):
        return sorted(set(range(0, max(1, n-size), 1024)) | {max(0,n-size)})
    for y in starts(h):
        for x in starts(w):
            crop = frame[y:y+size,x:x+size]
            ch,cw = crop.shape[:2]
            if not support[y:y+ch,x:x+cw].any():
                continue
            t = time.monotonic()
            result = model.predict(crop, imgsz=size, device='cpu', conf=.20,
                                   classes=[0] if kind == 'coco' else None, verbose=False)[0]
            for box in result.boxes.data.cpu().tolist():
                a,b,c,d,conf,cls = box
                edge = min(a if x else size, b if y else size,
                           cw-c if x+cw<w else size, ch-d if y+ch<h else size)
                name = model.names[int(cls)]
                if name in ('pedestrian','people'):
                    name = 'person'
                rows.append(dict(bbox=[round(v) for v in (a+x,b+y,c+x,d+y)],
                                 conf=conf, edge=edge, source=kind, **{'class': name}))
            times.append({'tile':[x,y,x+cw,y+ch], 'seconds':time.monotonic()-t})
    return {'rows':rows,'tiles':times,'load_seconds':load_seconds}


def sam(frame, jobs, out):
    from PIL import Image
    from transformers import Sam2Model, Sam2Processor
    variant = os.getenv('RE011_SAM','large')
    started = time.monotonic()
    processor = Sam2Processor.from_pretrained(MODELS/variant, local_files_only=True)
    model = Sam2Model.from_pretrained(MODELS/variant, local_files_only=True).eval()
    load_seconds = time.monotonic()-started
    rows = []
    for job in jobs:
        t = time.monotonic()
        x,y,r,b = job['crop']
        x0,y0,x1,y1 = job['bbox']
        crop = Image.fromarray(cv2.cvtColor(frame[y:b,x:r],cv2.COLOR_BGR2RGB))
        inp = processor(images=crop, input_boxes=[[[x0-x,y0-y,x1-x,y1-y]]], return_tensors='pt')
        with torch.inference_mode():
            pred = model(pixel_values=inp['pixel_values'], input_boxes=inp['input_boxes'])
        masks = processor.post_process_masks(pred.pred_masks, inp['original_sizes'])[0].reshape(-1,b-y,r-x)
        scores = pred.iou_scores.flatten().tolist()
        for k, mask in enumerate(masks):
            if not cv2.imwrite(str(out/f"sam_{job['id']}_{k}.png"), mask.numpy().astype(np.uint8)*255):
                raise OSError('SAM output write failed')
        rows.append({'id':job['id'],'scores':scores,'seconds':time.monotonic()-t})
        print(json.dumps(rows[-1]),flush=True)
        if variant == 'large' and rows[-1]['seconds'] > 60:
            break
    return {'variant':variant,'rows':rows,'load_seconds':load_seconds}


if __name__ == '__main__':
    stage, img, metadata, output = sys.argv[1:]
    frame = cv2.imread(img)
    out = Path(output)
    if stage == 'sam':
        receipt = sam(frame,json.loads(Path(metadata).read_text()),out.parent)
    else:
        receipt = detector(frame,stage,cv2.imread(metadata,0))
    receipt['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    receipt['threads'] = THREADS
    out.write_text(json.dumps(receipt,indent=2))
