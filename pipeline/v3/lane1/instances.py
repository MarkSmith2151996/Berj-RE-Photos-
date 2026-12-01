"""Bounded CPU workers for strip redetection and native SAM2.1-large instance outlines."""
import os
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from find import ROOT, readj, writej, image, save

torch.set_num_threads(int(os.environ.get('RE017_THREADS', '4')))
cv2.setNumThreads(1)


def detect(frame, out):
    from ultralytics import YOLO
    x,y,r,b = 3700,2460,4570,2730
    model = YOLO(ROOT/'.deps/yolo11m-seg.pt')
    pred = model.predict(frame[y:b,x:r], imgsz=1024, classes=[2,5,7], conf=.15, device='cpu',verbose=False)[0]
    writej(out/'strip-detection.json', [{'box':[round(a)+x,round(c)+y,round(d)+x,round(e)+y],
            'class':model.names[int(k)],'confidence':s} for a,c,d,e,s,k in pred.boxes.data.tolist()])


def segment(frame, out, jobs):
    from transformers import Sam2Processor, Sam2Model
    weights = os.environ.get('RE017_SAM', 'facebook/sam2.1-hiera-large')
    processor = Sam2Processor.from_pretrained(weights,local_files_only=True)
    model = Sam2Model.from_pretrained(weights,local_files_only=True).eval()
    prior=None
    with torch.inference_mode():
        for job in jobs:
            x,y,r,b=job['crop']; box=job['box']; a,c,d,e=box
            if prior!=job['crop']:
                inp=processor(images=cv2.cvtColor(frame[y:b,x:r],cv2.COLOR_BGR2RGB),return_tensors='pt')
                emb=model.get_image_embeddings(inp.pixel_values); prior=job['crop']
            inp=processor(input_boxes=[[[a-x,c-y,d-x,e-y]]],original_sizes=[[b-y,r-x]],return_tensors='pt')
            pred=model(input_boxes=inp.input_boxes,image_embeddings=emb)
            masks=processor.post_process_masks(pred.pred_masks,inp.original_sizes)[0].reshape(-1,b-y,r-x)
            scores=pred.iou_scores.flatten().tolist(); n=job['id']
            for k,mask in enumerate(masks):
                save(out/f'{n}-{k}.png',mask.numpy().astype('uint8')*255)
            writej(out/f'{n}.json',scores)


if __name__=='__main__':
    mode,base,out,*args=sys.argv[1:]; frame=image(Path(base)); out=Path(out)
    if mode=='detect': detect(frame,out)
    else: segment(frame,out,readj(Path(args[0])))
