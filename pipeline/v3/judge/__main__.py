"""Judge registered outline candidates on any photo; all review files go to --out."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from pipeline.v3.outline.lot_outline_lines import contours,read_map

from .codex import Codex
from .core import Judge
from .geometry import rasterize_polylines
from .outline import Outline,controls,plan,stitch
from .redo import OutlineRedo
from .review import overlay,sheets


def run(image, maps, colormap, out, fallback='fine', targets=(), *, workers=4, batch_size=5,
        vision_limit=300, generation_limit=8, model=None):
    cv.setNumThreads(2)
    out.mkdir(parents=True,exist_ok=True)
    photo = np.array(Image.open(image).convert('RGB'))
    h,w = photo.shape[:2]
    masks = {key:rasterize_polylines((h,w),json.loads(path.read_text()),filled=True) if path.suffix=='.json' else
             (np.array(Image.open(path).convert('L'))>0).astype(np.uint8)*255 for key,path in maps.items()}
    if any(arr.shape != (h,w) for arr in masks.values()):
        raise ValueError('Mask shape mismatch')
    cs = contours(read_map(colormap),(h,w),w/5280)
    sectors = plan(cs,(h,w),targets)
    planted = controls(sectors,masks,w/5280,'lines' if 'lines' in masks else fallback)
    if not planted:
        raise ValueError('No straight building control; supply a preset-specific control via Judge')
    backend = Codex(out,vision_limit,generation_limit,model)
    judge = Judge(photo,Outline(),planted,backend.vision,out,batch_size=batch_size,workers=workers)
    redoer = OutlineRedo(photo,backend,out/'repaint',fallback,workers)
    rows, checks, chosen = judge.run(sectors,masks,fallback,redoer)
    mask, attribution = stitch(sectors,chosen,rows,masks[fallback])
    cv.imwrite(str(out/'lot.png'),mask)
    cv.imwrite(str(out/'attribution.png'),attribution)
    overlay(photo,mask,attribution,out/'overlay.jpg')
    sheets(photo,masks,sectors,rows,mask,fallback,out)
    return photo, masks, sectors, rows, checks, chosen, mask, attribution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('image','colormap','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--candidate',action='append',required=True,metavar='NAME=PATH')
    parser.add_argument('--fallback',default='fine')
    parser.add_argument('--targets',type=Path,help='Optional JSON mapping stable IDs to [left,top,right,bottom]')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=5)
    parser.add_argument('--vision-limit',type=int,default=300)
    parser.add_argument('--generation-limit',type=int,default=8)
    parser.add_argument('--model')
    args = parser.parse_args()
    maps = {key:Path(value) for key,value in (c.split('=',1) for c in args.candidate)}
    targets = json.loads(args.targets.read_text()).items() if args.targets else ()
    run(args.image,maps,args.colormap,args.out,args.fallback,targets,workers=args.workers,
        batch_size=args.batch_size,vision_limit=args.vision_limit,generation_limit=args.generation_limit,model=args.model)


if __name__=='__main__':
    main()
