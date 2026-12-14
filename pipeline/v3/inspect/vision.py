"""Independent bounded Codex review of native aligned image pairs."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from .checks import area, flag, sl
from .run import bbox, dedup, load, mask, windows
from ..cleanslate.concrete import dilate, image
from ..cleanslate.whole_lot import codex, dump, sha

PROMPT = '''Inspect the supplied image pairs at native resolution. Each labeled section shows BASE above RESULT, same frame, with a 100 px local grid in RESULT. Review edits, including their boundaries. Whole retained vehicles are fine. Look for: partial_object (including abrupt vehicle chips at walls/curbs or in blank lot), color_bleed, fixture_ghost (doubled shafts/feet, pasted side strips), paste_seam, broken_feature (a genuine crack now interrupted), paint_trace (dark dashes tracking removed paint borders), texture_stamp (blocky puddles/tire streaks, obvious texture anomalies). If example images follow the tile pairs, use them only to understand defect types, not as tiles or evidence. Give tight boxes in local RESULT-image pixels, no grid label offset, with short visual evidence. Do not infer locations you can't see. Do not use tools. Reply only a JSON array of objects {"tile": integer, "type": string, "box": [x0,y0,x1,y1], "confidence": number from 0 to 1, "evidence": string}.'''
TYPES='partial_object color_bleed fixture_ghost paste_seam broken_feature paint_trace texture_stamp'.split()


def pair(base,result,box,i,path):
    s=sl(box); a,b=(Image.fromarray(z[s][:,:,::-1]) for z in (base,result)); w,h=a.size
    dst=Image.new('RGB',(w,h*2+40),'#162335'); d=ImageDraw.Draw(dst)
    d.text((5,3),f'Tile {i} — BASE ({w}×{h})'); d.text((5,h+23),f'Tile {i} — RESULT ({w}×{h})')
    dst.paste(a,(0,20)); dst.paste(b,(0,h+40))
    for x in range(0,w,100):
        for y in range(0,h,100):
            j=y+h+40; d.line((x,j,x+5,j),fill='cyan'); d.line((x,j,x,j+5),fill='cyan'); d.text((x+4,j+4),f'{x},{y}',fill='cyan',stroke_width=1,stroke_fill='black')
    dst.save(path,quality=94,subsampling=0)


def review(spec,dest,references=(),*,only=None,prompt=PROMPT):
    base=image(Path(spec['base'])); result=image(Path(spec['result']))
    if base.shape!=result.shape: raise ValueError('Vision input size mismatch')
    active=mask(spec['edit'],base.shape[:2]); vicinity=dilate(active,120)
    dest=Path(dest).resolve(); dest.mkdir(parents=True,exist_ok=True)
    tiles=[b for b in windows(base.shape,bbox(active,120),720,540) if vicinity[sl(b)].any()]
    batches=[]
    for j in range(0,len(tiles),4):
        ids=list(range(j,min(j+4,len(tiles))))
        if only is not None and j//4 not in only: continue
        work=dest/f'batch_{j//4:02}'; work.mkdir(exist_ok=True)
        pairs=[]
        for i in ids:
            path=work/f'tile_{i}.jpg'; pair(base,result,tiles[i],i,path); pairs.append(path)
        batches.append((work,ids,pairs))
    del base,result,vicinity
    def batch(job):
        work,ids,pairs=job
        msg=work/'message.txt'
        if not msg.exists():
            codex(work,[*pairs,*map(lambda p:Path(p).resolve(),references)],prompt+f' Tile IDs: {ids}.',vision=True)
        try:
            text=msg.read_text(); raw=json.loads(text[text.index('['):text.rindex(']')+1]); found=[]
            for f in raw:
                i=int(f['tile']); typ=f['type']; conf=float(f['confidence'])
                if i not in ids or typ not in TYPES or not .55<=conf<=1: continue
                l,t,r,b=tiles[i]; x,y,rr,bb=map(int,f['box'])
                bounds=[l+max(0,x),t+max(0,y),l+min(r-l,rr),t+min(b-t,bb)]
                if bounds[0]>=bounds[2] or bounds[1]>=bounds[3] or area(bounds)>120000: continue
                found.append(flag(typ,bounds,conf,'codex_vision',tile=i,evidence=str(f['evidence'])[:300]))
            return found, dict(batch=work.name,tiles=ids,flags=len(found),cli=load(work/'cli.json'))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            return [],dict(batch=work.name,tiles=ids,blocked=str(exc))
    with ThreadPoolExecutor(max_workers=2) as workers:
        done=list(workers.map(batch,batches))
    dump(dest/'vision.json',dict(flags=dedup([f for ff,_ in done for f in ff]), receipts=[r for _,r in done],
         result_sha256=sha(Path(spec['result'])),tiles=tiles,examples=[Path(p).name for p in references]))
