"""Make private native-scale evidence sheets and call Codex in the existing login."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

from find import ROOT, FROZEN_HASH, digest, image, pad, readj, save, writej


def label(frame, text, point, scale=.53, color=(255,255,255)):
    for c,w in (((15,15,15),4),(color,1)):
        cv2.putText(frame,text,point,cv2.FONT_HERSHEY_SIMPLEX,scale,c,w,cv2.LINE_AA)


def sheets(frame, rows, out):
    folder = out/'review'
    folder.mkdir(exist_ok=True)
    batches = np.array_split(np.array(rows,dtype=object),3)
    for index,batch in enumerate(batches,1):
        if not len(batch):
            continue
        crops = []
        for r in batch:
            x,y,a,b = pad(r['bbox'],.4,36)
            x0,y0,x1,y1 = r['bbox']
            crop = frame[y:b,x:a].copy()
            cv2.rectangle(crop,(x0-x,y0-y),(x1-x-1,y1-y-1),(45,210,255),1)
            crops.append((r,crop))
        w,h = max(c.shape[1] for _,c in crops)+8,max(c.shape[0] for _,c in crops)+21
        cols = 4
        canvas = np.full(((len(crops)+cols-1)//cols*h,cols*w,3),26,np.uint8)
        for i,(r,c) in enumerate(crops):
            y,x = i//cols*h,i%cols*w
            canvas[y+20:y+20+c.shape[0],x:x+c.shape[1]] = c
            label(canvas,f"#{r['id']}  {r['class']}",(x+4,y+15))
        dest = folder/f'contact-{index}.png'
        save(dest,canvas)
        yield dest,[r['id'] for r in batch]


def vision(base,out):
    if digest(base) != FROZEN_HASH:
        raise ValueError('Unexpected source frame')
    sys.path.insert(0,str(ROOT/'pipeline'))
    from codex_images import call
    rows = readj(out/'detection-preview.json')
    existing = out/'review'/'vision-observations.json'
    if existing.exists():
        raise RuntimeError(f'Vision already invoked for {out}; replay existing observations')
    observations = {}
    receipts = []
    for sheet,ids in sheets(image(base),rows,out):
        dest = sheet.with_suffix('.txt')
        prompt = (
            'Inspect the attached private adjudication sheet at native scale. Do not call tools, upload, generate, '
            'or modify any files. Answer once with a JSON array only, one record per expected ID. '
            'The thin gold rectangle selects the target, not adjacent cars. The label is a fallible detector. '
            'First identify whether it is a temporary object or fixed structure such as a hydrant, cart corral, '
            'utility post or sign. Painted symbols, arrows and diagonal hatching take precedence: use protected '
            'if the target sits on or partly over them; ordinary stall separators alone are not protected. '
            'Use protected for fixed objects. Unclear identity or occlusion: unsure. For temporary objects, remove '
            'real people, pickups, trucks, vans, red/yellow cars, foreground vehicles (IDs 62–74), vehicles '
            'parked crooked or in the drive aisle. Keep tidy groups of neutral parked cars near stores; '
            'judge each given crop, with downstream Python doing group consistency. Do not suggest changes '
            'to any permanent structure. Exact keys: id (integer), decision (remove|keep|protected|unsure), '
            'class (short visual class), reason (short visible evidence). Expected IDs: '+str(ids)+'. '
            'The sheet SHA256 is '+digest(sheet)+'.'
        )
        dest.with_suffix('.prompt.txt').write_text(prompt)
        receipt = call([sheet],prompt,dest,vision=True,timeout=220)
        receipts.append(receipt)
        if not receipt['accepted']:
            continue
        try:
            raw = dest.read_text().strip()
            results = json.loads(re.sub(r'^```(?:json)?\s*|\s*```$','',raw))
            for r in results:
                if (type(r['id']) is int and r['id'] in ids and r['decision'] in {'remove','keep','protected','unsure'}
                    and isinstance(r['reason'],str) and isinstance(r['class'],str)):
                    observations[r['id']] = {**r,'bbox':next(a['bbox'] for a in rows if a['id']==r['id'])}
        except (ValueError,TypeError,KeyError):
            continue
    writej(existing,{'preview_sha256':digest(out/'detection-preview.json'),'rows':list(observations.values()),'receipts':receipts})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    a = p.parse_args()
    vision(a.base.resolve(),a.out.resolve())
