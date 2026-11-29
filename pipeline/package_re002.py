#!/usr/bin/env python3
"""Create the Fraser comparison deliverables in the RE-002 shared folder."""
from pathlib import Path
import json, shutil, csv
import cv2
import numpy as np
from PIL import Image, ImageDraw
from finish_v2 import quality

ROOT=Path(__file__).resolve().parents[1]
OUT=Path('/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals/RE-002')
OLD=Path('/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals/RE-001')
OUT.mkdir(parents=True,exist_ok=True)
shutil.copy2(ROOT/'review/RE-002/V1.png',OUT/'V1.png')
shutil.copy2(ROOT/'review/RE-002/V2.png',OUT/'V2.png')
for src,name in [(OLD/'final_images/D.png','RE001-D.png'),(ROOT/'input/fraser/berj_edit.jpg','Berj-edit.jpg')]: shutil.copy2(src,OUT/name)
src=cv2.imread(str(ROOT/'input/fraser/original.jpg'))
paths=[OUT/'V1.png',OUT/'V2.png',OUT/'RE001-D.png',OUT/'Berj-edit.jpg']
arrays=[cv2.imread(str(x)) for x in paths]
metrics={p.stem:quality(src,a) for p,a in zip(paths,arrays)}
(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
# Blind sheet uses arbitrary labels; mapping stored separately.
labels=['A','B','C','D']; cell=(1000,750); sheet=Image.new('RGB',(2000,1560),'white'); d=ImageDraw.Draw(sheet)
for i,(label,a) in enumerate(zip(labels,arrays)):
 im=Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2RGB)); im.thumbnail(cell)
 x=(i%2)*1000; y=(i//2)*780; d.text((x+12,y+8),label,fill='black'); sheet.paste(im,(x,y+30))
sheet.save(OUT/'blind-sheet.jpg',quality=92)
(OUT/'answer-key.json').write_text(json.dumps(dict(zip(labels,[p.name for p in paths])),indent=2))
crop_boxes={'pylon_sign':(1530,2030,2250,2910),'savvy_building':(3530,2780,5280,3956),'school_field':(0,1000,3200,1950),'strip_mall_signs':(2500,2450,5280,3200),'parking_lot':(900,2850,4300,3956),'seam_crossing':(1100,1400,1540,1840)}
for name,box in crop_boxes.items():
 cw,ch=720,540; strip=Image.new('RGB',(cw*2,(ch+30)*2),'white'); dr=ImageDraw.Draw(strip)
 for i,(label,a) in enumerate(zip(labels,arrays)):
  im=Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2RGB)).crop(box); im.thumbnail((cw,ch)); x=(i%2)*cw;y=(i//2)*(ch+30); dr.text((x+5,y+5),label,fill='black');strip.paste(im,(x,y+25))
 strip.save(OUT/f'crop-{name}.jpg',quality=90)
with (OUT/'score-form.csv').open('w') as f:
 f.write('version,overall look,sky and time of day,cars removed cleanly,signs and logos intact,sharpness,natural colors,winner\n'+''.join(f'{x},,,,,,,\n' for x in labels))
