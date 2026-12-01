"""Produce native-pixel Fraser review views from the published removal masks."""
from collections import Counter
import json

import cv2 as cv
import numpy as np

from .protection import mask, save


def tint(image, mask_image, bgr):
    active = mask_image != 0
    image[active] = np.rint(image[active]*0.40 + np.array(bgr)*0.60).astype(np.uint8)


def extent(boxes, width, height, pad=24):
    return [max(0,min(b[0] for b in boxes)-pad),max(0,min(b[1] for b in boxes)-pad),
            min(width,max(b[2] for b in boxes)+pad),min(height,max(b[3] for b in boxes)+pad)]


def render(base,out,lane,rows,keep,paint,gain,stats):
    h,w = base.shape[:2]
    view = base.copy(); tint(view,paint,(240,0,235)); tint(view,keep,(255,115,0))
    boxes={int(r['id']):r['box'] for r in rows}
    labels=[]; actual={}
    for r in rows:
        if r['decision'] != 'remove':
            continue
        ident=int(r['id']); im=mask(out/'removals'/f'{ident}.png')
        x,y,ww,hh = cv.boundingRect(im)
        if not ww:
            continue
        contours,_=cv.findContours(im,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(view,contours,-1,(5,5,255),1,cv.LINE_8)
        actual[ident]=[x,y,x+ww,y+hh]
        labels.append((str(ident),(min(w-32,x),max(16,y-3))))
    for text,pt in labels:
        cv.putText(view,text,pt,cv.FONT_HERSHEY_SIMPLEX,.53,(20,20,20),3,cv.LINE_AA)
        cv.putText(view,text,pt,cv.FONT_HERSHEY_SIMPLEX,.53,(60,65,255),1,cv.LINE_AA)
    save(out/'overlay.jpg',view)

    legacy=json.loads((lane.parent/'lane1/inventory.json').read_text())['items']
    legacy_ids={int(r['id']) for r in legacy}
    hatch={int(r['id']) for r in legacy if r.get('marking_overlap_pixels',{}).get('hatch_zone')
           or 'hatch' in r.get('vision',{}).get('reason','').lower()}
    additions=sorted(boxes.keys()-legacy_ids)
    groups={'garbage-truck-65':[65],'corral-36':[36],'item-74':[74],'row-26-31':list(range(26,32))}
    groups.update({f'hatched-{i}':[i] for i in sorted(hatch & boxes.keys())})
    groups.update({f'new-strip-{i}':[i] for i in additions})
    crops=out/'crops'; crops.mkdir(exist_ok=True)
    corral_box=json.loads((lane/'traces.json').read_text())['review']['corral36']
    stats['crop_boxes']={}
    for name,ids in groups.items():
        selection=[b for i in ids if i in boxes for b in [boxes[i],actual.get(i,boxes[i])]]
        if name=='corral-36':
            selection.append(corral_box)
        if not selection:
            continue
        x,y,u,v = extent(selection,w,h)
        stats['crop_boxes'][name]=[x,y,u,v]
        save(crops/f'{name}-source.png',base[y:v,x:u]); save(crops/f'{name}-overlay.png',view[y:v,x:u])
    # Native side-by-side quantitative proof, independent of outline rendering.
    x,y,u,v=corral_box; section=np.s_[y:v,x:u]; src=base[section]
    before=src.copy(); after=src.copy(); restored=src.copy()
    tint(before,mask(lane/'keep_mask.png')[section],(255,115,0))
    tint(after,keep[section],(255,115,0)); tint(restored,gain[section],(0,255,255))
    save(out/'proof/corral36-source-old-new-restored.png',np.hstack([src,before,after,restored]))
    counts=Counter(r['decision'] for r in rows); traced=sum(stats['fixtures'].values())
    lines=['# Fraser lot — round 2 decisions', '',
           f"{len(rows)} detections: **{counts['remove']} remove**, {counts['protected']} fixed, {counts['unsure']} unsure. Run-01 proposed 8 removals out of 58 and applied none.", '',
           f"Red numbered outlines: removal areas. Blue: {traced} traced fixtures plus any detector-confirmed fixtures. Magenta: visible mapped paint.", '',
           f"Protected: {stats['keep_pixels']:,} fixture pixels and {stats['paint_pixels']:,} paint pixels. At #36, {stats['corral36_kept']:,}/{stats['corral36_traced']:,} traced sign/rail pixels are protected ({stats['corral36_restored']:,} restored versus RE-012).",'',
           '## Unsure']
    lines += [f"- #{r['id']}: {r.get('reason') or 'No reason supplied by lane 1.'}" for r in rows if r['decision']=='unsure'] or ['None.']
    lines += ['', 'Review `overlay.jpg` at 100% and inspect the lossless pairs in `crops/`. The corral proof shows V1, previous keep, current keep and newly restored pixels (yellow), left to right.']
    (out/'decisions.md').write_text('\n'.join(lines)+'\n')
