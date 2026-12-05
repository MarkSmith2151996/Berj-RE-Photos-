"""Locate and adjudicate possible semantic omissions (private evidence in run folder)."""
import json

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from .lot_outline_lines import edge, morph, px, take
from .vision import FONT, RULES, ask, batches, crop, decode, grid


def locate(img, root, clues):
    """Optional category-only audit checklist, with no stored property coordinates."""
    if not clues:
        return {}
    root.mkdir(parents=True, exist_ok=True)
    h,w = img.shape[:2]; z = 1450/w
    cell = px(240,w/5280)
    tile = Image.fromarray(cv.cvtColor(cv.resize(img,(1450,round(h*z)),interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB))
    photo = root/'locator.jpg'; grid(tile,cell*z,'Overview').save(photo,quality=92)
    prompt = ('Locate each of the following visible regions in the aerial photo. Guessing is worse than "unsure". '
              'Return only a JSON object keyed by clue ID. Each value is [column,row,fraction_right,fraction_down] '
              'for the center, from grid line 0 at the upper left, x first, fractions in [0,1), or "unsure". '
              'Return a location only, no boundary decision. Do not use tools.\n'+json.dumps(clues))
    response = ask(root,[photo],prompt)
    found = {k: q[0] for k,v in response.items() if k in clues and isinstance(v,list)
            and (q := decode([v,v],np.zeros(2),cell,np.array([w,h]))) is not None}
    missing = {k:v for k,v in clues.items() if k not in found}
    if missing:
        # Side-by-side, more legible evidence from the near half of the frame.
        images, frames = [],[]
        for i,x in enumerate((0,w//4,w//2)):
            xx, yy, hh = x, int(h*.42), h-int(h*.42)
            ww = w//2; z = 1200/ww
            part = img[yy:yy+hh,xx:xx+ww]
            tile = Image.fromarray(cv.cvtColor(cv.resize(part,(1200,round(hh*z)),interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB))
            path = root/f'locator-L{i}.jpg'; grid(tile,cell*z,f'L{i}').save(path,quality=93)
            images.append(path); frames.append((np.array([xx,yy]),np.array([ww,hh])))
        again = ask(root/'detail',images,('Look closely at the storefront faces, signs and paved corners in these three '
                    'overlapping panels. Locate only the listed target(s), or say unsure. Return JSON keyed by clue ID: '
                    '[panel_number,column,row,x_fraction,y_fraction] in that panel grid; L0 is panel 0. '
                    'Do not use tools.\n'+json.dumps(missing)))
        for k,v in again.items():
            if k in missing and isinstance(v,list) and len(v)==5 and type(v[0]) is int and 0<=v[0]<3:
                q = decode([v[1:],v[1:]],frames[v[0]][0],cell,frames[v[0]][1])
                if q is not None: found[k]=q[0]
    return found


def suspects(idx, img, prob, cs, trace, s):
    # Compute at map resolution; bound to a near-boundary band and use class margins.
    h,w = idx.shape; scale = w/img.shape[1]
    asphalt = cv.resize(prob[...,0],(w,h),interpolation=cv.INTER_AREA)
    lot = idx==0
    high = (asphalt > .8) & (idx != 3) & (idx != 5) & ~lot
    high &= morph(edge(lot),px(70,s*scale),cv.dilate)
    for c,(q,ok) in zip(cs,trace):
        off = np.linalg.norm(q-c['ps'],axis=1)
        ix = np.flatnonzero(ok & (off>25*s))
        for p in q[ix]:
            x,y = np.clip(np.round(p*scale).astype(int),0,[w-1,h-1]); high[y,x]=1
    n, labels, stats, centers = cv.connectedComponentsWithStats(cv.dilate(high.astype(np.uint8),np.ones((5,5),np.uint8)))
    ids = sorted(range(1,n),key=lambda k:-stats[k,4]); result = []
    for i in ids:
        if stats[i,4] < 8:
            continue
        x,y,ww,hh,_ = stats[i]
        # Broad anomalies get multiple overlapping windows, rather than only a centroid.
        pitch = px(115,s*scale)
        for yy in np.r_[np.arange(y+pitch//2,y+hh,pitch),round(centers[i,1])]:
            for xx in np.r_[np.arange(x+pitch//2,x+ww,pitch),round(centers[i,0])]:
                if labels[yy,xx] != i:
                    continue
                p = np.array([(xx+.5)/scale-.5,(yy+.5)*img.shape[0]/h-.5])
                if all(np.linalg.norm(p-q)>70*s for q in result):
                    result.append(p)
    return result


def meaning(img, idx, candidates, root, workers=3, cap=20):
    """GPT identifies class corrections by patch ID; only explicit polygons are applied."""
    h,w = img.shape[:2]; s = w/5280; side, cell = px(260,s),px(16,s)
    root.mkdir(parents=True,exist_ok=True)
    m = cv.resize(idx,(w,h),interpolation=cv.INTER_NEAREST)
    jobs,meta = [],{}
    for i,(description,center) in enumerate(candidates):
        tag = f'M{i:03}'; path = root/f'{tag}.jpg'
        native, origin, z = crop(img,center,side if description.startswith('automatic') else px(405,s),
                                 2.5 if description.startswith('automatic') else 2)
        x,y = origin; extent = round(native.width/z)
        ref = native.copy()
        b = (m[y:y+extent,x:x+extent]==0).astype(np.uint8)
        cs = cv.findContours(b,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]
        d = ImageDraw.Draw(ref)
        for c in cs:
            if len(c)>1:
                xy = [tuple(pt*z) for pt in c[:,0]]; d.line(xy+[xy[0]],fill='#ff00ff',width=3)
        sheet = Image.new('RGB',(native.width*2,native.height))
        sheet.paste(grid(native,cell*z,tag+' photo'),(0,0)); sheet.paste(grid(ref,cell*z,tag+' map boundary'),(native.width,0))
        sheet.save(path,quality=92)
        jobs.append((tag,path)); meta[tag] = (description,origin,extent,native,z)
    prompt = (RULES+'\nEach M patch shows photo at left and same grid with current lot boundary at right (magenta). '
              'Check for material classification mistakes, emphasizing the central area. Does a visible area of lot '
              'incorrectly fall outside, or does an area of non-lot incorrectly fall inside? Ignore small position errors. '
              'Return only JSON keyed by M ID: {"M000":{"wrong":"yes","reason":"short visual evidence",'
              '"edits":[{"class":0,"polygon":[[2,3,0.1,0.5],[3,3,0.4,0.5],[3,4,0.1,0.5]]}]}}. '
              'If no or unsure, use wrong:"no" or "unsure" and edits:[]. Class indices: 0 lot, 1 concrete, '
              '2 building, 3 street, 4 grass/plants, 5 other property, 6 other. Polygon corner points use '
              '[column,row,x_fraction,y_fraction] from grid 0 at upper left. Corrections must close INSIDE the patch; '
              'if unable to isolate a correction polygon, leave edits empty. Never assume a property line. '
              'Do not use tools or image generation.')
    response = batches(root,jobs,prompt,4,workers,cap)
    out = idx.copy(); sh,sw = idx.shape; ledger = []
    for tag,(description,origin,extent,native,z) in meta.items():
        r = response.get(tag,{})
        if not isinstance(r,dict): r = {}
        count = 0
        before = out.copy()
        for e in (r.get('edits',[]) if r.get('wrong')=='yes' and isinstance(r.get('edits'),list) else [])[:6]:
            if not isinstance(e,dict) or type(e.get('class')) is not int or not 0<=e['class']<=6:
                continue
            p = decode(e.get('polygon'),origin,cell,extent)
            if p is None or len(p)<3 or np.any((p<=origin+cell/3)|(p>=origin+extent-cell/3)):
                continue
            cv.fillPoly(out,[np.round(p*np.array([sw/w,sh/h])).astype(np.int32)],e['class'])
        count = int(np.count_nonzero(before!=out))
        ledger.append(dict(id=tag,description=description,origin=origin.tolist(),extent=extent,
                           answer=r or {'wrong':'unsure','reason':'No validated response'},changed_map_pixels=count))
    (root/'patches.json').write_text(json.dumps(ledger,indent=2))
    after = cv.resize(out,(w,h),interpolation=cv.INTER_NEAREST)
    def panel(native,visual,origin,extent,z):
        tile = native.copy(); x,y = origin
        cs = cv.findContours((visual[y:y+extent,x:x+extent]==0).astype(np.uint8),cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]
        d = ImageDraw.Draw(tile)
        for c in cs:
            pts = [tuple(pt*z) for pt in c[:,0]]
            if len(pts)>1: d.line(pts+[pts[0]],fill='#ff00ff',width=3)
        return tile.resize((290,290))
    for first in range(0,len(ledger),10):
        group = ledger[first:first+10]; sheet = Image.new('RGB',(910,350*len(group)), '#202020')
        draw = ImageDraw.Draw(sheet)
        for i,r in enumerate(group):
            desc,o,e,native,z = meta[r['id']]; y = 350*i
            for x,p in ((5,native.resize((290,290))), (310,panel(native,m,o,e,z)), (615,panel(native,after,o,e,z))):
                sheet.paste(p,(x,y+28))
            draw.text((5,y),f"{r['id']} | {desc} | PHOTO / BEFORE / AFTER",font=FONT,fill='white')
            reason = str(r['answer'].get('reason',''))
            draw.text((5,y+321),f"{r['answer'].get('wrong','unsure')}: {reason[:82]}",font=FONT,fill='white')
        sheet.save(root.parent/f'meaning-{first//10+1:02}.jpg',quality=88)
    return out,ledger
