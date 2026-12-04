"""Fraser RE-028: frozen inputs, tiled target outlines and audited Codex attempts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import cv2
import numpy as np
from PIL import Image

def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

P = """Edit image 1, a daylight aerial photo of a retail strip-mall parking lot. Make exactly one change: empty the parking lot.
REMOVE completely: every car, SUV, pickup, van and truck parked or driving anywhere on the lot and its drive aisles, including the green garbage truck in the middle and the red car beside the small building on the right; every person; shopping carts and cart corrals; cones, trash and debris on the pavement; the shadow of every removed object; and every painted parking stripe, stall line, hatched no-parking area, arrow and painted symbol on the lot surface.
FILL every removed area with the lot's own pavement, continued naturally from the open pavement right next to it: the same weathered gray tone and brightness, the same fine grain, the same soft uneven wear and mottling, with existing joints, seams and pavement edges carried straight through. It must look like a real photograph of an empty, older lot, not freshly paved or freshly painted. Do not add new cracks, stains, puddles, patches, tire marks, lines or objects.
KEEP EXACTLY AS THEY ARE: every building, roof, rooftop unit, storefront, window, sign, logo and all lettering; all light poles, utility poles and overhead wires and their shadows; curbs, sidewalks, landscaped islands, grass and trees; the public road, its lane markings and its traffic; neighboring properties; the sky and clouds; the daylight lighting, white balance and colors of the whole image.
Do not crop, zoom, rotate, shift or change the camera viewpoint or framing. Photorealistic, high detail."""
SUFFIX = {"A": "", "B": "Image 2 is a guide copy of image 1 in which every object to remove is outlined in magenta. Use image 2 only to know what to remove. The output must contain no magenta, outlines or markings.",
          "C": "Image 2 is a reference only for what the emptied lot surface should look like: natural, unpainted, weathered pavement. Do not copy its lighting, sky, time of day, colors, buildings, framing or anything else from image 2."}
SIZE = (1449, 1086)
NATIVE = (5280, 3956)


def lot_mask(path):
    spec = json.loads(path.read_text())
    result = np.zeros(NATIVE[::-1], np.uint8)
    cv2.fillPoly(result, [np.array(spec['polygon'], np.int32)], 1)
    for hole in spec['holes']:
        cv2.fillPoly(result, [np.array(hole, np.int32)], 0)
    # Later review areas extend beyond lane-1's original inventory boundary.
    for poly in ([(930,485),(934,470),(984,466),(1044,487),(1070,494),(960,494)],
                 [(916,842),(1020,865),(1125,889),(1235,910),(1248,963),(1110,978),(975,949),(891,904)]):
        cv2.fillPoly(result,[np.rint(np.array(poly)*np.array(NATIVE)/SIZE).astype(np.int32)],1)
    return result


def detect(source, lot, weights, dest):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(6)
    image = cv2.imread(str(source))
    model = YOLO(str(weights))
    rows = []
    for y in (1350, 2164):
        for x in (0, 1163, 2326, 3488):
            tile = image[y:y+1792, x:x+1792]
            r = model.predict(tile, imgsz=1792, device='cpu', conf=.13,
                              classes=[0, 1, 2, 3, 5, 7], retina_masks=True, verbose=False)[0]
            if r.masks is None:
                continue
            for m, b in zip(r.masks.data.cpu().numpy(), r.boxes):
                polys, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not polys:
                    continue
                p = max(polys, key=cv2.contourArea).reshape(-1, 2)
                if len(p) < 3:
                    continue
                bx = np.array(b.xyxy[0].tolist()) + [x, y, x, y]
                center = np.rint((bx[:2]+bx[2:])/2).astype(int)
                xy = p+[x,y]
                ground = np.rint([(bx[0]+bx[2])/2, bx[3]-2]).astype(int)
                inside = bool(lot[center[1],center[0]] or lot[ground[1],ground[0]])
                rows.append(dict(cls=model.names[int(b.cls[0])], conf=round(float(b.conf[0]), 3),
                                 box=bx.round().astype(int).tolist(), polygon=xy.tolist(),
                                 inside=inside, tile_clipped=bool((p.min(axis=0)<3).any() or
                                 (p.max(axis=0)>np.array(tile.shape[1::-1])-4).any())))
    chosen=[]
    for r in sorted(rows, key=lambda q: (q['tile_clipped'], -q['conf'])):
        a=np.array(r['box'])
        def duplicate(s):
            b=np.array(s['box']); overlap=np.maximum(0, np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
            return overlap > .55 * min((a[2:]-a[:2]).prod(),(b[2:]-b[:2]).prod())
        if not any(duplicate(s) for s in chosen):
            chosen.append(r)
    chosen.sort(key=lambda r: (r['box'][1],r['box'][0]))
    for i,r in enumerate(chosen,1):
        r['id']=i
    dump(dest, {'model_sha256':sha(weights), 'imgsz':1792, 'detections':chosen})


def render(source, out, decisions=None):
    image = cv2.imread(str(source))
    rows = json.loads((out/'base_detections.json').read_text())['detections']
    marks = image.copy()
    for r in rows:
        p = np.array(r['polygon'], np.int32)
        if decisions is None or r['id'] in decisions['include']:
            cv2.polylines(marks,[p],True,(255,0,255),6)
        if decisions is None:
            x,y=r['box'][:2]; label=str(r['id'])
            cv2.putText(marks,label,(x,y),0,1,(0,0,0),6,cv2.LINE_AA)
            cv2.putText(marks,label,(x,y),0,1,(255,255,255) if r['inside'] else (0,255,255),2,cv2.LINE_AA)
    if decisions is None:
        cv2.imwrite(str(out/'targets_review.jpg'),cv2.resize(marks,(1980,1484),interpolation=cv2.INTER_AREA))
        return
    for r in decisions['add']:
        poly=np.array(r['polygon'], np.float64)
        if r.get('frame')=='1449': poly*=np.divide(NATIVE,SIZE)
        cv2.polylines(marks,[np.rint(poly).astype(np.int32)],True,(255,0,255),6)
    img=Image.fromarray(cv2.cvtColor(marks,cv2.COLOR_BGR2RGB))
    img.save(out/'guide_targets.png')
    img.resize(SIZE,Image.Resampling.LANCZOS).save(out/'guide_targets_1449.png')


def generate(out, name):
    key=name[0]
    images=[out/'V1_1449.png'] + {'A':[], 'B':[out/'guide_targets_1449.png'], 'C':[out/'berj_reference.png']}[key]
    prompt=P+ ('\n\n'+SUFFIX[key] if SUFFIX[key] else '')
    args={'referenced_image_paths':[str(i) for i in images],'transparent_background':False,'prompt':prompt}
    loc=out/name
    loc.mkdir()  # immutable attempt, including interrupted ones
    dest=loc/'raw.png'
    dump(loc/'request.json', {**args,'input_sha256':[sha(i) for i in images]})
    instruction=('Use the built-in image tool exactly once. Call `await tools.image_gen__imagegen('+json.dumps(args)+
                 ')` in functions.exec (set yield_time_ms to 120000). Copy the returned PNG byte-for-byte to '+json.dumps(str(dest))+
                 '. Do not rescale, alter, or regenerate it. If unavailable, stop. Never use an API or CLI fallback.')
    codex(loc, images, instruction, vision=False)
    info=json.loads((loc/'cli.json').read_text()); calls=[]; excerpt=[]
    log=next(Path.home().joinpath('.codex/sessions').rglob(f"*{info['session']}.jsonl"),None) if info['session'] else None
    if log:
        for line in log.open():
            p=json.loads(line).get('payload',{})
            raw=p.get('input',p.get('arguments',''))
            if p.get('type') not in ('custom_tool_call','function_call'):
                continue
            markers=list(re.finditer(r'\bimage_gen__imagegen\s*\(\s*',raw))
            if not markers and p.get('name') in ('image_gen','imagegen'):
                markers=[re.match('',raw)]
            for hit in markers:
                excerpt.append(line)
                try:
                    actual,_=json.JSONDecoder().raw_decode(raw[hit.end():]); exact=all(actual[k]==args[k] for k in ('prompt','referenced_image_paths'))
                except (ValueError,KeyError,TypeError):
                    actual=None; exact=False
                calls.append({'actual':actual,'verbatim':exact})
    (loc/'tool_call_excerpt.jsonl').write_text(''.join(excerpt))
    if dest.is_file():
        with Image.open(dest) as im:
            info.update(size_wh=list(im.size),output_sha256=sha(dest))
    info.update(calls=calls,log_found=log is not None,accepted=dest.is_file() and len(calls)==1 and calls[0]['verbatim'])
    dump(loc/'receipt.json',info)


def codex(loc, images, instruction, *, vision):
    env={k:v for k,v in os.environ.items() if k not in ('OPENAI_API_KEY','CODEX_API_KEY')}
    cmd=['codex','exec','--ignore-user-config','--skip-git-repo-check','--json','--color','never',
         '-s','read-only' if vision else 'workspace-write','-C',str(loc),'-o',str(loc/'message.txt'),
         '-c','model_reasoning_effort="low"']
    if not vision:
        cmd+=['--enable','image_generation']
    for i in images:
        cmd+=['-i',str(i)]
    start=time.monotonic()
    try:
        p=subprocess.run([*cmd,'--','-'],input=instruction,env=env,capture_output=True,text=True,timeout=240)
        stdout,stderr,code=p.stdout,p.stderr,p.returncode
    except subprocess.TimeoutExpired as e:
        stdout=(e.stdout or b'').decode(errors='replace'); stderr='Codex timeout'; code=-1
    (loc/'events.jsonl').write_text(stdout); (loc/'stderr.txt').write_text(stderr)
    session=next((v['thread_id'] for s in stdout.splitlines() if s.startswith('{') and
                  (v:=json.loads(s)).get('type')=='thread.started'),None)
    dump(loc/'cli.json',{'session':session,'exit':code,'seconds':round(time.monotonic()-start,2)})


def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('mode');p.add_argument('arg',nargs='?')
    a=p.parse_args(); out=a.out.resolve(); root=out.parent
    v1=root/'RE-002/V1.png'; cv2.setNumThreads(4)
    if a.mode=='prep':
        with Image.open(v1) as im:
            assert im.size==NATIVE
            im.resize(SIZE,Image.Resampling.LANCZOS).save(out/'V1_1449.png')
        dump(out/'inputs.json',{f.name:sha(f) for f in (v1,out/'V1_1449.png',out/'berj_reference.png')})
    elif a.mode=='generate':
        assert re.fullmatch('[ABC][1-3]',a.arg)
        generate(out,a.arg)
    elif a.mode=='guide':
        decisions=out/'guide_decisions.json'
        render(v1,out,json.loads(decisions.read_text()) if decisions.exists() else None)
    elif a.mode=='detect':
        image=v1 if a.arg=='base' else out/a.arg/'aligned.png'
        dest=out/'base_detections.json' if a.arg=='base' else image.with_name('detections.json')
        lot=lot_mask(root/'v3/fraser/lane1/lot.json')
        detect(image,lot,out/'yolo11x-seg.pt',dest)
    else:
        p.error('unknown mode')


if __name__=='__main__':
    main()
