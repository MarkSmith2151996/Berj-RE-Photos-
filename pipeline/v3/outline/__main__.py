"""Outline pipeline: photo -> color map -> calibrated traces -> meaning -> chooser."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from .chooser import calibration, choose, overlays
from .lot_outline_lines import inputs, run
from .meaning import locate, meaning, suspects
from .vision import PRESETS, trace

MAP_PROMPT = ('Recolor this aerial photograph as a flat segmentation map, preserving exact framing, geometry, '
              'perspective and edge positions. Pure magenta (255,0,255): subject property drivable asphalt and flush '
              'concrete gutter at grass, including cars, carts, people, paint, puddles and shadows on it. Pavement '
              'visible past a roof still counts as pavement. Cyan (0,255,255): concrete sidewalks, curbs, islands and '
              'aprons. Yellow (255,255,0): buildings with all roof caps and walls. Blue (0,0,255): public street. '
              'Green (0,255,0): grass and vegetation. Orange (255,128,0): other properties’ pavement. Black (0,0,0): '
              'everything else. Ignore thin poles and wires. No added labels, texture, outlines or shading.')


def generate(photo, out):
    from pipeline.codex_images import call
    with Image.open(photo) as im:
        source = im.convert('RGB'); source.thumbnail((2048,2048)); source.save(out/'map-source.png')
    (out/'map-prompt.txt').write_text(MAP_PROMPT)
    dest = out/'raw-color-map.png'
    receipt = call([out/'map-source.png'],MAP_PROMPT,dest,timeout=360)
    if not receipt['accepted']:
        raise RuntimeError('Built-in image generation unavailable or unaudited; see raw-color-map.receipt.json')
    return dest


def analyze(img, idx, body, path):
    # Pickle-free local cache, with source/algorithm fingerprint and per-contour arrays.
    sig = hashlib.sha256(Path(__file__).with_name('lot_outline_lines.py').read_bytes())
    for a in (img,idx,body):
        sig.update(str(a.shape).encode()); sig.update(np.ascontiguousarray(a).data)
    token = sig.hexdigest()
    if path.exists():
        with np.load(path,allow_pickle=False) as data:
            if data['token'].item()==token:
                cs = []
                for i in range(int(data['count'])):
                    c = {k:data[f'{k}{i}'] for k in ('ps','q','nrm','typ','src','border')}
                    c.update({k:bool(data[f'{k}{i}']) for k in ('hole','small')}); cs.append(c)
                return cs,data['prob'].astype(np.float32),data['segs']
    cs, prob, lab, seg = run(img,idx,body)
    del lab
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,token=token,count=len(cs),prob=prob.astype(np.float16),segs=seg,
             **{f'{k}{i}':v for i,c in enumerate(cs) for k,v in c.items() if k!='lines'})
    tmp.replace(path)
    return cs,prob,seg


CAPS = {'trace':36,'meaning':20,'checker':34,'judge_vision':300,'judge_generation':8}


def pipeline(photo, colormap, cars, out, clues=None, workers=4, sector_judge=False, *, presets=None, caps=None):
    """``presets`` limits the tracer presets; ``caps`` lowers the per-pass session caps (see CAPS)."""
    presets = tuple(presets or PRESETS); caps = {**CAPS,**(caps or {})}
    if not set(presets) <= set(PRESETS) or set(caps) != set(CAPS):
        raise ValueError('Unknown tracer preset or cap name')
    out.mkdir(parents=True,exist_ok=True)
    colormap = colormap or generate(photo,out)
    img,idx,body = inputs(photo,colormap,cars)
    cv.setNumThreads(3)
    s = img.shape[1]/5280
    from .lot_outline_lines import contours
    base = contours(idx,img.shape[:2],s)
    initial_base = base
    with ThreadPoolExecutor(3) as pool:
        fs = {n:pool.submit(trace,img,base,n,out/'initial'/n,workers=workers,cap=caps['trace']) for n in presets}
        f = pool.submit(locate,img,out/'locator',clues)
        print('Initial line pass',flush=True)
        cs,prob,segs = analyze(img,idx,body,out/'initial-lines.npz')
        traces = {n:future.result() for n,future in fs.items()}
        site = f.result()
    name, cal = calibration(cs,traces)
    (out/'calibration.json').write_text(json.dumps({'selected':name,'presets':cal},indent=2))
    spots = [(name,loc) for name,loc in site.items()]
    spots += [('automatic asphalt/trace disagreement',loc) for loc in suspects(idx,img,prob,cs,traces[name],s)
              if all(np.linalg.norm(loc-q)>40*s for q in site.values())]
    print('Meaning patches',len(spots),flush=True)
    revised,patches = meaning(img,idx,spots,out/'meaning',workers=workers,cap=caps['meaning'])
    cv.imwrite(str(out/'corrected-map.png'),revised)
    if np.array_equal(idx,revised):
        tr = traces[name]
    else:
        del prob
        base = contours(revised,img.shape[:2],s)
        print('Corrected line/trace pass',flush=True)
        with ThreadPoolExecutor(1) as pool:
            f = pool.submit(trace,img,base,name,out/'corrected'/name,workers=workers,cap=caps['trace'])
            cs,prob,segs = analyze(img,revised,body,out/'corrected-lines.npz')
            tr = f.result()
    lab = cv.cvtColor(cv.GaussianBlur(img,(0,0),s),cv.COLOR_BGR2LAB).astype(np.float32)
    print('Chooser',flush=True)
    geom, rows, shares, checker = choose(img,cs,tr,prob,lab,segs,out,cap=caps['checker'],workers=workers)
    overlays(img,cs,tr,geom,rows,out)
    from .lot_outline_lines import mask
    cv.imwrite(str(out/'lot-map-initial.png'),mask(base if np.array_equal(idx,revised) else contours(idx,img.shape[:2],s),img.shape[:2],'ps'))
    coverage = sum(int(ok.sum()) for _,ok in tr)/max(1,sum(len(ok) for _,ok in tr))
    results = dict(trace_preset=name,trace_sample_coverage=coverage,calibration=cal,shares=shares,
                   unchecked_clues=sorted(set(clues or {})-set(site)),patches=len(patches),
                   applied_patches=sum(r['changed_map_pixels']>0 for r in patches),
                   checker_batches=len({r['batch'] for r in checker}),
                   checker_rejected=sorted({r['batch'] for r in checker if not r['batch_accepted']}),
                   vision_invocations=sum(1 for p in out.rglob('receipt.json') if json.loads(p.read_text())['exit']!=-2),
                   image_generations=int((out/'raw-color-map.receipt.json').exists()),
                   defaults={'curb_grass_inset_px_at_5280':3,'building_inset_px':0,'flush_gutter':'lot'},
                   inputs={k:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for k,p in
                           [('photo',photo),('color_map',colormap),('cars',cars)] if p})
    (out/'summary.json').write_text(json.dumps(results,indent=2))
    if sector_judge:
        from pipeline.v3.judge.__main__ import run as judge_outline

        # Export independently of the RE-035 calibration winner and retain the
        # RE-035 products at their existing paths for reproducible comparisons.
        for preset in presets:
            corrected = preset=='fine' and name=='fine'
            preset_trace = tr if corrected else traces[preset]
            anchor = cs if corrected else initial_base
            if len(anchor) != len(preset_trace) or any(len(c['ps']) != len(q) for c,(q,_) in zip(anchor,preset_trace)):
                raise ValueError(f'{preset} trace/contour frame mismatch')
            cv.imwrite(str(out/f'lot-{preset}.png'),mask([dict(c,q=q) for c,(q,_) in zip(anchor,preset_trace)],img.shape[:2]))
        candidates = {'map':out/'lot-map.png','lines':out/'lot-lines.png',
                      **{preset:out/f'lot-{preset}.png' for preset in presets}}
        del lab, prob, img
        judge_outline(photo,candidates,out/'corrected-map.png',out/'sector-judge',
                      'fine' if 'fine' in presets else presets[0],workers=workers,
                      vision_limit=caps['judge_vision'],generation_limit=caps['judge_generation'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',required=True,type=Path); p.add_argument('--out',required=True,type=Path)
    for name in ('colormap','cars','clues'): p.add_argument('--'+name,type=Path)
    p.add_argument('--workers',type=int,choices=range(1,5),default=4)
    p.add_argument('--skip-sector-judge',action='store_true',help='Replay only the RE-035 workflow')
    p.add_argument('--presets',default=','.join(PRESETS),help='Comma list of tracer presets to run')
    for name,value in CAPS.items():
        p.add_argument('--cap-'+name.replace('_','-'),type=int,default=value,help=f'Session cap (default {value})')
    a = p.parse_args()
    pipeline(a.image,a.colormap,a.cars,a.out,json.loads(a.clues.read_text()) if a.clues else None,
             a.workers,sector_judge=not a.skip_sector_judge,presets=a.presets.split(','),
             caps={name:getattr(a,'cap_'+name) for name in CAPS})


if __name__=='__main__': main()
