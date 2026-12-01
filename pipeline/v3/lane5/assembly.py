"""Round-two candidate selection. A rank is never a release gate."""
from pathlib import Path

import cv2 as cv
import numpy as np

from .common import X, image, load, png, save, reserve
from .gates import judge


def select(run, item, base, keep, paint, donors, road, index):
    from checks_v2.leftover import rank, residue
    from lane4.local_fill import Pavement, crop_box, fill_patch, fill_lama

    iid = item['id']; out = run/'items'/str(iid)
    fullmask = image(X/f'round2/removals/{iid}.png', True)
    env = image(X/'round2/lane1'/item['envelope'], True)
    if not np.array_equal(fullmask, env & ~(keep | paint)):
        raise ValueError(f'#{iid}: removal differs from envelope minus protection')
    if not np.any(fullmask):
        raise ValueError(f'#{iid}: no editable pixels')
    x,y,u,v = crop_box(fullmask, 0); a,b,c,d = crop_box(fullmask, 240)
    s = np.s_[b:d,a:c]; t = np.s_[y-b:v-b,x-a:u-a]
    original = base[s].copy(); mask = fullmask[s]; protected = (keep[s] | paint[s]); active = mask != 0
    best = None; best_name = None; best_score = float('inf'); ranks=[]; issues=[]
    def consider(name, candidate, extra=None):
        nonlocal best, best_name, best_score
        trial = original.copy(); trial[active] = candidate[active]
        r = rank(original,trial,mask,keep[s],paint[s]); score = float(r['score'])
        if not np.isfinite(score): raise ValueError(f'invalid score for {name}')
        ranks.append(dict(name=name, **r, **(extra or {})))
        if score < best_score: best, best_name, best_score = trial, name, score

    def plate(name, img, box):
        l,j,r,k = box
        if img is None or img.shape != (k-j,r-l,3): raise ValueError('bad registered plate geometry')
        xx,yy,uu,vv = max(a,l),max(b,j),min(c,r),min(d,k)
        where = np.s_[yy-b:vv-b,xx-a:uu-a]; patch = img[yy-j:vv-j,xx-l:uu-l]
        ring = ((cv.dilate(mask, np.ones((41,41),np.uint8))!=0) & (donors[s]==0) & (road[s]!=0))[where]
        delta = np.median(original[where][ring].astype('int16')-patch[ring],axis=0) if ring.any() else np.zeros(3)
        candidate = original.copy(); candidate[where] = np.clip(patch.astype('int16')+np.rint(delta),0,255).astype('uint8')
        consider(name,candidate,dict(color_offset_bgr=delta.tolist(),color_samples=int(ring.sum())))

    for crop in index['crops']:
        l,j,r,k = crop['bbox']
        if not(l<=x and j<=y and r>=u and k>=v): continue
        for e in crop['candidates']:
            if not e.get('path'): continue
            try: plate(e['path'],cv.imread(str(X/'lane3'/e['path'])),crop['bbox'])
            except ValueError as exc: issues.append(f"{e['path']}: {exc}")
    covered = len(ranks)
    if not covered:
        from lane3.gpt_fill import generate
        for n in (1,2):
            key = f'item-{iid}-wide-{n}'
            if not reserve(run,'fill',key): continue
            try:
                g = generate(base,[dict(crop_id=key,box=[a,b,c,d],mask=mask,output_dir=out/'generated')],'c',1)[0]
                if g['registered']: plate(key,cv.imread(g['registered']),[a,b,c,d])
                else: issues.append(g.get('blocked','generation failed'))
            except (RuntimeError,ValueError,OSError) as exc: issues.append(str(exc))

    def local(src, target, name):
        pavement = Pavement(src,road[s],donors[s]); fn = fill_lama if name=='lama' else fill_patch
        return fn(src,target,pavement=pavement)
    for method in ('patch','lama'):
        try: consider(method,local(original,mask,method))
        except (RuntimeError,ValueError,ImportError,OSError) as exc: issues.append(f'{method}: {exc}')
    if best is None:
        # Deterministic last resort; never silently drop an item with a nonempty authorization.
        consider('emergency-inpaint',cv.inpaint(original,mask,5,cv.INPAINT_TELEA)); issues.append('No standard candidates available')

    initial = best_name; initial_score=best_score
    box = list(crop_box(fullmask,64))
    def blind(key):
        frame = base.copy(); frame[s] = best
        return judge(run,key,{'candidate':frame,'untouched':base},[box],
                     'Which panel removes the central target completely and leaves plausible asphalt, preserved fixtures and only supported markings? Reject visible fragments, false markings or large seams; NONE if neither succeeds.')
    verdict = blind(f'item-{iid}-blind')
    rounds=[]
    for n in range(2):
        blob=residue(original,best,mask,keep[s],paint[s]) & mask
        pixels=int(cv.countNonZero(blob)); prev=best_score; src=best
        rounds.append(dict(round=n+1,blob_pixels=pixels));
        if not pixels: break
        for method in ('patch','lama'):
            try: consider(f'residue-{n+1}-{method}',local(src,blob,method))
            except (RuntimeError,ValueError,ImportError,OSError) as exc: issues.append(f'residue {method}: {exc}')
        rounds[-1]['improved']=best_score<prev
        if best_score>=prev: break
    if initial!=best_name:
        used_extra=sum(r['key'].endswith('-residue-blind') for r in load(run/'calls.json'))
        verdict=blind(f'item-{iid}-residue-blind') if run.name!='smoke' or not used_extra else None
    path=out/'selected.png'; png(path,np.dstack((best[t],mask[t])))
    row=dict(id=iid,origin=[x,y],box=box,path=str(path),plate_count=covered,ranked=sorted(ranks,key=lambda r:r['score']),
             initial=initial,initial_score=initial_score,winner=best_name,score=best_score,blind_winner=verdict,
             released=verdict=='candidate',reason='Blind-selected' if verdict=='candidate' else 'Best effort; final pixels did not win blind review',
             residue=rounds,issues=issues)
    save(out/'decision.json',row)
    return row
