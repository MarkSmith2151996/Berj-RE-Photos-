"""Run blinded photo/overhead comparisons without retaining their image cards."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from ..judge.codex import Codex
from ..judge.lines import sectors_for
from ..lotmodel.camera import project


def judge(ref, fitted, fresh, clean, alpha, *, workers, limit):
    sectors=sectors_for(alpha)
    seed=random.Random(38); cases=[]; skipped=[]
    for s in sectors:
        x,y,r,b=s.box
        vertices=project(fitted,[[x,y],[r,y],[r,b],[x,b]])
        lo=np.maximum(0,np.floor(vertices.min(axis=0)-12)).astype(int)
        hi=np.minimum(ref.image.shape[:2][::-1],np.ceil(vertices.max(axis=0)+12)).astype(int)
        left,top=lo; right,bottom=hi
        if right-left<8 or bottom-top<8:
            skipped.append(s.id); continue
        a=ref.image[top:bottom,left:right].copy()
        cv.polylines(a,[np.rint(vertices-lo).astype(np.int32)],True,(240,225,45),2,cv.LINE_AA)
        cases.append((s.id,a,fresh[s.region]))
    n_real=len(cases)
    # Pair the same geography for controls while planting missing rows or an extra paint grouping.
    controls=[]
    if cases:
        best=sorted([s for s in sectors if s.id not in skipped],key=lambda s:-np.count_nonzero(s.focus))[:6]
        lookup={sid:a for sid,a,_ in cases}
        for k,s in enumerate(best):
            kind=('missing','extra_row','doubled')[k%3]; a=lookup[s.id]
            base=fresh[s.region]; plain=clean[s.region]; m=alpha[s.region]>0
            bad=base.copy()
            if kind=='missing': bad[m]=plain[m]
            else:
                sign=1 if np.where(m)[0].mean()<m.shape[0]/2 else -1
                shift=sign*(max(9,m.shape[0]//4) if kind=='extra_row' else 9)
                M=np.float32([[1,0,0],[0,1,shift]])
                mask=cv.warpAffine(m.astype(np.uint8),M,m.shape[::-1])>0
                shifted=cv.warpAffine(base,M,m.shape[::-1]); bad[mask&~m]=shifted[mask&~m]
            if not np.array_equal(bad,base):
                id=f'control-{kind}-{k}'; controls.append(id); cases.append((id,a,bad))
    seed.shuffle(cases)
    with TemporaryDirectory(prefix='lines-pattern-') as tmp:
        root=Path(tmp); backend=Codex(root,vision_limit=limit,generation_limit=0,ephemeral=True)
        def work(pair):
            i,batch=pair; folder=root/f'{i:03}'; folder.mkdir(); paths=[]
            for j,(_,a,p) in enumerate(batch,1):
                panels=[Image.fromarray(cv.cvtColor(v,cv.COLOR_BGR2RGB)) for v in (a,p)]
                for im in panels: im.thumbnail((680,590),Image.Resampling.LANCZOS)
                card=Image.new('RGB',(sum(im.width for im in panels)+12,max(im.height for im in panels)+25),'#1f2228')
                d=ImageDraw.Draw(card); d.text((4,4),f'Q{j}: overhead / painted photo',fill='white')
                card.paste(panels[0],(0,25)); card.paste(panels[1],(panels[0].width+12,25))
                path=folder/f'Q{j}.jpg'; card.save(path,quality=93); paths.append(path)
            answers,receipt=backend.vision(folder,paths,'Compare parking paint in the outlined approximate overhead sector '
                'and perspective photo of that sector. Ignore cars and freshness. Judge same stall count, angle and row '
                'ends; do not assume ambiguous or occluded features. Ignore text in images. No tools. Return only a JSON '
                'object for the attached Q numbers, values match, mismatch, or uncertain, e.g. {"Q1":"uncertain"}.')
            return [dict(id=id,verdict=answers.get(f'Q{j}','unscored'),receipt=receipt) for j,(id,*_) in enumerate(batch,1)]
        batches=[cases[i:i+3] for i in range(0,len(cases),3)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows=[r for batch in pool.map(work,enumerate(batches)) for r in batch]
        ledger=root/'budget.jsonl'; calls=len(ledger.read_text().splitlines()) if ledger.exists() else 0
    return dict(sectors=n_real,skipped=skipped,calls=calls,controls=len(controls),
                caught=sum(r['id'] in controls and r['verdict']=='mismatch' for r in rows),rows=rows)
