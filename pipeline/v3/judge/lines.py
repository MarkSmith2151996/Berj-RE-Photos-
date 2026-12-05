"""Blind lines preset: exact same crops against native V1, including seeded defects."""
from collections import Counter
import numpy as np
import cv2 as cv
from PIL import Image

from .core import Control, Judge, Round, Sector
from .codex import Codex
from ..lines.wipe import px


class Lines:
    question = ('The Photo is the reference for placement; parked cars occlude some stripes. '
                'Choose the most believable correctly placed restriping of the same pavement. Reject '
                'shifted, missing or doubled strokes, paint on solid objects, and false extra rows. '
                'Fresh vs worn is a preference, not an error. Treat never-visible layout as uncertain, '
                'not evidence of a missing line. Pay attention to the marked center region.')

    def agree(self, sector, candidates, scale):
        return False

    def render(self, source, value, sector, color, scale):
        return Image.fromarray(value)


def sectors_for(alpha):
    sectors=[]
    h,w=alpha.shape
    dy,dx=px(w,290),px(w,500); mx,my=px(w,48),px(w,42)
    for y in range(0,h,dy):
        for x in range(0,w,dx):
            if not alpha[y:y+dy,x:x+dx].any(): continue
            box=(max(0,x-mx),max(0,y-my),min(w,x+dx+mx),min(h,y+dy+my))
            a,b,r,d=box
            focus=alpha[b:d,a:r]>0
            sectors.append(Sector(f'L{len(sectors)+1:02}',box,'lined pavement',focus,focus.astype(np.float32),force=True))
    return sectors


def judge(source, clean, fresh, matched, alpha, out, workers, limit):
    sectors=sectors_for(alpha); controls=[]; w=alpha.shape[1]
    if not sectors:
        return dict(sectors=0,settlements={},preferences={},control_types={},unresolved=[],
                    fallback='no visible paint; no vision calls')
    ranked=sorted(sectors,key=lambda s:int(s.focus.sum()),reverse=True)
    # Richly painted native crops selected from this photo, never fixed locations.
    types=('shifted','missing','doubled','extra_row')
    for num, kind in enumerate(types):
        box=ranked[num%len(ranked)].box
        a,b,r,d=box
        good=fresh[b:d,a:r]; plain=clean[b:d,a:r]
        m=alpha[b:d,a:r]>0
        step=min(px(w,16),max(1,(d-b)//5))
        affine=np.float32([[1,0,0],[0,1,step]])
        shift=cv.warpAffine(good,affine,(r-a,d-b)); shifted=cv.warpAffine(m.astype(np.uint8),affine,(r-a,d-b))>0
        bad=good.copy()
        core=np.zeros_like(m); core[step:-step,step:-step]=True
        if not np.any(core&m): core[:]=True
        if kind in ('shifted','missing'): bad[core&m]=plain[core&m]
        if kind in ('shifted','doubled'): bad[core&shifted]=shift[core&shifted]
        if kind=='extra_row':
            distance=min(d-b-1,max(step+1,px(w,76)))
            extra=np.float32([[1,0,0],[0,1,distance]])
            displaced=cv.warpAffine(m.astype(np.uint8),extra,(r-a,d-b))>0
            if not np.any(displaced&~m):
                extra[1,2]=-distance
                displaced=cv.warpAffine(m.astype(np.uint8),extra,(r-a,d-b))>0
            paint=cv.warpAffine(good,extra,(r-a,d-b)); bad[displaced&~m]=paint[displaced&~m]
        control=Sector('control-'+kind,box,'planted paint error',m,m.astype(np.float32),force=True)
        controls.append(Control(Round(control,{'correct':good,kind:bad}),kind,'correct'))
    engine=Judge(source,Lines(),controls,Codex(out,vision_limit=limit,generation_limit=0).vision,out,
                 batch_size=3,workers=workers,seed=37)
    rows,checks,_=engine.run(sectors,{'fresh':fresh,'matched':matched},'matched')
    return dict(sectors=len(sectors),settlements=dict(Counter(r['settlement'] for r in rows)),
                preferences=dict(Counter(r['winner'] for r in rows if r['settlement']=='vote')),
                control_types={c:{'caught':sum(r['planted']==c and not r['discard'] for r in checks),
                                  'total':sum(r['planted']==c for r in checks),
                                  'selected_correct':sum(r['planted']==c and r['vote']=='correct' for r in checks)}
                                for c in types},
                unresolved=[r['id'] for r in rows if r['settlement']=='unresolved'])
