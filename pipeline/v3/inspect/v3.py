"""Inspection of a registered lot, including untouched edge strips and fixtures."""
import argparse
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from . import v2
from .checks import area, components, flag, overlap, sl
from .run import load, mask, overlay
from ..cleanslate.concrete import dilate, dump, image
from ..cleanslate.ground_features import presence
from ..cleanslate.outline import rim


def new_checks(spec, src, dst):
    shape=src.shape[:2]; lot=mask(spec['lot'],shape)
    edge=rim(lot)|mask(spec.get('building_edges'),shape)
    band=dilate(edge, spec.get('edge_band_px',24))&lot
    untouched=cv.absdiff(src,dst).max(2)<=3
    for key,typ,n in (('edge_objects','partial_object',30),('edge_paint','paint_trace',35)):
        semantic=mask(spec.get(key),shape)
        supported=band&untouched&semantic
        for box,m in components(dilate(supported,2)&band,n):
            pixels=int((supported[sl(box)]&m).sum())
            if pixels<n: continue
            total=int((semantic[sl(box)]&band[sl(box)]&m).sum())
            fraction=pixels/max(total,1)
            confidence=min(.99,.52+.23*fraction+.18*min(pixels/180,1))
            yield flag(typ,box,confidence,'unchanged_edge_band',serious=pixels>=65 and fraction>=.55,
                       unchanged_pixels=pixels,retained_fraction=round(fraction,3),severity=round(1.7*confidence,3))
    paint=mask(spec.get('edge_paint'),shape)
    for row in load(spec['features']) if spec.get('features') else ():
        if not row.get('verified') or not row['component_pixels']: continue
        m=image(Path(spec['feature_masks'])/(row['id']+'.png'),0)>0
        s=sl(row['mask_box']); ring=dilate(m,14)&~dilate(m,5)&~paint[s]
        obs=presence(src[s],dst[s],m,ring)
        if not obs['present']:
            yield flag('missing_feature',row['box'],.96,'source_feature_contrast',serious=True,severity=1.86,feature=row['id'],presence=obs)
    for r in load(spec['outline_qa']) if spec.get('outline_qa') else ():
        if not r['after']['over']: continue
        x,y=np.asarray(r['points']).min(0); w,h=np.asarray(r['points']).max(0)
        yield flag('outline_gap',(x,y,w+1,h+1),.50,'outline_distance',severity=.44,
                   serious=False,trace=r['name'],off_edge_px=r['after']['over'])


def rank(rows):
    """Deduplicate shared v2/v3 hypotheses; use mechanism balance for the exam.

    Keep all serious candidates. Apply diminishing priority only to a long run
    of the same defect type so semantically different defects get reviewed.
    """
    rows=sorted(rows,key=lambda f:(not f['serious'],-f['severity'],f['box']))
    keep=[]
    for r in rows:
        pair=next((q for q in keep if q['type']==r['type'] and overlap(q['box'],r['box'])>=.66*min(area(q['box']),area(r['box'])) and
                   max(area(q['box']),area(r['box']))<=4*min(area(q['box']),area(r['box']))),None)
        if pair is not None:
            pair['sources']=sorted(set(pair.get('sources',[pair['check']])+r.get('sources',[r['check']])))
        else: keep.append(r)
    used=Counter()
    for r in keep:
        k=r['type']; evidence=r.get('sources',[r['check']]); hard=k in ('outside_edit','sign_change')
        r['priority']=round(r['severity']+.11*max(0,len(evidence)-1)+.21*r['serious']-(0 if hard else .10*min(8,used[k])),4)
        used[k]+=1
    return sorted(keep,key=lambda f:(f['type'] not in ('outside_edit','sign_change'),-f['priority'],f['box']))


def inspect(spec, dest):
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=True); (dest/'crops').mkdir(exist_ok=True)
    baseline=v2.inspect(spec,dest/'v2') if not spec.get('reuse_v2') else load(spec['reuse_v2'])
    src,dst=image(spec['base']),image(spec['result']); shape=src.shape[:2]
    rows=rank(baseline['flags']+list(new_checks(spec,src,dst)))
    for i,row in enumerate(rows,1):
        x,y,r,b=row['box']; s=sl((max(x-12,0),max(y-12,0),r+12,b+12)); crop=row['crop']=f'crops/{i:04}.jpg'; row['id']=i
        row['state']='open' if row['serious'] else 'review candidate'
        im=Image.fromarray(np.vstack((src[s],dst[s]))[:,:,::-1]); im.thumbnail((1100,1100)); im.save(dest/crop,quality=92)
    result={**baseline,'flags':rows,'serious':sum(r['serious'] for r in rows),'version':3}
    overlay(dst,[r for r in rows if r['serious']],dest/'flags_overlay.jpg'); dump(dest/'flags.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__); parser.add_argument('manifest'); parser.add_argument('out'); a=parser.parse_args()
    cv.setNumThreads(4); inspect(load(a.manifest),a.out)
