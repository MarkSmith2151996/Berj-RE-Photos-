"""Reference-backed runner. Browser endpoints are supplied separately from logged job data."""
import json
import os

import cv2 as cv
import numpy as np

from . import compare_pattern, pattern, reference
from .photo import decode,dump,save
from .registration import camera_metadata


def run(photo, workers, vision_limit):
    from .render import render_lines
    cfg=json.loads(photo.reference.read_text()); cdp=os.environ.get('LINES_CHROME_CDP')
    center=reference.location(photo.original,cfg.get('center'),cfg.get('address'),cdp)
    size=tuple(map(float,cfg.get('footprint_ft',(300,300))))
    if len(size)!=2 or any(not 0<s<=1800 for s in size): raise ValueError('Invalid overhead footprint_ft')
    refs={}; attempts=[]
    sources=[]
    if cdp:
        from playwright.sync_api import Error
        sources.append(('google',lambda:reference.google(cdp,*center,*size,cfg.get('zoom',21)),(Error,)))
    if cfg.get('county_directory'):
        sources.append(('county',lambda:reference.county(cfg['county_directory'],*center,*size),()))
    for key,fn,errors in sources:
        try:
            refs[key]=fn()
            attempts.append(refs[key].info)
        except (OSError,ValueError,KeyError,*errors) as exc:
            attempts.append(dict(source=key,error=str(exc)))
    chosen=cfg.get('prefer')
    ref=refs.get(chosen) or (min(refs.values(),key=lambda r:r.ft) if refs else None)
    dump(photo.out/'capture.json',dict(center=center,sources=attempts,selected=ref.info['source'] if ref else None))
    if ref is None:
        raise RuntimeError(f'No usable reference: {attempts}; supply LINES_CHROME_CDP or county_directory')
    # Trace and tie coordinates are capture-bound; never silently use them on a fallback or changed grid.
    review=cfg.get('review')
    if review:
        sig=review['frame']; expected=dict(source=ref.info['source'],zoom=ref.info['zoom'],
                        center=list(center),origin=list(ref.origin),size=list(ref.image.shape[1::-1]))
        if sig!=expected: raise ValueError(f'Reference review grid changed: expected {expected}')
    else: review={}
    inventory=pattern.analyze(ref,review.get('trace'),review.get('roi'))
    dump(photo.out/'pattern.json',inventory)
    layout=json.loads((photo.out/'layout.json').read_text())
    src,_,lot,keep=photo.load()
    reg,matching=pattern.registration(layout['photo_to_feet'],ref,camera_metadata(photo.original),
                                      center,review.get('ties',()),review.get('matching_seed'))
    reg.update(camera=layout.get('registration',{}).get('camera'),reference_source=ref.info['source'])
    result=pattern.merge(layout,inventory,reg,matching,ref,lot&~keep,row_anchors=review.get('row_anchors'),
                         preserve_fragments=review.get('preserve_fragments'))
    dump(photo.out/'registration.json',reg); dump(photo.out/'layout.json',result)
    col={'visible':(65,230,70),'pattern':(80,90,250),'reference':(240,175,45)}
    for e in result['elements']:
        cv.polylines(src,[np.rint(e['photo_px']).astype(np.int32)],e['fill'],col[e['source']],3,cv.LINE_AA)
    save(photo.out/'layout_on_v1.jpg',src)
    render_lines(photo)
    if vision_limit:
        H=np.asarray(reg.get('photo_to_reference',matching))
        alpha=cv.imread(str(photo.out/'fresh-lines.png'),cv.IMREAD_UNCHANGED)[...,3]
        qa=compare_pattern.judge(ref,H,decode(photo.out/'fresh.png'),decode(photo.out/'clean.png'),
                          alpha,workers=workers,limit=vision_limit)
        dump(photo.out/'pattern-judge.json',qa)
