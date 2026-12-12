"""Run with CONFIG FRAME_DIR OUTPUT PRIVATE [--sector ID]. One subprocess per crop."""
import argparse
from itertools import combinations
from pathlib import Path
import subprocess
import sys

import cv2 as cv
import numpy as np
from shapely import LineString

from ..droneagent import compare as view
from .geometry import merge, angle, delta


def check(ms: list, dropped: list) -> dict:
    duplicates, crossings = [],[]
    for a,b in combinations(ms,2):
        x,y = LineString(a['pts']),LineString(b['pts'])
        if x.distance(y)>.33:
            continue
        if {a['kind'],b['kind']}=={'stripe','stall_line'} and x.crosses(y):
            if x.intersection(y).distance(x.boundary.union(y.boundary))>.15:
                crossings.append([a['id'],b['id']])
        if x.length>y.length:
            x,y = y,x
        if a['id']==b['id'] or (abs(delta(angle(np.array(x.coords)),angle(np.array(y.coords))))<.15
                               and x.intersection(y.buffer(.33,cap_style='flat')).length>.65*x.length):
            duplicates.append([a['id'],b['id']])
    for m in ms:
        m['checks'] = dict(unique=not any(m['id'] in p for p in duplicates),
                           no_crossing=not any(m['id'] in p for p in crossings),
                           no_leftover=m.get('evidence',m['id']) not in dropped,
                           within_limit=bool(m['error_ft']<=.17) if 'error_ft' in m else None)
    return dict(duplicates=duplicates,crossings=crossings,
                failures=[m['id'] for m in ms if False in m['checks'].values()],
                visible=sum('error_ft' in m for m in ms),
                unconfirmed=[m['id'] for m in ms if m['tag']=='unconfirmed'],
                leftover=sum(not m['checks']['no_leftover'] for m in ms))


def plate(args, sid, frame, ground, photo, raw, data, ms):
    src = frame.from_photo_img(photo,ground)
    both = view.paths(data['aerial_strokes'],frame.to_px,view.AERIAL)+view.paths(data['agent_strokes'],frame.to_px,view.AGENT)
    def vectors(fn):
        return [(m['id'],fn(m['pts']),'#54ffba' if m['tag']=='confirmed' else '#ffcf55') for m in ms]
    top,oblique = vectors(frame.to_px),vectors(ground.to_photo)
    dest = args.output/'vectors'
    for name,shape,vs in [('merged',src.shape,top),('original',raw.shape,oblique),('both',src.shape,both)]:
        view.svg(dest/f'{sid}-{name}.svg',shape,vs)
    corners = ground.to_photo(frame.to_ground([[0,0],[frame.w,0],[0,frame.h],[frame.w,frame.h]]))
    x,y = np.maximum(0,np.floor(corners.min(0)-20).astype(int))
    r,b = np.ceil(corners.max(0)+20).astype(int)
    crop = raw[y:b,x:r]
    w = 1100
    h = round(w*frame.h/frame.w)
    panels = []
    for name,img,vs in [('Drone | top down',src,[]),('Both | orange: drone   blue: aerial',src,both),
                        ('Merged | gold: unconfirmed or added',src,top),
                        ('Merged | original photo',crop,[(k,p-[x,y],c) for k,p,c in oblique])]:
        scale = min(w/img.shape[1],h/img.shape[0])
        resized = cv.resize(img,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
        tile = np.full((h+46,w+5,3),24,np.uint8)
        i,j = 46+(h-len(resized))//2,(w-resized.shape[1])//2
        tile[i:i+len(resized),j:j+resized.shape[1]] = view.draw(resized,[(k,p*scale,c) for k,p,c in vs],2)
        view.label(tile,f'{sid}   /   {name}')
        panels.append(tile)
    view.write(args.private/f'{sid}.jpg',np.hstack(panels))


def sector(args, cfg, sid):
    frame = view.Frame.from_meta(view.load(args.frames/f'{sid}-frame.json'))
    ground = view.Ground.load(cfg['camera'])
    photo = view.image(cfg['photo'])
    data = view.load(cfg['comparison'])[sid]
    placed = {x['id']:x for x in view.load(cfg['placed'])['marks']}
    for a in data['aerial_strokes']:
        if not np.allclose(a['ground_ft'],placed[a['id'].split('#clip')[0]]['ground_ft']):
            raise ValueError(a['id'])
    trace = view.load(cfg['trace'])
    parts = view.marks({k:[x for x in trace[k] if x['sector']==sid] for k in ('lines','zones','grids')})
    if view.sector_clip(parts,frame)!=data['agent_strokes']:
        raise ValueError('Sector disagrees with frozen drone trace')
    ms,groups,dropped = merge(data,cfg['blind_ft'])
    checks = check(ms,dropped)
    before = data['aerial_strokes']
    scores = view.strip_scores(photo,ground,frame,cfg,ms+[dict(m,id='before:'+m['id']) for m in before])
    if any(scores['before:'+m['id']]!=data['paint'][m['id']] for m in before):
        raise ValueError('Strip baseline differs')
    rates = {}
    for k in sorted({m['kind'] for m in ms}|{'all'}):
        def rate(items,prefix):
            vals = [scores[prefix+m['id']]['on_paint'] for m in items if k in ('all',m['kind'])]
            return [sum(vals),len(vals)]
        rates[k] = [rate(before,'before:'),rate(ms,'')]
    plate(args,sid,frame,ground,photo,view.image(cfg['original']),data,ms)
    for m in ms:
        m.update(ground_ft=m.pop('pts'),paint=scores[m['id']],before=scores.get('before:'+m['id']))
        m['photo_px'] = ground.to_photo(m['ground_ft']).tolist()
    print(sid,rates,checks['failures'],checks['duplicates'],checks['crossings'],len(dropped),len(checks['unconfirmed']))
    view.save(args.frames/f'{sid}-merge.json',dict(marks=ms,groups=groups,checks=checks,paint=rates,dropped=dropped))


def main():
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config','frames','output','private'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--sector')
    args = parser.parse_args()
    cfg = view.load(args.config)
    if args.sector:
        return sector(args,cfg,args.sector)
    (args.output/'vectors').mkdir(parents=True,exist_ok=True)
    args.private.mkdir(exist_ok=True)
    ids = view.load(cfg['trace'])['sectors']
    for sid in ids:
        subprocess.run([sys.executable,'-m',__package__,*sys.argv[1:],'--sector',sid],check=True)
    view.save(args.output/'merged.json',dict(blind_ft=cfg['blind_ft'],sectors={s:view.load(args.frames/f'{s}-merge.json') for s in ids}))


if __name__=='__main__':
    main()
