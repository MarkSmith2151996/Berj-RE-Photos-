"""RE-064 review pictures, with Google evidence isolated in the private upload root."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from .place import load
from .render import COLORS, render
from ..natural.ground import Ground, apply


def jpg(path, image, quality=93):
    if not cv.imwrite(str(path),image,[cv.IMWRITE_JPEG_QUALITY,quality]):
        raise OSError(f'Cannot write {path}')


def overlay(photo, ground, marks, *, x=0,y=0,scale=1,width=3):
    result=photo.copy()
    for m in marks:
        points=(ground.to_photo(m['pts'])-[x,y])*scale
        if not np.isfinite(points).all() or abs(points).max()>1e7: continue
        cv.polylines(result,[np.rint(points*16).astype(np.int32)],False,COLORS[m['color']],width,cv.LINE_AA,4)
    return result


def main(a):
    cv.setNumThreads(3)
    a.out.mkdir(exist_ok=True); a.private.mkdir(exist_ok=True)
    geometry=load(a.replay/'result.json'); source=cv.imread(str(a.replay/'source.png'))
    jpg(a.private/'whole_lot_google_trace.jpg',render(source,geometry))
    jpg(a.out/'whole_lot_vectors.jpg',render(source,geometry,vectors=True))
    source=None
    camera=Ground.load(a.camera)
    photo=cv.imread(str(a.photo)); slab=cv.imread(str(a.slab)); painted=cv.imread(str(a.painted))
    placed=load(a.run/'placed.json')['marks']; nudged=load(a.run/'marks.json')['marks']
    jpg(a.out/'drone_overlay.jpg',overlay(photo,camera,placed))
    jpg(a.out/'drone_nudged_overlay.jpg',overlay(photo,camera,nudged))
    jpg(a.out/'slab_overlay.jpg',overlay(slab,camera,placed)); del slab
    jpg(a.out/'painted_full.jpg',painted,95)
    jpg(a.out/'painted_2048.jpg',cv.resize(painted,(2048,round(2048*painted.shape[0]/painted.shape[1])),interpolation=cv.INTER_AREA))
    old=load(a.anchor_trace); old_z={z['id']:z for z in old['zones']}
    H=old['overhead']['to_feet']; new_H=load(a.overhead)['to_feet']; zones={z['id']:z for z in geometry['zones']}
    for key,spec in load(a.spots).items():
        if isinstance(spec,str): spec=[spec]
        pts=np.vstack([apply(H,old_z[k[4:]]['outline']) if k.startswith('old:') else apply(new_H,zones[k]['polygon']) for k in spec])
        p=camera.to_photo(pts); h,w=photo.shape[:2]
        x,y=np.maximum(np.floor(p.min(0)-24).astype(int),0)
        X,Y=np.minimum(np.ceil(p.max(0)+24).astype(int),[w,h])
        if X<=x or Y<=y:
            print(f'{key}: outside photo'); continue
        z=lambda im: cv.resize(im[y:Y,x:X],None,fx=4,fy=4,interpolation=cv.INTER_CUBIC)
        before=z(photo); after=z(painted)
        img=[before,overlay(before,camera,placed,x=x,y=y,scale=4,width=5),overlay(before,camera,nudged,x=x,y=y,scale=4,width=5),after]
        labels=['Original','Placed','Nudged','Painted']
        for tile,label in zip(img,labels):
            cv.rectangle(tile,(0,0),(210,36),(22,22,22),-1)
            cv.putText(tile,label,(8,26),cv.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2,cv.LINE_AA)
        jpg(a.out/f'{key}_x4.jpg',np.vstack([np.hstack(img[:2]),np.hstack(img[2:])]),90)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('replay','camera','photo','slab','painted','run','anchor-trace','overhead','spots','out','private'):
        p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
