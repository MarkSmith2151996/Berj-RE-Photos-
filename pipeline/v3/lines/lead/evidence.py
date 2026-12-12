"""Cache independent strip evidence in bounded ground tiles."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import cv2 as cv
from ..droneagent.compare import paint,shape,masks,lookup,sample,image,load,Ground

TILE_FT, HALO, RES = 120, 6, .1
RADIUS, SAMPLES, SUPPORT = .30, 5, .60


def tile(c,root,i,j):
    cv.setNumThreads(1)
    g=Ground.load(c['camera'])
    photo=image(c['photo'])
    lo=np.array([i,j])*TILE_FT
    bounds=np.r_[lo-HALO,lo+TILE_FT+HALO]
    roi=paint.roi_of_box(g,bounds,photo.shape)
    x,y,u,v=roi
    if x>=u or y>=v: return
    cls,lot,objects,wires,hard=masks(c)
    blocked=paint.blocked_masks(roi,cls,wires,objects)
    blocked['non_lot']=~lot[y:v,x:u] | hard[y:v,x:u]
    det=paint.detect(photo,g,roi,blocked,soft_wires=False)
    td=shape.TopDown(bounds,RES)
    layers=[shape.ground_layers(det,k,g,td,photo.shape) for k in ('yellow','blue')]
    detected=np.logical_or(*(shape.paint_px(l,6,k) for l,k in zip(layers,('yellow','blue'))))
    valid=~(layers[0]['blocked'] | layers[0]['out'])
    dist=cv.distanceTransform((~detected).astype('uint8'),cv.DIST_L2,cv.DIST_MASK_PRECISE)*RES
    np.save(root/f'{i}_{j}.npy',np.where(valid,1+(dist<=RADIUS).astype('uint8'),0))
    print(i,j,flush=True)


@lru_cache(maxsize=32)
def layer(path):
    return np.load(path) if path.exists() else np.zeros((1,1),'uint8')


def score(root,p):
    xy=sample(p)
    keys=np.floor(xy/TILE_FT).astype(int)
    vals=np.zeros(len(xy),'uint8')
    for i,j in np.unique(keys,axis=0):
        select=(keys==[i,j]).all(1)
        lo=np.array([i,j])*TILE_FT
        td=shape.TopDown(np.r_[lo-HALO,lo+TILE_FT+HALO],RES)
        vals[select]=lookup(layer(root/f'{i}_{j}.npy'),td.to_px(xy[select]))
    count=int((vals>0).sum())
    rate=float((vals==2).sum()/count) if count else None
    return dict(eligible_samples=count,paint_fraction=rate,on_paint=count>=SAMPLES and rate>=SUPPORT)


if __name__=='__main__':
    root,c=Path(sys.argv[1]),load(sys.argv[2])
    g=Ground.load(c['camera'])
    xy=np.argwhere(image(c['lot'],0)[::4,::4])[:,::-1]*4
    for i,j in np.unique(np.floor(g.to_ground(xy)/TILE_FT).astype(int),axis=0):
        if not (root/f'{i}_{j}.npy').exists():
            with ProcessPoolExecutor(1) as pool: pool.submit(tile,c,root,i,j).result()
