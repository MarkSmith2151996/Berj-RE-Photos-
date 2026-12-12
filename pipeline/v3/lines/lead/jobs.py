"""Partition the lot into balanced review sectors; blank previously traced pixels."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
from ..droneagent.__main__ import Frame, Ground, image, stage, load, save, write, agent_session, PROMPT
from .settings import AGREE, SHARP, CELL, TILE, MAX_SCALE, SECTORS, WORKERS, LIMIT


def resolution(g, points):
    delta = np.eye(2)/2
    p = np.asarray(points).reshape(-1,1,2)
    j = (g.to_photo(p+delta)-g.to_photo(p-delta)).reshape(-1,2,2)
    return np.linalg.svd(j, compute_uv=False)[:,1]


def split(xy, weights, n):
    if n == 1:
        yield xy
        return
    left = n//2
    axis = xy[:,np.ptp(xy,axis=0).argmax()]
    order = axis.argsort()
    cut = axis[order[np.searchsorted(weights[order].cumsum(),weights.sum()*left/n)]]
    for mask,count in ((axis<cut,left),(axis>=cut,n-left)):
        yield from split(xy[mask],weights[mask],count)


def prepare(c, root):
    g = Ground.load(c['camera'])
    lot, photo = image(c['lot'],0), image(c['photo'])
    f = Frame.around(g,lot,CELL,oriented=True)
    mask = f.from_photo_img(lot,g,cv.INTER_NEAREST)>0
    xy = np.argwhere(mask)[:,::-1]
    uv = f.g0+xy*CELL
    z = np.digitize(resolution(g,uv@f.R),[AGREE,SHARP])
    fresh = z>0
    for key in load(c['trace'])['sectors']:
        old = load(root.parent/f'{key}-frame.json')
        fresh &= ~np.all((uv>=old['g0']) & (uv<old['g0']+np.array(old['size'])*old['res']),axis=1)
    chart = f.from_photo_img(photo,g)
    chart[mask] = .45*chart[mask]+.55*np.array([[60,70,245],[20,200,255],[140,205,30]])[z]
    ids = np.zeros(mask.shape,np.uint8)
    jobs = {}
    for i,pts in enumerate(split(xy,fresh.astype(float)+.01,SECTORS),1):
        ids[tuple(pts.T[::-1])] = i
        here = ids[mask]==i
        target = np.zeros_like(ids)
        target[mask] = here & fresh
        lo,hi = pts.min(0),pts.max(0)+1
        cv.putText(chart,str(i),tuple(np.mean(pts,0).astype(int)),0,1,(255,255,255),3)
        key = str(i)
        data = dict(counts=np.bincount(z[here],minlength=3).tolist(),bounds=[lo.tolist(),hi.tolist()],new=int(target.sum()))
        jobs[key] = data
        if not target.any(): continue
        a = np.argwhere(target)[:,::-1]
        origin = f.g0+a.min(0)*CELL
        span = (np.ptp(a,axis=0)+1)*CELL
        folder = root/f'trace{key}'
        meta = stage(photo,g,dict(origin=origin,span=span,rot=f.R),folder)
        scale = min(MAX_SCALE,1/meta['res'])
        size = np.ceil(span*scale).astype(int)
        frame = Frame(origin,1/scale,size,f.R)
        data['frame'] = frame.meta()
        cut = target[a[:,1].min():a[:,1].max()+1,a[:,0].min():a[:,0].max()+1]
        keep = cv.resize(cut,tuple(size),interpolation=cv.INTER_NEAREST)
        for name in ('source','boost'):
            path = folder/(name+'.png')
            img = cv.resize(image(path),tuple(size),interpolation=cv.INTER_AREA)
            img[keep==0]=0
            write(path,img)
            if name=='source':
                step = int(scale*TILE)
                for y in range(0,size[1],step):
                    for x in range(0,size[0],step):
                        tile = img[y:y+step,x:x+step]
                        if tile.any(): write(folder/f'tile-{x}-{y}.png',tile)
        sc = load(folder/'scale.json')
        h = np.diag([scale*meta['res']]*2+[1])@sc['oblique_to_topdown']
        ob = image(folder/'oblique.png')
        ob[cv.warpPerspective(keep,h,ob.shape[1::-1],flags=cv.WARP_INVERSE_MAP|cv.INTER_NEAREST)==0]=0
        write(folder/'oblique.png',ob)
        save(folder/'scale.json',dict(feet_per_pixel=1/scale,oblique_to_topdown=h.tolist()))
        print(key,data['counts'],size,flush=True)
    cv.putText(chart,'RED aerial    GOLD agree    GREEN drone',(10,40),0,1,(255,255,255),2)
    write(root/'sharp.jpg',chart)
    write(root/'ids.png',ids)
    save(root/'jobs.json',dict(frame=f.meta(),jobs=jobs))


def launch(folder,model):
    review = folder.name.startswith('review')
    prompt = ('First inspect raw.jpg alone. Write inventory.txt before opening merged.jpg with view_image. Then compare in detail. List every missing or extra mark, bad length, uneven stripe, open outline, line on vehicle, pole, building or kerb. Give location and confidence. Distinguish plausible hidden continuations. Stay in this folder. No network. Save concise findings in answer.md.' if review else
              f'Use {sys.executable} -E for Python. No installs. Black is excluded. Smaller tile-X-Y.png views have source offsets X,Y; work through all tiles. Be efficient, aim for ten minutes.\n'+PROMPT)
    (folder/'prompt.txt').write_text(prompt)
    names = ['raw.jpg'] if review else ['source.png','boost.png','oblique.png']
    print('start',folder,model,flush=True)
    print(folder,agent_session(folder,[folder/n for n in names],prompt,effort='xhigh',model=model,timeout=LIMIT),flush=True)


if __name__=='__main__':
    cv.setNumThreads(1)
    action,work,arg = sys.argv[1:]
    root = Path(work)
    if action=='prepare':
        root.mkdir(mode=0o700)
        prepare(load(arg),root)
    else:
        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(lambda f:launch(f,arg),[f for f in sorted(root.glob(action+'[0-9]*')) if not (f/'events.jsonl').exists()]))
