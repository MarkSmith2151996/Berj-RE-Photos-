"""Diagnostic overlays only. Blind panels share identical crop, enlargement and line style."""
import textwrap

import cv2 as cv
import numpy as np

from ..droneagent.compare import svg

INK = '#ed44e8'
OWNER = {'drone': '#ff854b', 'aerial': '#58c8ff'}
STRIP_BG = (30,25,25)


def jpg(path, img):
    if not cv.imwrite(str(path), img, [cv.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(f'Cannot write {path}')


def crop(photo, ground, p, pad):
    xy = ground.to_photo(p)
    x,y = np.maximum(0,np.floor(xy.min(0)).astype(int)-pad)
    u,v = np.minimum(photo.shape[1::-1],np.ceil(xy.max(0)).astype(int)+pad+1)
    if x>=u or y>=v:
        raise ValueError('Marking crop falls outside the source photo')
    return photo[y:v,x:u], np.array([x,y])


def overlay(base, ground, strokes, origin, scale, color=INK):
    out = base.copy()
    for m in strokes:
        bgr = tuple(bytes.fromhex(m.get('review_color', color)[1:])[::-1])
        p = (ground.to_photo(m['pts'])-origin)*scale
        cv.polylines(out,[np.rint(p*16).astype(np.int32)],False,bgr,1 if scale < 2 else 2,cv.LINE_AA,4)
    return out


def caption(img, text, bottom=False):
    rows = textwrap.wrap(text, width=max(14, img.shape[1]//9)) or ['']
    band = np.full(((len(rows)+1)*22,img.shape[1],3), STRIP_BG, np.uint8)
    for i, line in enumerate(rows):
        cv.putText(band,line,(7,22*(i+1)),cv.FONT_HERSHEY_SIMPLEX,.51,(245,245,245),1,cv.LINE_AA)
    return np.vstack([img,band] if bottom else [band,img])


def triptych(photo, ground, alternatives, cfg):
    strokes = [m for group in alternatives for m in group]
    image, origin = crop(photo,ground,np.vstack([m['pts'] for m in strokes]),cfg.crop_pad_px)
    scale = cfg.panel_scale
    base = cv.resize(image,None,fx=scale,fy=scale,interpolation=cv.INTER_CUBIC)
    lab = cv.cvtColor(image,cv.COLOR_BGR2Lab)
    lab[:,:,0] = cv.createCLAHE(clipLimit=2.5, tileGridSize=(6,6)).apply(lab[:,:,0])
    boost = cv.resize(cv.cvtColor(lab,cv.COLOR_Lab2BGR),(base.shape[1],base.shape[0]),interpolation=cv.INTER_CUBIC)
    titles = ['Photo', 'First', 'Second'] if len(alternatives)==2 else ['Photo','Candidate']
    panels = [caption(np.vstack([overlay(base,ground,group,origin,scale), overlay(boost,ground,group,origin,scale)]), title)
              for group,title in zip([[],*alternatives],titles)]
    return np.hstack(panels)


def overview(photo, ground, polygon, drone, merged, chosen, cfg, output):
    img, origin = crop(photo,ground,polygon,cfg.crop_pad_px)
    titles = ('Source photo','Drone trace','Previous merge','Graded result')
    panels = [caption(overlay(img,ground,s,origin,1.),t) for t,s in zip(titles,([],drone,merged,chosen))]
    jpg(output/'sector.jpg', np.hstack(panels))


def vector(path, strokes, ground, hw):
    svg(path,hw,[(m['id'],ground.to_photo(m['pts']),m.get('review_color',INK)) for m in strokes])
