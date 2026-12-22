"""Capture large footprints as overlapping bounded Google references in memory."""
import math
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ..reference import Reference, google, county
from ..registration import grid


def google_large(cdp, lat, lon, width_ft, height_ft, area_offset_ft=(0, 0),
                 zoom=21, device_scale_factor=2, progress=None, temporary_dir=None):
    """Assemble bounded subcaptures; image pixels are returned in memory only.

    The same zoom, scale and latitude are used for all subcaptures. Capture
    offsets are quantized to the device-pixel lattice so placements are exact.
    Alignment diagnostics compare the common area of each overlapping pair;
    they are not a substitute for per-shot seam measurements.
    """
    if min(width_ft, height_ft) <= 0:
        raise ValueError('Footprint must be positive')
    ft = grid(zoom, lat, lon)[2] / device_scale_factor
    # These chunks keep each reference below the existing image/shot limits.
    nx = math.ceil(width_ft / 230.)
    ny = math.ceil(height_ft / 420.)
    w = width_ft / nx + 20
    h = height_ft / ny + 20
    cx, cy = area_offset_ft
    refs = []
    temporary_dir=Path(temporary_dir) if temporary_dir is not None else None
    if temporary_dir is not None:
        if not temporary_dir.resolve().is_relative_to(Path('/tmp').resolve()):
            raise ValueError('Subcapture cache must be under /tmp')
        temporary_dir.mkdir(parents=True,exist_ok=True)
    for j in range(ny):
        for i in range(nx):
            east = round((cx-width_ft/2+(i+.5)*width_ft/nx)/ft)*ft
            north = round((cy+height_ft/2-(j+.5)*height_ft/ny)/ft)*ft
            request={'center':[lat,lon], 'size':[w,h], 'zoom':zoom,
                     'device_scale_factor':device_scale_factor, 'offset':[east,north]}
            image_path=temporary_dir/f'sub-{j}-{i}.png' if temporary_dir else None
            meta_path=temporary_dir/f'sub-{j}-{i}.json' if temporary_dir else None
            ref=None
            if image_path and image_path.exists() and meta_path.exists():
                saved=json.loads(meta_path.read_text())
                image=cv2.imread(str(image_path))
                if image is not None and saved.get('request')==request:
                    ref=Reference(image,saved['ft'],tuple(saved['origin']),saved['info'])
            if ref is None:
                for attempt in range(3):
                    try:
                        ref = google(cdp, lat, lon, w, h, zoom=zoom,
                                     device_scale_factor=device_scale_factor,
                                     area_offset_ft=(east, north),
                                     shot_dir=temporary_dir/f'shots-{j}-{i}' if temporary_dir else None)
                        break
                    except Exception:
                        if attempt==2: raise
                        time.sleep(2)
                if image_path:
                    if not cv2.imwrite(str(image_path),ref.image):
                        raise OSError('Could not cache temporary subcapture')
                    meta_path.write_text(json.dumps({'request':request,'ft':ref.ft,
                                                     'origin':ref.origin,'info':ref.info}))
            refs.append(ref)
            if progress:
                progress({'stage': 'capture', 'complete': len(refs), 'total': nx*ny})
    left = min(r.origin[0] for r in refs)
    top = max(r.origin[1] for r in refs)
    placements = [(round((r.origin[0]-left)/ft), round((top-r.origin[1])/ft), r) for r in refs]
    width = max(x+r.image.shape[1] for x,y,r in placements)
    height = max(y+r.image.shape[0] for x,y,r in placements)
    if width*height > 120_000_000:
        raise ValueError('Combined reference exceeds 120 million pixels')
    out = np.zeros((height,width,3),np.uint8)
    filled = np.zeros((height,width),np.uint8)
    seams = []
    for x,y,r in placements:
        a = r.image
        hh,ww = a.shape[:2]
        dest = out[y:y+hh,x:x+ww]
        mask = filled[y:y+hh,x:x+ww]
        # Centered overlapping window, deliberately bounded for phase correlation.
        yy,xx = np.nonzero(mask)
        if len(xx):
            mx,my=int(np.median(xx)),int(np.median(yy))
            x0=max(0,mx-128); x1=min(ww,mx+128)
            y0=max(0,my-128); y1=min(hh,my+128)
            if x1-x0 >= 32 and y1-y0 >= 32 and mask[y0:y1,x0:x1].all():
                old=cv2.cvtColor(dest[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY).astype(np.float32)
                new=cv2.cvtColor(a[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY).astype(np.float32)
                shift,response=cv2.phaseCorrelate(old,new)
                seams.append({'offset_px': list(shift), 'response': response})
        missing = mask == 0
        dest[missing] = a[missing]
        mask[:] = 1
    if not filled.all():
        raise ValueError('Combined Google subcaptures have gaps')
    info = {'source':'google', 'zoom':zoom, 'device_scale_factor':device_scale_factor,
            'pixel_ft':ft, 'subcaptures':[r.info for r in refs], 'seams':seams,
            'seam_scope':'subcapture overlaps only; not individual shot seams'}
    return Reference(out,ft,(left,top),info)


def county_large(directory, lat, lon, width_ft, height_ft, area_offset_ft=(0,0), progress=None):
    """Retrieve and combine bounded county subcaptures in one local metric frame."""
    if min(width_ft,height_ft)<=0:
        raise ValueError('Footprint must be positive')
    nx=math.ceil(width_ft/350.); ny=math.ceil(height_ft/350.)
    w=width_ft/nx+15; h=height_ft/ny+15
    radius=6378137.; lat_rad=math.radians(lat)
    e0=radius*math.radians(lon); n0=radius*math.asinh(math.tan(lat_rad))
    scale=.3048/math.cos(lat_rad)
    refs=[]
    for j in range(ny):
        for i in range(nx):
            east=area_offset_ft[0]-width_ft/2+(i+.5)*width_ft/nx
            north=area_offset_ft[1]+height_ft/2-(j+.5)*height_ft/ny
            lon2=math.degrees((e0+east*scale)/radius)
            lat2=math.degrees(math.atan(math.sinh((n0+north*scale)/radius)))
            ref=county(directory,lat2,lon2,w,h)
            factor=math.cos(lat_rad)/math.cos(math.radians(lat2))
            ref.ft*=factor
            ref.origin=(east+ref.origin[0]*factor,north+ref.origin[1]*factor)
            refs.append(ref)
            if progress:
                progress({'stage':'county capture','complete':len(refs),'total':nx*ny})
    ft=refs[0].ft
    if any(abs(r.ft/ft-1)>1e-8 for r in refs):
        raise ValueError('County subcaptures use different resolutions')
    left=min(r.origin[0] for r in refs); top=max(r.origin[1] for r in refs)
    placements=[(round((r.origin[0]-left)/ft),round((top-r.origin[1])/ft),r) for r in refs]
    width=max(x+r.image.shape[1] for x,y,r in placements)
    height=max(y+r.image.shape[0] for x,y,r in placements)
    if width*height>120_000_000:
        raise ValueError('Combined county reference exceeds 120 million pixels')
    image=np.zeros((height,width,3),np.uint8); mask=np.zeros((height,width),bool)
    for x,y,r in placements:
        h,w=r.image.shape[:2]; current=mask[y:y+h,x:x+w]
        image[y:y+h,x:x+w][~current]=r.image[~current]
        current[:]=True
    if not mask.all():
        raise ValueError('Combined county subcaptures have gaps')
    return Reference(image,ft,(left,top),{'source':'county','pixel_ft':ft,
                                        'subcaptures':[r.info for r in refs]})
