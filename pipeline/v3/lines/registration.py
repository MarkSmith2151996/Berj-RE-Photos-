"""Task-local Esri imagery fetch and camera-seeded stall endpoint audit."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
import math
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from ..lotmodel.camera import project

def grid(zoom, lat, lon):
    scale = 2**zoom
    x = (lon + 180) / 360 * scale
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * scale
    ft = 40075016.68557849 * math.cos(math.radians(lat)) / (256*scale*.3048)
    return x, y, ft


def download(scratch: Path, zoom: int, bounds: tuple[int,int,int,int]):
    token = os.environ.get('ESRI_API_KEY')
    config = Path.home()/'.secrets/custodian.env'
    if not token and config.is_file():
        token = next((s.partition('=')[2].strip().strip('\"\'') for s in
                      config.read_text().splitlines() if s.startswith('ESRI_API_KEY=')), None)
    if not token:
        raise ValueError('ESRI_API_KEY not configured')
    x0,y0,x1,y1 = bounds
    def tile(xy):
        x,y = xy
        dest = scratch/f'{zoom}_{x}_{y}.jpg'
        if not dest.exists():
            url = ('https://ibasemaps-api.arcgis.com/arcgis/rest/services/World_Imagery/'
                   f'MapServer/tile/{zoom}/{y}/{x}?' + urlencode({'token':token}))
            try:
                with urlopen(url, timeout=18) as response:
                    data = response.read(1_000_000)
            except (HTTPError, URLError, TimeoutError) as e:
                raise RuntimeError(f'Esri z{zoom} {x}/{y}: {getattr(e,"code",type(e).__name__)}') from None
            im = cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_COLOR)
            if im is None or im.shape != (256,256,3):
                raise ValueError(f'Esri z{zoom} {x}/{y} returned no image tile')
            dest.write_bytes(data)
        return cv.imread(str(dest))
    with ThreadPoolExecutor(max_workers=6) as pool:
        tiles = list(pool.map(tile,((x,y) for y in range(y0,y1) for x in range(x0,x1))))
    cols = x1-x0
    return np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)])


def satellite_to_feet(zoom, x0, y0, lat, lon):
    x,y,ft = grid(zoom, lat, lon)
    return np.array([[ft,0,(x0-x)*256*ft],[0,-ft,(y-y0)*256*ft],[0,0,1]])


def audit(ties, feet_per_pixel, min_fit=12, min_holdout=8):
    """Independently held-out whole stalls, never one end in both subsets."""
    if not ties:
        return {'accepted':False,'error':'No independently identified stall endpoint pairs'}
    a = np.asarray([r['photo_px'] for r in ties],float)
    b = np.asarray([r['satellite_px'] for r in ties],float)
    test = np.asarray([r['holdout'] for r in ties],bool)
    if (~test).sum()<4 or not test.any():
        return {'accepted':False,'error':'Insufficient separate fit and holdout correspondences'}
    cv.setRNGSeed(37)
    h, inliers = cv.findHomography(a[~test],b[~test],cv.RANSAC,2.5/feet_per_pixel)
    if h is None:
        return {'accepted':False,'error':'No finite stall-endpoint homography'}
    delta = np.linalg.norm(project(h,a)-b,axis=1)*feet_per_pixel
    def stats(values):
        return dict(n=len(values),median_ft=float(np.median(values)),max_ft=float(np.max(values)))
    fit, held = stats(delta[~test]), stats(delta[test])
    support = int(inliers.sum())
    return dict(accepted=support>=min_fit and held['n']>=min_holdout and
                fit['median_ft']<=.5 and held['median_ft']<=.5 and held['max_ft']<=1.,
                fit=fit, held_out=held, fit_inliers=support, photo_to_satellite=h.tolist(),
                ties=[dict(r,residual_ft=float(d)) for r,d in zip(ties,delta)])


def camera_metadata(path):
    from PIL import Image
    with Image.open(path) as im:
        xmp=im.info.get('xmp',b''); ex=im.getexif()
        exif=ex.get_ifd(34665); gps=ex.get_ifd(34853)
    if isinstance(xmp,bytes): xmp=xmp.decode(errors='replace')
    def value(*keys):
        for key in keys:
            m=re.search(r'\b'+key+r'\s*=\s*["\']([+\-]?[0-9.]+)["\']',xmp)
            if m: return float(m[1])
        return None
    lat,lon=value('GpsLatitude','GPSLatitude'),value('GpsLongitude','GPSLongitude')
    def deg(numbers): return sum(float(v)/f for v,f in zip(numbers,(1,60,3600)))
    if lat is None and 2 in gps: lat=deg(gps[2])*(-1 if gps.get(1)=='S' else 1)
    if lon is None and 4 in gps: lon=deg(gps[4])*(-1 if gps.get(3)=='W' else 1)
    return dict(lat=lat,lon=lon,height_m=value('RelativeAltitude'),yaw_deg=value('GimbalYawDegree','FlightYawDegree'),
                pitch_deg=value('GimbalPitchDegree'),roll_deg=value('GimbalRollDegree'),
                equiv_mm=float(exif.get(41989,0)) or None)


def _shape_from_rows(shape, rows):
    """Use differences of adjacent indexed starts to estimate the ground horizon."""
    vps=[]
    for slots,lines,_ in rows:
        a=np.asarray(lines,float)
        if len(a)<3: continue
        for pts in [a.mean(axis=1),a[:,0],a[:,1]]:
            ratios=np.linalg.norm(np.diff(pts,axis=0),axis=1)/np.diff(slots)
            if not np.all(ratios>0): continue
            # For an equally spaced plane row, 1/sqrt(image interval) is linear in index.
            c,d=np.polyfit((np.asarray(slots[:-1])+np.asarray(slots[1:]))/2,ratios**-.5,1)
            if abs(c)<1e-6: continue
            vp=(c*slots[0]+d)*(pts[-1]-pts[0])/(c*(slots[-1]-slots[0]))+pts[-1]
            if abs(vp[0])<20*shape[1] and abs(vp[1])<2*shape[0]: vps.append(vp)
    if not vps: return None
    return float(np.median(np.asarray(vps)[:,1]))


def photo_registration(photo, src, allowed, rows):
    from .layout import solve_camera, evidence, ridge
    from .photo import dump
    from .wipe import px
    from ..lotmodel.camera import ground
    conf=photo.data(); metadata=camera_metadata(photo.original)
    h,w=src.shape[:2]; focal=np.hypot(w,h)*(metadata['equiv_mm'] or 35)/np.hypot(36,24)
    y_min=np.where(allowed)[0].min() if allowed.any() else h
    horizon=_shape_from_rows((h,w),rows)
    pitch=metadata['pitch_deg']; yaw=metadata['yaw_deg']; height=metadata['height_m']
    no_pitch=pitch is None
    if no_pitch: pitch=-np.degrees(np.arctan2(h/2-(horizon if horizon is not None else y_min-h*.3),focal))
    radians=np.clip(np.radians(abs(pitch)),.03,1.55)
    horizon=min(h/2-focal*np.tan(radians),y_min-h*.05)
    pitch=float(np.degrees(np.arctan2(h/2-horizon,focal)))
    scale_measurement=conf.get('reference_scale')
    grade='metadata height (approximate)' if height and height>0 else 'unscaled; four-inch physical width unverified'
    assumed_h=height/.3048 if height and height>0 else 1.
    if scale_measurement:
        grade='per-photo measured reference'
    g=ground((h,w),focal,horizon,np.tan(np.radians(metadata['roll_deg'] or 0)))
    if scale_measurement:
        points=project(g,scale_measurement['photo_px']); distance=np.linalg.norm(points[1]-points[0])
        if distance<=0 or scale_measurement['feet']<=0: raise ValueError('Invalid measured reference scale')
        assumed_h=scale_measurement['feet']/distance
    az=np.radians(yaw or 0)
    rot=np.array([[np.cos(az),np.sin(az),0],[-np.sin(az),np.cos(az),0],[0,0,1]])
    H=rot@np.diag([assumed_h,assumed_h,1])@g
    metric=bool(scale_measurement or (height and height>0)); measured=[(s,q) for s,q,_ in rows if len(s)>=3]
    camera=dict(focal_px=float(focal),pitch_deg=-pitch,height_ft=float(assumed_h),source=grade)
    if measured:
        spacings=[]; spans=[]
        for s,q in measured:
            mapped=project(H,q).reshape(-1,2,2)
            spacings.extend(np.linalg.norm(np.diff(mapped.mean(axis=1),axis=0),axis=1)/np.diff(s))
            spans.extend(np.linalg.norm(mapped[:,1]-mapped[:,0],axis=1))
        if min(spacings+spans)>0:
            refined, info=solve_camera((h,w),focal,measured,height_ft=assumed_h,pitch_deg=pitch,
                       yaw_deg=yaw or 0.,spacing_ft=float(np.median(spacings)),span_ft=float(np.median(spans)))
            y,x=np.where(allowed)
            if not len(x) or np.min(refined[2,0]*x+refined[2,1]*y+refined[2,2])>0:
                H=refined; camera.update(info,source=grade)
    if not metric:
        # Choose a pseudo-unit in which a typical detected image stripe is roughly
        # one third of a unit wide. Perspective remains useful without claiming feet.
        x,y=np.where(allowed)[1],np.where(allowed)[0]
        if len(x):
            point=np.array([np.median(x),np.median(y)])
            q=project(H,[point,point+[px(w,3),0]])
            H[:2]*=(1/3)/max(np.linalg.norm(q[1]-q[0]),1e-6)
    elif scale_measurement:
        q=project(H,scale_measurement['photo_px']); H[:2]*=scale_measurement['feet']/np.linalg.norm(q[1]-q[0])
    reg=dict(accepted=False,camera=camera,metadata=metadata,units='feet' if metric else 'relative',
             camera_fallback=('visible row spacing/vanishing geometry' if horizon is not None and measured else
                              'insufficient row evidence; approximate image plane') if no_pitch else None,
             fallback='row pattern only',error='No metric camera/GPS/row evidence for imagery')
    sat=None; transform=None
    lat,lon=metadata['lat'],metadata['lon']
    if metric and lat is not None and lon is not None and abs(lat)<80 and rows and conf.get('satellite',False) and photo.reference is None:
        pts=project(H,np.concatenate([np.asarray(q).reshape(-1,2) for _,q,_ in rows])); e0,n0=np.min(pts,axis=0); e1,n1=np.max(pts,axis=0)
        errors=[]
        for z in (20,19,18):
            x,y,ft=grid(z,lat,lon); ft_tile=256*ft; pad=max(8,.15*max(e1-e0,n1-n0))
            a,b,c,d=(math.floor(x+(e0-pad)/ft_tile),math.floor(y-(n1+pad)/ft_tile),
                     math.floor(x+(e1+pad)/ft_tile)+1,math.floor(y-(n0-pad)/ft_tile)+1)
            if not 0<(c-a)*(d-b)<=48: continue
            try:
                with TemporaryDirectory(prefix='lines-esri-') as scratch:
                    sat=download(Path(scratch),z,(a,b,c,d))
            except (RuntimeError,ValueError,OSError) as exc: errors.append(str(exc)); continue
            transform=np.linalg.inv(satellite_to_feet(z,a,b,lat,lon))@H
            auto=[]; sat_ink=evidence(sat); mask=np.full(sat.shape[:2],255,np.uint8)
            for row,(slots,lines,color) in enumerate(rows):
                for slot,line in zip(slots,lines):
                    q=project(transform,line)
                    hit,quality,_,ends=ridge(q,sat_ink[color],mask,max(2,round(2/ft)),5)
                    if quality<.58 or ends is None or ends[1]-ends[0]<.7: continue
                    for j,t in enumerate(ends):
                        auto.append(dict(stall=f'{row}/{slot}',photo_px=np.asarray(line[j]).tolist(),
                            satellite_px=(hit[0]+t*(hit[1]-hit[0])).tolist(),holdout=bool((row+slot)%3==0)))
            manual=conf.get('satellite_ties',[])
            if not (conf.get('satellite_tile_bounds')==[a,b,c,d] and conf.get('satellite_zoom')==z): manual=[]
            result=audit(manual or auto,ft)
            reg.update(result,zoom=z,tile_bounds=[a,b,c,d],candidate_pairs=len(auto),fetch_errors=errors,
                       feet_per_tile_pixel=ft,camera_seed=transform.tolist())
            if not manual: reg.update(accepted=False,error='Automated endpoint identity is unverified')
            if reg['accepted']:
                transform=np.asarray(reg['photo_to_satellite']); reg.update(fallback=None,error=None)
            break
        if sat is None: reg.update(error='Imagery unavailable or footprint exceeded tile cap',fetch_errors=errors)
    dump(photo.out/'registration.json',reg)
    return H,reg,sat,transform
