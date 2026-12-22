"""Temporary north-up imagery; keep only metric vectors and capture metadata."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from urllib.request import urlopen

import cv2 as cv
import numpy as np

from .registration import camera_metadata, grid


@dataclass
class Reference:
    image: np.ndarray
    ft: float
    origin: tuple[float, float]  # east/north of the center, at pixel (0,0)
    info: dict

    @property
    def to_feet(self):
        return np.array([[self.ft,0,self.origin[0]],[0,-self.ft,self.origin[1]],[0,0,1]])


def _get(url):
    with urlopen(url, timeout=15) as response:
        return response.read(4_000_001)


def _decode(data):
    a = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
    if a is None or a.std() < 3:
        raise ValueError('Empty or undecodable aerial image')
    return a


def county(directory, lat, lon, width_ft, height_ft):
    """Discover the most recent year at a public ArcGIS service directory."""
    root = directory.rstrip('/')
    listing = json.loads(_get(root+'?f=json'))
    services = [(int(m[1]), item['name'].split('/')[-1]) for item in listing['services']
                if item['type'] == 'MapServer' and
                (m := re.fullmatch(r'Aerial_(\d{4})(?:_Tiled)?', item['name'].split('/')[-1]))]
    if not services:
        raise ValueError('No dated aerial MapServer in directory')
    year, name = max(services)
    url = f'{root}/{name}/MapServer'
    meta = json.loads(_get(url+'?f=json'))
    tile = meta['tileInfo']
    if tile['spatialReference'].get('latestWkid',tile['spatialReference']['wkid']) not in (3857,102100):
        raise ValueError('ArcGIS cache is not Web Mercator')
    tw,th = tile['cols'],tile['rows']
    radius = 6378137
    e = radius*math.radians(lon); n = radius*math.asinh(math.tan(math.radians(lat)))
    quality = []
    for lod in sorted(tile['lods'], key=lambda x:-x['level']):
        z, res = lod['level'], lod['resolution']
        if z > meta.get('maxLOD',z): continue
        ft = res*math.cos(math.radians(lat))/.3048
        cx = (e-tile['origin']['x'])/res; cy = (tile['origin']['y']-n)/res
        a = math.floor((cx-width_ft/(2*ft))/tw); b = math.floor((cy-height_ft/(2*ft))/th)
        c = math.ceil((cx+width_ft/(2*ft))/tw); d = math.ceil((cy+height_ft/(2*ft))/th)
        if not 0 < (c-a)*(d-b) <= 240: continue
        try:
            def get(rc):
                r,s = rc
                return _decode(_get(f'{url}/tile/{z}/{r}/{s}'))
            with ThreadPoolExecutor(max_workers=8) as pool:
                tiles = list(pool.map(get, ((r,s) for r in range(b,d) for s in range(a,c))))
            if any(t.shape[:2] != (th,tw) for t in tiles): raise ValueError('Wrong county tile dimensions')
            mosaic = np.vstack([np.hstack(tiles[i:i+c-a]) for i in range(0,len(tiles),c-a)])
            return Reference(mosaic,ft,((a*tw+.5-cx)*ft,(cy-b*th-.5)*ft),
                             dict(source='county',url=url,year=year,zoom=z,pixel_ft=ft,
                                  tiles=[a,b,c,d],errors=quality,native_gsd_ft=None))
        except (OSError,ValueError) as exc:
            quality.append(f'z{z}: {exc}')
    raise ValueError(f'No usable county tiles: {quality}')


def stitch(shots, ft, info):
    """Stitch measured, overlapping screenshot placements, rejecting uncovered pixels."""
    left = min(s[0] for s in shots); top = min(s[1] for s in shots)
    right = max(x+a.shape[1] for x,y,a in shots); bottom = max(y+a.shape[0] for x,y,a in shots)
    if (right-left)*(bottom-top) > 24_000_000: raise ValueError('Screenshot grid too large')
    image = np.zeros((bottom-top,right-left,3),np.uint8)
    score = np.zeros(image.shape[:2],np.float32)
    seams=[]
    for index,(x,y,a) in enumerate(shots):
        # Compare original shot pairs before compositing replaces either side.
        for other_x,other_y,other in shots[:index]:
            ox0=max(x,other_x); oy0=max(y,other_y)
            ox1=min(x+a.shape[1],other_x+other.shape[1])
            oy1=min(y+a.shape[0],other_y+other.shape[0])
            if ox1-ox0<32 or oy1-oy0<32:
                continue
            cx=(ox0+ox1)//2; cy=(oy0+oy1)//2
            x0=max(ox0,cx-128); x1=min(ox1,cx+128)
            y0=max(oy0,cy-128); y1=min(oy1,cy+128)
            first=cv.cvtColor(other[y0-other_y:y1-other_y,x0-other_x:x1-other_x],cv.COLOR_BGR2GRAY).astype('float32')
            second=cv.cvtColor(a[y0-y:y1-y,x0-x:x1-x],cv.COLOR_BGR2GRAY).astype('float32')
            shift,response=cv.phaseCorrelate(first,second)
            seams.append(dict(offset_px=list(shift),response=float(response),
                              mean_absolute_difference=float(np.abs(first-second).mean()),
                              overlap_px=[ox1-ox0,oy1-oy0]))
        h,w = a.shape[:2]; x-=left; y-=top
        win = 1+np.minimum(np.minimum(np.arange(h), np.arange(h)[::-1])[:,None],
                           np.minimum(np.arange(w), np.arange(w)[::-1]))
        box = np.s_[y:y+h,x:x+w]
        take = score[box] < win
        image[box][take]=a[take]; score[box][take]=win[take]
    if not score.all(): raise ValueError('Screenshot grid has gaps')
    info['shot_seams']=seams
    return Reference(image,ft,(left*ft,-top*ft),info)


def google(cdp, lat, lon, width_ft, height_ft, zoom=21, device_scale_factor=1, area_offset_ft=(0, 0),
           shot_dir=None):
    """Capture through the caller's dedicated Custodian-provisioned Chrome.

    `shot_dir` optionally keeps every finished shot (and a screenshot of the page
    at any failure), so a retry continues from the last good shot.
    """
    from playwright.sync_api import TimeoutError as TimeoutError_, sync_playwright
    if device_scale_factor not in (1, 2):
        raise ValueError('Google device scale factor must be 1 or 2')
    east, north = map(float, area_offset_ft)
    if not all(map(math.isfinite, (east, north))):
        raise ValueError('Invalid Google area offset')
    shots_at = Path(shot_dir) if shot_dir is not None else None
    if shots_at: shots_at.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.connect_over_cdp(cdp, timeout=10000)
        context = browser.new_context(viewport={'width':1280,'height':940}, device_scale_factor=device_scale_factor)
        page = context.new_page()
        try:
            page.set_default_timeout(7000)
            page.set_viewport_size({'width':1280,'height':940})
            def navigate(lat,lon):
                response = page.goto(f'https://www.google.com/maps/@{lat:.9f},{lon:.9f},{zoom}z/data=!3m1!1e3',
                                     wait_until='domcontentloaded', timeout=16000)
                consent = page.get_by_role('button',name='Accept all',exact=True).first
                consent.wait_for(state='visible',timeout=1200) if 'consent.google.' in page.url else None
                if consent.is_visible(): consent.click()
                if '/sorry/' in page.url or page.locator('iframe[src*="recaptcha"]').count():
                    raise ValueError(f'Google Maps challenge at {page.url}')
                if not response or response.status >= 400:
                    raise ValueError(f'Google Maps HTTP {response.status if response else "no response"}: {page.url}')
                # Google Maps can finish loading the canvas well after DOMContentLoaded,
                # and now and then a load never gets its controls: reload once.
                layers = page.get_by_role('button',name='Layers',exact=True).first
                try:
                    layers.wait_for(timeout=25000)
                except TimeoutError_:
                    if shots_at: page.screenshot(path=str(shots_at/f'no-layers-{len(shots)}.png'),timeout=10000)
                    page.reload(wait_until='domcontentloaded',timeout=30000)
                    layers.wait_for(timeout=45000)
            def configure():
                for label in ('Globe view','Labels'):
                    setting = page.locator('button[aria-checked]').filter(has_text=label).first
                    setting.evaluate('(e) => {if(e.getAttribute("aria-checked")==="true") e.click()}')
                    from playwright.sync_api import expect
                    expect(setting).to_have_attribute('aria-checked','false',timeout=2500)
            # Use a centered, unobstructed CSS-pixel rectangle and validate scale on every shot.
            clip = dict(x=320,y=135,width=640,height=670)
            ft = grid(zoom,lat,lon)[2]
            step_x,step_y = 460,490
            xs = range(-max(0,math.ceil((width_ft/ft-640)/(2*step_x))),
                        max(0,math.ceil((width_ft/ft-640)/(2*step_x)))+1)
            ys = range(-max(0,math.ceil((height_ft/ft-670)/(2*step_y))),
                        max(0,math.ceil((height_ft/ft-670)/(2*step_y)))+1)
            if len(xs)*len(ys)>63: raise ValueError('Google screenshot grid exceeds 63 shots; use lower zoom or tighter bounds')
            cx,cy,_=grid(zoom,lat,lon); scale=2**zoom
            shots=[]; observations=[]
            for iy in ys:
                for ix in xs:
                    x,y=ix*step_x,iy*step_y
                    place=((x-320)*device_scale_factor,(y-335)*device_scale_factor)
                    kept=shots_at/f'shot-{iy}-{ix}.png' if shots_at else None
                    want=[lat,lon,zoom,device_scale_factor,x,y,east,north]
                    if kept and kept.exists() and kept.with_suffix('.json').exists():
                        saved=json.loads(kept.with_suffix('.json').read_text())
                        if saved['request']==want:
                            shots.append((*place,_decode(kept.read_bytes()))); observations.append(saved['seen'])
                            continue
                    lon2=(cx+(x+east/ft)/256)/scale*360-180
                    lat2=math.degrees(math.atan(math.sinh(math.pi*(1-2*(cy+(y-north/ft)/256)/scale))))
                    navigate(lat2,lon2)
                    configure()
                    page.get_by_role('button',name=re.compile(r'^\d[\d,.]*\s*(ft|m|km|mi)$')).first.wait_for()
                    page.wait_for_timeout(550)
                    ruler=page.locator('button.LNGekf').evaluate('(e) => [e.textContent,e.querySelector("div").getBoundingClientRect().width]')
                    distance, unit = ruler[0].split()
                    observed=float(distance.replace(',',''))*{'ft':1,'m':1/.3048,'mi':5280,'km':1000/.3048}[unit]/ruler[1]
                    if abs(observed/ft-1)>.12: raise ValueError(f'Google scale mismatch: expected {ft:.4f}, measured {observed:.4f} ft/px')
                    if page.locator('button[aria-checked]').filter(has_text='Labels').first.get_attribute('aria-checked')!='false':
                        raise ValueError('Google labels re-enabled during grid capture')
                    a=_decode(page.screenshot(clip=clip, scale='device',timeout=10000))
                    if a.shape[:2] != (670*device_scale_factor,640*device_scale_factor):
                        raise ValueError('Google screenshot device scale mismatch')
                    shots.append((*place,a))
                    observations.append(dict(offset=[x,y],ruler_ft_per_css_px=observed,
                                             ruler_ft_px=observed/device_scale_factor,url=page.url))
                    if kept:
                        if not cv.imwrite(str(kept),a): raise OSError('Could not cache Google shot')
                        kept.with_suffix('.json').write_text(json.dumps({'request':want,'seen':observations[-1]}))
            result=stitch(shots,ft/device_scale_factor,dict(source='google',zoom=zoom,
                pixel_ft=ft/device_scale_factor,device_scale_factor=device_scale_factor,
                area_offset_ft=[east,north],shot_cap=63,native_gsd_ft=None,shots=observations))
            result.origin=(result.origin[0]+east,result.origin[1]+north)
            return result
        finally:
            context.close()


def location(original: Path, center=None, address=None, cdp=None):
    if center is not None: lat,lon=map(float,center)
    elif address:
        from playwright.sync_api import sync_playwright
        from urllib.parse import urlencode
        if not cdp: raise ValueError('Address lookup requires a dedicated Custodian Chrome endpoint')
        with sync_playwright() as pw:
            browser=pw.chromium.connect_over_cdp(cdp,timeout=10000); page=browser.contexts[0].new_page()
            try:
                page.goto('https://www.google.com/maps/search/?'+urlencode({'api':1,'query':address}),timeout=16000)
                page.wait_for_url(re.compile(r'/maps/place/.*!3d[-.\d]+!4d[-.\d]+'), timeout=12000)
                match=re.search(r'!3d([-.\d]+)!4d([-.\d]+)',page.url)
                lat,lon=map(float,match.groups())
            finally:
                page.close()
    else:
        md=camera_metadata(original); lat,lon=md['lat'],md['lon']
    if lat is None or lon is None or not (-85<lat<85 and -180<=lon<=180):
        raise ValueError('Provide valid photo GPS, --center LAT LON, or --address')
    return lat,lon
