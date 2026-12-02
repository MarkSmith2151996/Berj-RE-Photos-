"""RE-022: one-off CPU clean-slate review for the frozen Fraser frame."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import cv2 as cv
import numpy as np

from ..lotmodel import compare, model
from ..lotmodel.camera import project
from ..lane4.local_fill import native_lama, plane, quilt

BASE = Path('review/RE-002/V1.png')
SOURCE = Path('input/fraser/original.jpg')


def read_json(path):
    return json.loads(path.read_text())


def grid(img, step):
    out = img.copy()
    for y in range(step, len(out), step):
        for x in range(step, out.shape[1], step):
            cv.drawMarker(out, (x, y), (255, 200, 0), cv.MARKER_CROSS, 8)
            cv.putText(out, f'{x},{y}', (x+3, y-3), cv.FONT_HERSHEY_SIMPLEX, .35,
                       (255, 240, 0), 1, cv.LINE_AA)
    return out


def write(path, image):
    if not cv.imwrite(str(path), image):
        raise OSError(f'Could not write {path}')


def imagery():
    token = os.environ.get('ESRI_API_KEY')
    if not token:
        for line in Path('/home/dev/.secrets/custodian.env').read_text().splitlines():
            if line.startswith('ESRI_API_KEY='):
                token = line.partition('=')[2].strip().strip('\"\'')
                break
    if not token:
        raise RuntimeError('ESRI_API_KEY is not configured')

    def tile(pair):
        x, y = pair
        url = ('https://ibasemaps-api.arcgis.com/arcgis/rest/services/World_Imagery/'
               f'MapServer/tile/19/{y}/{x}?' + urlencode({'token': token}))
        try:
            with urlopen(url, timeout=20) as response:
                image = cv.imdecode(np.frombuffer(response.read(1000000), np.uint8), cv.IMREAD_COLOR)
        except (HTTPError, URLError, TimeoutError) as exc:
            raise RuntimeError(f'Esri tile {x}/{y} unavailable ({getattr(exc, "code", type(exc).__name__)})') from None
        if image is None or image.shape != (256, 256, 3):
            raise RuntimeError(f'Esri tile {x}/{y} is not a 256px image')
        return image

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        tiles = list(pool.map(tile, [(x, y) for y in range(193587, 193592) for x in range(141346, 141351)]))
    return np.vstack([np.hstack(tiles[i:i+5]) for i in range(0, 25, 5)])


def register():
    # Rotated tile coordinates -> half-size top-down coordinates. Initial
    # local registration, refined with ground-level ties below.
    ties = [([683, 1001], [965, 87]), ([681, 788], [937, 579]),
            ([582, 1010], [748, 50]), ([861, 898], [1404, 365])]
    src, dst = map(lambda pts: np.array(pts, np.float64), zip(*ties))
    A = np.linalg.lstsq(np.column_stack((src, np.ones(len(src)))), 2*dst, rcond=None)[0].T
    residual = (src @ A[:, :2].T + A[:, 2])/2 - dst
    return A, dict(ties=ties, half_top_residual_px=np.linalg.norm(residual, axis=1).tolist(),
                   matrix_rotated_mosaic_to_model_top=A.tolist())


def preview(im, width=2048):
    return cv.resize(im, (width, round(len(im)*width/im.shape[1])), interpolation=cv.INTER_AREA)


def ink_features(im):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    white = cv.morphologyEx(gray, cv.MORPH_TOPHAT, cv.getStructuringElement(cv.MORPH_ELLIPSE, (21, 21)))
    yellow = (im[..., 2].astype(np.float32) + im[..., 1].astype(np.float32))/2 - im[..., 0]
    yellow = cv.morphologyEx(yellow, cv.MORPH_TOPHAT, cv.getStructuringElement(cv.MORPH_ELLIPSE, (21, 21)))
    return gray, white, yellow


def coords(p):
    return np.rint(p).astype(np.int32)


def dilate(mask, r):
    return cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*r+1, 2*r+1)))


def paint_fit(points, ink, excluded, radius, threshold, slope=5):
    a, b = np.asarray(points)
    d = b-a
    normal = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    t = np.linspace(.025, .975, max(12, int(np.linalg.norm(d)/2)))
    offsets = np.arange(-radius, radius+1.)
    drift = np.array([-slope, 0, slope])
    q = coords(a + t[None, None, :, None]*d +
               (offsets[:, None, None, None] + drift[None, :, None, None]*(2*t[None, None, :, None]-1))*normal)
    x = q[..., 0].clip(0, ink.shape[1]-1)
    y = q[..., 1].clip(0, ink.shape[0]-1)
    samples = np.where(excluded[y, x], 0., ink[y, x])
    votes = np.where(samples >= threshold, np.minimum(samples, 40.)/40, 0)
    score = votes.mean(axis=-1) - .002*abs(offsets[:, None]) - .002*abs(drift)
    k,j = np.unravel_index(score.argmax(), score.shape)
    selected = samples[k,j] >= threshold
    support = float(selected.mean())
    result = np.array([a + (offsets[k]-drift[j])*normal, b + (offsets[k]+drift[j])*normal])
    return result, support


def strip_inputs(exchange, base, m, traces, items):
    h, w = base.shape[:2]
    l2 = exchange/'lane2'
    fixed = model.image(l2/'keep_mask.png', True)
    round2 = model.image(exchange/'round2/keep.png', True)
    fixed = cv.bitwise_or(fixed, round2)
    protect = np.zeros((h, w), np.uint8)
    for z in m['zones']:
        if z['kind'] in ('ada', 'arrow'):
            cv.fillPoly(protect, [coords(project(np.linalg.inv(m['photo_to_top']), z['ground']))], 255)
    for kind, color, _, lines, polygons in traces:
        if color != 'blue' and kind != 'direction_arrow':
            continue
        for thick, *points in lines:
            cv.polylines(protect, [np.asarray(points, np.int32).reshape(-1, 2)], False, 255, thick+14)
        for polygon in polygons:
            cv.fillPoly(protect, [np.asarray(polygon, np.int32).reshape(-1,2)], 255)
    # V1 blue paint also exists around parked ADA spaces not traced in RE-021.
    hsv = cv.cvtColor(base, cv.COLOR_BGR2HSV)
    blue = cv.inRange(hsv, (85, 32, 50), (132, 255, 255))
    for x,y,u,v in [(1570,2490,2170,2830), (4060,2145,4365,2330), (2880,2160,3040,2250),
                    (1050,2150,1290,2255)]:
        protect[y:v,x:u] |= dilate(blue[y:v,x:u], 6)
    protect = dilate(protect, 3)
    lot = np.zeros((h, w), np.uint8)
    shape = read_json(exchange/'round2/lane1/lot.json')
    cv.fillPoly(lot, [coords(shape['polygon'])], 255)
    for hole in shape['holes']:
        cv.fillPoly(lot, [coords(hole)], 0)
    # Keep exact native wire appearance, including segments omitted in the fixture map.
    for points in [[(1460,2650),(2298,2901),(2960,3095),(4150,3570),(5279,3857)],
                   [(1460,2672),(2323,2936),(2990,3133),(4150,3628),(5279,3904)]]:
        cv.polylines(fixed, [coords(points)], False, 255, 3)
    occupied = np.zeros((h,w), np.uint8)
    bodies = {}
    for item in items:
        body = model.image(exchange/'round2/lane1'/item['mask'], True)
        if body.shape != (h,w):
            raise ValueError(f'item {item["id"]} mask frame differs')
        contours, _ = cv.findContours(body, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        hull = cv.convexHull(np.concatenate(contours))
        cv.fillConvexPoly(occupied, hull, 255)
        bodies[item['id']] = hull
    return lot, fixed, protect, dilate(occupied, 3), bodies


def correct(m, manual, traces, source_ink, sat_ink, excluded, A):
    H = np.asarray(m['photo_to_top'])
    scale = np.diag([m['frame'][0]/2576, m['frame'][1]/1930, 1])
    _, ref = compare.reference(manual)
    groups = []

    def build(name, entries):
        groups.append(dict(name=name, lines=[dict(state=state, ground=project(H, p).tolist(),
                             original_photo=np.asarray(p).tolist(), role=role, source_support=support,
                             satellite_support=sat, evidence=evidence)
                             for state,p,role,support,sat,evidence in entries]))

    for row in ref['rows']:
        entries = []
        for l in row['lines']:
            p = project(scale,l['ground'])
            original = p
            q, support = paint_fit(p, source_ink, excluded, 13, 9)
            # Check the satellite at the corresponding annotated phase. It is
            # used only for hidden slots; the native ridge wins any disagreement.
            _, sat = paint_fit(project(H,p)/2, sat_ink, np.zeros_like(sat_ink), 5, 4, 2)
            state = l['state']
            evidence = 'drone hand reference'
            if state == 'visible' and support > .12:
                p = q
                evidence = 'drone brightness ridge fitted to hand reference'
            if state == 'hidden' and sat > .20:
                evidence = 'drone row phase with satellite ridge support'
            entries.append((state,p,'stall',support,sat,evidence))
        build(row['name'], entries)

    # Ground-level divider is bracketed by both half-row tips. The satellite
    # confirms a continuous spine; avoid treating the overhead pole as paint.
    build('center-divider', [('visible', np.array([[2511,2890],[2586,2181]]),
                              'divider', None, None, 'satellite continuity; drone row tips')])
    for kind, color, area, paths, _ in traces:
        if kind != 'hatch_zone':
            continue
        entries = []
        for _, *p in paths:
            p = np.asarray(p, float).reshape(-1,2)
            for a,b in zip(p,p[1:]):
                if np.linalg.norm(a-b) < 12:
                    continue
                entries.append(('visible', np.array([a,b]), 'hatch', None, None, f'drone hatch trace ({color})'))
        build(f'hatch-{area}-{len(groups)}', entries)
    old = model.counts(m)
    m.update(mode='satellite-checked-review', rows=groups, baseline_counts=old,
             registration=A, counts=model.counts(dict(rows=groups,zones=m['zones'])))
    return m


def save_model(out):
    exchange = out.parent/'v3/fraser'
    m = read_json(out.parent/'RE-021/lot_model.json')
    traces = read_json(exchange/'lane2/paint_traces.json')['elements']
    base, src = model.image(BASE), model.image(SOURCE)
    items = read_json(exchange/'round3/decisions.json')['items']
    lot, fixed, protect, occupied, _ = strip_inputs(exchange, base, m, traces, items)
    A, receipt = register()
    sat = model.image(out/'mosaic-working.jpg') if (out/'mosaic-working.jpg').is_file() else imagery()
    sat = cv.warpAffine(cv.rotate(sat, cv.ROTATE_90_COUNTERCLOCKWISE), A/2, (1732, 697))
    receipt['tile_origin_xyz'] = [141346,193587,19]
    old = model.draw(sat,m,np.diag([.5,.5,1]),False)
    _, v1_white, _ = ink_features(base)
    _, raw_white, _ = ink_features(src)
    sat_ink = ink_features(sat)[1]
    exclusion = (lot==0)|(fixed!=0)|(protect!=0)|(occupied!=0)
    m = correct(m, out.parent/'RE-021/claude-dec1-endpoints.txt', traces,
                cv.min(raw_white,v1_white), sat_ink, exclusion, receipt)
    top = cv.warpPerspective(base, np.array(m['photo_to_top']), tuple(m['top_size']))
    joined = np.vstack((old, model.draw(sat,m,np.diag([.5,.5,1]),False)))
    for y,label in [(24,'RE-021'),(721,'RE-022 | Imagery: Esri, Maxar, Earthstar Geographics, and the GIS User Community')]:
        cv.putText(joined,label,(12,y),0,.64,(255,255,255),2,cv.LINE_AA)
    write(out/'satellite_overlay.jpg',joined)
    write(out/'photo_overlay.jpg', model.draw(base,m,np.linalg.inv(m['photo_to_top'])))
    write(out/'top_down_overlay.jpg', model.draw(top,m,np.eye(3)))
    model.save(out/'lot_model_sat.json',m)


def stripe_patch(points, width, shape, supersample=1):
    p = np.asarray(points, float)
    x,y = np.maximum(0,np.floor(p.min(axis=0)-width-3)).astype(int)
    u,v = np.minimum(shape[::-1],np.ceil(p.max(axis=0)+width+4)).astype(int)
    if x>=u or y>=v:
        return None
    mask = np.zeros(((v-y)*supersample,(u-x)*supersample),np.uint8)
    a,b = coords((p-[x,y])*supersample + (supersample-1)/2)
    cv.line(mask,tuple(a),tuple(b),255,max(1,round(width*supersample)),cv.LINE_8)
    if supersample>1:
        mask=cv.resize(mask,(u-x,v-y),interpolation=cv.INTER_AREA)
    return np.s_[y:v,x:u],mask


def stripe_collection(m, base, source, hard, occupied):
    gray, white, yellow = ink_features(base)
    _, swhite, syellow = ink_features(source)
    paint = np.zeros(base.shape[:2],np.uint8)
    H = np.asarray(m['photo_to_top'])
    for row in m['rows']:
        lines = []
        for line in row['lines']:
            if line['state'] == 'gap':
                continue
            p = project(np.linalg.inv(H),line['ground'])
            middle = p.mean(axis=0)
            normal = np.diff(p,axis=0)[0][::-1]*[-1,1]
            normal /= np.linalg.norm(normal)
            scale = np.linalg.norm(np.diff(project(H,[middle,middle+normal]),axis=0))/6
            dia = float(np.clip(.90/scale,5,22))
            wide = stripe_patch(p,dia,gray.shape)
            if wide is None:
                continue
            sl, band = wide
            role = line['role']
            warm = ('yellow' in line['evidence'] or role=='divider' or row['name'] in ('center_W','center_E'))
            s = syellow if warm else swhite
            e = yellow if warm else white
            native = (band>0)&(hard[sl]==0)&(occupied[sl]==0)
            ridge = native & (((white[sl]>=9)&(swhite[sl]>=7)) | ((e[sl]>=8)&(s[sl]>=5)))
            color = None
            if ridge.sum() >= 12 and line['state']=='visible':
                light = gray[sl][ridge]
                color = np.median(base[sl][ridge][light>=np.quantile(light,.60)],axis=0)
            # Only erase actual paint-sized bright structures; the remaining
            # tarmac (including dark cracks) is copied through byte for byte.
            bright = cv.morphologyEx(ridge.astype(np.uint8)*255,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
            if role!='hatch' or (ridge.sum() >= 12 and ridge.sum()/max(1,native.sum()) > .14):
                paint[sl] |= dilate(bright,2)&(native.astype(np.uint8)*255)
            elif role=='hatch':
                color = None
            lines.append(dict(points=p, width=max(2.2,min(8.,.27/scale)), color=color,
                              warm=warm, state=line['state'], role=role, ridge=ridge.sum(), row=row['name']))
        for i,l in enumerate(lines):
            if l['color'] is None:
                nearest=min((abs(i-j),j) for j,k in enumerate(lines) if k['color'] is not None)[1] if any(k['color'] is not None for k in lines) else None
                if nearest is not None:
                    l['color'] = lines[nearest]['color'].copy()
        yield lines, paint


def erase_paint(base, mask):
    out = base.copy()
    h,w = mask.shape
    step, pad = 448, 64
    gray = cv.cvtColor(base,cv.COLOR_BGR2GRAY)
    # Protect low-luminance fissures from mask dilation. The original base
    # supplies cracks; LaMa reconstructs only ridges and their shoulders.
    trough = cv.morphologyEx(gray,cv.MORPH_BLACKHAT,np.ones((9,9),np.uint8))
    mask[trough>=14] = 0
    for y in range(0,h,step):
        for x in range(0,w,step):
            u,v = min(x+step,w), min(y+step,h)
            region = mask[y:v,x:u]>0
            if not region.any():
                continue
            a,b,c,d = max(0,x-pad),max(0,y-pad),min(w,u+pad),min(h,v+pad)
            pred = native_lama(base[b:d,a:c],mask[b:d,a:c])
            out[y:v,x:u][region] = np.rint(pred[y-b:v-b,x-a:u-a][region]).clip(0,255).astype(np.uint8)
    return out


TARGETS = {21,26,34,35,36,40,52,53,54,55,56,57,58,62,63,64,65,71,73,74,102,104,105,108}
CROPS = {'center_rows': (2210,2080,2860,2720), 'garbage_truck':(2150,2510,2900,3120),
         'corral':(2910,2130,4100,2480), 'hungry_howies':(1690,2090,2310,2480),
         'savvy_end':(3920,2450,5280,2840), 'ada_sign':(1530,2410,2195,2890)}


def publish(out, base, image):
    for name,(x,y,u,v) in CROPS.items():
        write(out/f'{name}.png',image[y:v,x:u])
    write(out/'clean_slate_full.png',image)
    write(out/'clean_slate_2048.jpg',preview(image))
    write(out/'before_after_2048.jpg',np.hstack((preview(base,1024),preview(image,1024))))


def restore_holds(out):
    """Restore original pixels for visually rejected native regions, all-or-none per object."""
    start = time.monotonic()
    ledger = read_json(out/'removed.json')
    base, image = model.image(BASE), model.image(out/'clean_slate_full.png')
    occupied = np.zeros(base.shape[:2],np.uint8)
    for hold in read_json(out/'native_rollbacks.json'):
        x,y,u,v = hold['box']
        occupied[y:v,x:u] = 255
        for row in ledger['items']:
            if row['id'] in hold['ids']:
                a,b,c,d = row['box']
                if not (x<=a<c<=u and y<=b<d<=v):
                    raise ValueError(f'Rollback must cover the full object #{row["id"]}')
                row.update(status='kept', reason=hold['reason'])
            elif row['status']=='removed':
                a,b,c,d = row['box']
                if max(x,a)<min(u,c) and max(y,b)<min(v,d):
                    raise ValueError(f'Rollback would partially restore object #{row["id"]}')
    image[occupied!=0] = base[occupied!=0]
    ledger['changed_px'] = int(np.any(image!=base,axis=2).sum())
    ledger['rollback_regions'] = read_json(out/'native_rollbacks.json')
    publish(out,base,image)
    ledger['rollback_elapsed_s'] = round(time.monotonic()-start,2)
    model.save(out/'removed.json',ledger)


def fill_objects(bare, masks, exclusion, accepted):
    out = bare.copy()
    remaining = np.zeros(bare.shape[:2],np.uint8)
    combined = remaining.copy()
    for id, (sl, mask) in masks.items():
        (combined if id in accepted else remaining)[sl] |= mask
    n, labels, stats, _ = cv.connectedComponentsWithStats(combined, connectivity=8)
    for label in range(1,n):
        x,y,w,h,_ = stats[label]
        a,b = max(0,x-80), max(0,y-80)
        u,v = min(combined.shape[1],x+w+80),min(combined.shape[0],y+h+80)
        sl = np.s_[b:v,a:u]
        src = out[sl]
        region = (labels[sl] == label).astype(np.uint8)*255
        blocked = (remaining[sl] != 0) | (exclusion[sl] != 0)
        region[blocked] = 0
        if not region.any():
            continue
        pred = native_lama(src, region)
        outside = cv.distanceTransform((region==0).astype(np.uint8),cv.DIST_L2,5)
        gray = cv.cvtColor(src,cv.COLOR_BGR2GRAY)
        grad = cv.morphologyEx(gray,cv.MORPH_GRADIENT,np.ones((5,5),np.uint8))
        valid = (~blocked)&(outside>9)&(grad<16)
        tiles = []
        for iy in range(0,src.shape[0]-24,12):
            for ix in range(0,src.shape[1]-24,12):
                if valid[iy:iy+24,ix:ix+24].all():
                    tiles.append((ix,iy,src[iy:iy+24,ix:ix+24].astype(np.float32)))
        ring = valid & (outside<48)
        if ring.sum() >= 100:
            trend = plane(src,ring,region)
            pred = trend + .45*np.clip(cv.GaussianBlur(pred,(0,0),3)-trend,-14,14)
        if tiles:
            pred += quilt(tiles,region.shape,1.5)
        alpha = np.minimum(cv.distanceTransform(region,cv.DIST_L2,5)/4,1)[...,None]
        src[:] = np.rint(src*(1-alpha)+pred*alpha).clip(0,255).astype(np.uint8)
    return out, combined, remaining


def candidate_masks(base, exchange, items, bodies):
    m = read_json(exchange/'round3/geometry.json')
    H = np.array(m['image_to_ground'])
    step = (np.array(m['sun']['shadow_unit_vector']) * m['sun']['shadow_length_per_unit_height'] *
            m['ground_px_per_camera_height']/96.)
    result = {}
    for item in items:
        id = item['id']
        p = bodies[id][:,0,:]
        center = np.array([(p[:,0].min()+p[:,0].max())/2,p[:,1].max()])
        heights = {'person':5.7, 'garbage truck': 11, 'van':8}
        height = heights.get(item['source_class'],5.5)
        delta = project(np.linalg.inv(H), project(H,[center])+step*height)[0]-center
        x,y = np.maximum(0,p.min(axis=0)-130)
        u,v = np.minimum(base.shape[:2][::-1],p.max(axis=0)+131)
        sl = np.s_[y:v,x:u]
        hull = (p-[x,y]).astype(np.int32)
        region = np.zeros((v-y,u-x),np.uint8)
        cv.fillConvexPoly(region,hull,255)
        if id in TARGETS:
            expanded = dilate(region,8)
            # Union the RE-019 height-shifted sweep and the existing reviewed
            # body/shadow envelope. Add connected dark edge support only.
            for f in np.linspace(.25,1,4):
                moved = np.zeros_like(region)
                cv.fillConvexPoly(moved,coords(hull+f*delta),255)
                expanded |= moved
            envelope_path = exchange/f'round2/lane1/envelope/item_{id}.png'
            if envelope_path.is_file():
                envelope = model.image(envelope_path,True)[sl]
                expanded |= (envelope>0).astype(np.uint8)*255
            # Extra contact-shadow patches measured in the first native crop.
            supplementary = {65: [(2362,2940),(2422,2879),(2552,2876),(2590,2959),
                                  (2505,2998),(2418,2993)],
                             71: [(2257,2760),(2310,2730),(2431,2755),(2430,2836),
                                  (2370,2849),(2259,2829)]}
            if id in supplementary:
                cv.fillPoly(expanded,[coords(np.array(supplementary[id])-[x,y])],255)
            gray = cv.cvtColor(base[sl],cv.COLOR_BGR2GRAY)
            limit = float(np.median(gray[(dilate(expanded,35)>0)&(expanded==0)])) if (expanded==0).any() else 0
            for _ in range(3):
                expanded |= dilate(expanded,3)&((gray < limit-15).astype(np.uint8)*255)
            region = dilate(expanded,4)
        else:
            region = dilate(region,4)
        result[id] = (sl,region)
    return result


def render(out, rejected):
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    pin = out.parent/'RE-021/lot_model.json'
    hashes = {str(p):model.sha(p) for p in (BASE,SOURCE,pin)}
    exchange = out.parent/'v3/fraser'
    reviews = read_json(exchange/'round3/decisions.json')
    items = reviews['items']
    if reviews['base_sha256'] != hashes[str(BASE)]:
        raise ValueError('decision masks refer to a different V1 base')
    m = read_json(out/'lot_model_sat.json')
    if m['source_sha256'] != hashes[str(SOURCE)]:
        raise ValueError('lot model refers to a different drone source')
    base,src = model.image(BASE), model.image(SOURCE)
    traces = read_json(exchange/'lane2/paint_traces.json')['elements']
    lot,fixed,protect,occupied,bodies = strip_inputs(exchange,base,m,traces,items)
    hard = fixed | protect | cv.bitwise_not(lot)
    lines = []
    for group,paint in stripe_collection(m,base,src,hard,occupied):
        lines += group
    del src
    bare = erase_paint(base,paint)
    candidates = candidate_masks(base,exchange,items,bodies)
    allowed = TARGETS.difference(rejected)
    for id in list(allowed):
        sl, mask = candidates[id]
        body = np.zeros_like(mask)
        cv.fillConvexPoly(body,bodies[id]-[sl[1].start,sl[0].start],255)
        p = np.count_nonzero((protect[sl]!=0)&(body!=0))/np.count_nonzero(body)
        outside = np.count_nonzero((lot[sl]==0)&(body!=0))/np.count_nonzero(body)
        if p > .012 or outside > .015:
            allowed.remove(id)
            rejected[id] = 'body overlaps protected paint or exits the verified lot'
    outim,fill,kept = fill_objects(bare,candidates,hard,allowed)
    draw_mask = np.zeros_like(paint)
    for l in lines:
        if l['color'] is None:
            continue
        sl,a = stripe_patch(l['points'],l['width'],paint.shape,4)
        permit = (hard[sl]==0)&(kept[sl]==0)
        a[~permit] = 0
        if l['state']=='hidden':
            a[fill[sl]==0]=0
        if l['role']=='hatch' or (l['ridge'] < 12 and l['role']!='divider'):
            a[(fill[sl]==0)&(paint[sl]==0)] = 0
        target = outim[sl].astype(np.float32)
        grain = target-cv.GaussianBlur(target,(0,0),1.4)
        alpha = a[...,None]*(.95/255)
        target[:] = target*(1-alpha)+(l['color']+.60*np.clip(grain,-12,12))*alpha
        outim[sl] = np.rint(target).clip(0,255).astype(np.uint8)
        draw_mask[sl] |= a
    outim[hard!=0] = base[hard!=0]
    difference = np.any(outim!=base,axis=2)
    if np.any(difference & ((hard!=0)|((fill|paint|draw_mask)==0))):
        raise AssertionError('pixel escaped paint/object authorization')
    publish(out,base,outim)
    if any(model.sha(Path(p))!=v for p,v in hashes.items()):
        raise AssertionError('immutable input bytes changed')
    ledger = []
    for item in items:
        id = item['id']
        ledger.append(dict(id=id, object=item['source_class'], status='removed' if id in allowed else 'kept',
                           reason=('center-lot tidy or reviewed nuisance target' if id in allowed else
                                   rejected.get(id,item['reason'])), box=item['input_box_xyxy']))
    model.save(out/'removed.json',dict(items=ledger, elapsed_s=round(time.monotonic()-start,2),
               changed_px=int(difference.sum()), protect_px=int(np.count_nonzero(hard)), input_hashes=hashes,
               paint_mask_px=int(np.count_nonzero(paint)), object_mask_px=int(np.count_nonzero(fill)),
               redraw_px=int(np.count_nonzero(draw_mask)), painted_line_count=sum(l['color'] is not None for l in lines)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('stage', choices=['reference', 'inspect', 'model', 'render', 'restore-holds'])
    args = parser.parse_args()
    cv.setNumThreads(3)
    if args.stage == 'reference':
        write(args.out/'mosaic-working.jpg', imagery())
    elif args.stage=='inspect':
        m = read_json(args.out.parent/'RE-021/lot_model.json')
        mosaic = model.image(args.out/'mosaic-working.jpg')
        write(args.out/'sat-grid.jpg', grid(cv.rotate(mosaic, cv.ROTATE_90_COUNTERCLOCKWISE), 50))
        top = cv.warpPerspective(model.image(BASE), np.array(m['photo_to_top']), tuple(m['top_size']))
        write(args.out/'top-grid.jpg', grid(cv.resize(top, None, fx=.5, fy=.5), 50))
        write(args.out/'base-grid.jpg', grid(cv.resize(model.image(BASE), None, fx=.25, fy=.25), 50))
        A, _ = register()
        sat = cv.warpAffine(cv.rotate(mosaic, cv.ROTATE_90_COUNTERCLOCKWISE), A/2, (1732, 697))
        write(args.out/'reg-grid.jpg', grid(sat, 50))
    elif args.stage=='model':
        save_model(args.out)
    elif args.stage=='restore-holds':
        restore_holds(args.out)
    else:
        review = args.out/'visual_holds.json'
        render(args.out,{int(k):v for k,v in read_json(review).items()} if review.is_file() else {})


if __name__ == '__main__':
    main()
