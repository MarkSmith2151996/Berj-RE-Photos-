"""Equal-evidence metrics, private diagnostic JPGs, and grade-compatible blind cards."""
from dataclasses import replace
import re

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from shapely import LineString, Polygon, STRtree, box, get_parts, intersects_xy, make_valid, unary_union

from ..champion.coverage import Audit, raster, region_grid
from ..droneagent.compare import draw
from ..grade.ballot import put, take
from ..grade.evidence import Evidence
from ..grade.geometry import Settings as GradeSettings
from ..grade.pictures import caption, crop, jpg, overlay, triptych
from ..natural.ground import Frame, Ground
from .align import hold_summary
from .io import read_lines
from .merge import direction_match, samples


INK = {'both':'#47ff73','drone-only':'#ff9b38','aerial-only':'#40ebff'}


def edges(poly):
    return np.vstack([p.exterior.coords for p in get_parts(poly) if p.geom_type=='Polygon' and not p.is_empty])


def clip(lines, region):
    result = []
    for m in lines:
        line = LineString(m['pts'])
        if region.covers(line):
            result.append(m)
        elif region.intersects(line):
            result.extend(dict(m,pts=np.asarray(part.coords)) for part in get_parts(region.intersection(line))
                          if part.geom_type=='LineString' and part.length>0)
    return result


def duplicate_locations(lines, s):
    strokes = read_lines(dict(marks=lines),'audit')
    geom = [LineString(m.pts) for m in strokes]
    tree = STRtree(geom)
    pp = [samples(m,s) for m in strokes]
    kd = [cKDTree(p) for p,_ in pp]
    for i,j in zip(*tree.query(geom,predicate='dwithin',distance=s.same_ft)):
        if i>=j or strokes[i].kind!=strokes[j].kind:
            continue
        a,t = pp[i]; _,u = pp[j]
        d,k = kd[j].query(a)
        cov = (d<s.same_ft)&direction_match(t,u[k],s)
        b,v = pp[j]
        dist, ind = kd[i].query(b)
        other = (dist<s.same_ft)&direction_match(v,t[ind],s)
        short = cov if geom[i].length<=geom[j].length else other
        if short.mean()>=s.aerial_overlap and len(short[short])*s.sample_ft>=s.min_fill_ft:
            yield strokes[i].id, strokes[j].id, np.vstack([a[cov],b[other]])


def scopes_for(a,ground,photo,layers):
    sectors = {str(k):Polygon(v) for k,v in take(a.sectors).items()} if a.sectors else {}
    if a.frame:
        x,y,u,v = a.frame
        total = Polygon(ground.to_ground([[x,y],[u,y],[u,v],[x,v]]))
    elif layers is not None:
        contours,_ = cv.findContours(layers[1].astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        polygons = [make_valid(Polygon(ground.to_ground(c[:,0,:]))) for c in contours if len(c)>=3]
        total = unary_union([p for v in polygons for p in get_parts(v) if p.geom_type=='Polygon' and p.area>0])
    elif sectors:
        total = unary_union(list(sectors.values()))
    else:
        total = None
    return total,sectors


def tagged(strokes):
    return [dict(m,review_color=INK[m['tag']]) for m in strokes]


def picture(photo,ground,points,alternatives,titles,path,pad):
    image, origin = crop(photo,ground,points,pad)
    panels = [caption(overlay(image,ground,lines,origin,1),title) for lines,title in zip(alternatives,titles)]
    height = max(p.shape[0] for p in panels)
    panels = [cv.copyMakeBorder(p,height-p.shape[0],0,0,0,cv.BORDER_CONSTANT,value=(30,25,25)) for p in panels]
    jpg(path,np.hstack(panels))


def select_held(rows,region):
    if region is None:
        return rows
    out = []
    for ident,p,a,b in rows:
        ok = intersects_xy(region,p[:,0],p[:,1])
        out.append((ident,p[ok],a[ok],b[ok]))
    return out


def audit(a,ground,photo,total,sectors,layers,s,held,prior,final,cfg):
    # The independent strip detector upsamples internally and keeps multiple float32
    # response planes. Bound its native canvas before that allocation, using the same
    # source scale and camera for both drawings. The output grid remains metric.
    h,w = photo.shape[:2]
    factor = min(1.,np.sqrt(s.audit_photo_max_pixels/(w*h)))
    if factor < 1:
        size = tuple(max(1,int(d*factor)) for d in (w,h))
        sx,sy = np.asarray(size)/[w,h]
        proj = Ground(np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]]) @ ground.h)
        reduced = cv.resize(photo,size,interpolation=cv.INTER_AREA)
        scaled = tuple(cv.resize(p.astype(np.uint8),size,interpolation=cv.INTER_NEAREST).astype(p.dtype) for p in layers)
    else:
        size,proj,reduced,scaled = (w,h),ground,photo,layers
    e = Evidence(reduced,proj,total,scaled,cfg)
    if factor < 1:
        # The sharpness denominator describes the original exposure, not the analysis canvas.
        from ..lead.jobs import resolution
        step = max(1,round(1/e.td.res))
        yy,xx = np.mgrid[0:e.td.h:step,0:e.td.w:step]
        xy = e.td.to_ground(np.c_[xx.ravel(),yy.ravel()])
        density = resolution(ground,xy).reshape(xx.shape).astype(np.float32)
        e.sharp = cv.resize(density,(e.td.w,e.td.h),interpolation=cv.INTER_LINEAR)>=cfg.sharp_px_ft
    mon = Audit(e,total)
    lines = [raster(e.td,ms) for ms in (prior,final)]
    miss_and_extra = [mon.masks(ms) for ms in (prior,final)]
    doubles = [list(duplicate_locations(ms,s)) for ms in (prior,final)]
    result = {}
    for name, region in [('total',total),*sectors.items()]:
        scope = mon.scope if name=='total' else region_grid(e.td,region)
        before, after = result[name] = {},{}
        for dst,ridge,(missing,extra),pairs in zip((before,after),lines,miss_and_extra,doubles):
            visible_cells = int((ridge & mon.visible & scope).sum())
            sharp_drawn = int((ridge & mon.visible & e.sharp & scope).sum())
            extras = int((extra & scope).sum())
            pair_ids = [[i,j] for i,j,p in pairs if intersects_xy(region,p[:,0],p[:,1]).any()]
            dst.update(paint_cells=int((mon.paint & scope).sum()),undrawn_cells=int((missing & scope).sum()),
                       visible_drawn_cells=visible_cells, sharp_drawn_cells=sharp_drawn, bare_cells=extras,
                       bare_share=extras/sharp_drawn if sharp_drawn else None,
                       doubled_pairs=len(pair_ids),duplicate_ids=pair_ids)
        result[name] = dict(prior=before,new=after, held_out=hold_summary(select_held(held,None if name=='total' else region),s))
    put(a.out/'metrics.json',dict(metric_cell_ft=e.td.res,paint_band_ft=cfg.paint_band_ft,
                                  detector_photo_wh=list(size),native_photo_wh=[w,h],scopes=result))
    if a.pictures:
        new_missing = miss_and_extra[1][0] & ~miss_and_extra[0][0]
        new_extra = miss_and_extra[1][1] & ~miss_and_extra[0][1]
        extent = round(24/e.td.res)
        for name,mask in [('missed-paint',new_missing),('bare-pavement',new_extra)]:
            tiles = [(int(mask[y:y+extent,x:x+extent].sum()),x,y)
                     for y in range(0,e.td.h,extent) for x in range(0,e.td.w,extent)]
            if tiles and max(tiles)[0]:
                _,x,y = max(tiles)
                lo,hi = e.td.to_ground([[x,y],[x+extent,y+extent]])
                window = box(*lo,*hi)
                picture(photo,ground,edges(window),[[],clip(prior,window),clip(final,window)],
                        ['Photo','Prior','New'],a.pictures/f'issue-{name}.jpg',cfg.crop_pad_px)


def review(a,ground,photo,s,layers,result,trimmed,log,held):
    cfg = GradeSettings(max_card_px=3700,panel_scale=1.)
    final = [dict(m,pts=np.asarray(m['ground_ft'])) for m in result]
    prior = [dict(id=m.id,pts=m.pts,kind=m.kind) for m in read_lines(take(a.prior),'prior')] if a.prior else []
    total,sectors = scopes_for(a,ground,photo,layers)
    pad = cfg.crop_pad_px
    if a.pictures:
        a.pictures.mkdir(parents=True,exist_ok=True)
        vectors = [(m['id'],ground.to_photo(m['pts']),INK[m['tag']]) for m in final]
        overview = draw(photo,vectors,2)
        if a.frame:
            x,y,u,v = a.frame
            overview = overview[y:v,x:u]
        jpg(a.pictures/'whole.jpg',caption(overview,'Both: green | Drone only: orange | Aerial fill: cyan'))
        if final:
            p = np.vstack([m['pts'] for m in final]); lo,hi = p.min(axis=0),p.max(axis=0)
            res = max((hi-lo).max()/2300,.05)
            frame = Frame(lo-res*12,res,np.ceil((hi-lo)/res).astype(int)+25)
            shape = np.full((frame.h,frame.w,3),21,np.uint8)
            jpg(a.pictures/'skeleton.jpg',draw(shape,[(m['id'],frame.to_px(m['pts']),INK[m['tag']]) for m in final],1))
        for group, entry in log.items():
            if not entry['moved'] or not entry['zone']:
                continue
            sel = [dict(pts=m.pts) for m in trimmed if m.group==group]
            if not sel:
                continue
            p = np.vstack([m['pts'] for m in sel]); lo,hi = p.min(axis=0),p.max(axis=0)
            region = box(*(lo-s.same_ft),*(hi+s.same_ft))
            safe = re.sub(r'[^A-Za-z0-9._-]','_',group)
            picture(photo,ground,p,[[],sel,tagged(clip(final,region))],
                    ['Photo',f'Snapped | {group}','Final'],a.pictures/f'zone-{safe}.jpg',pad)
    if a.cards:
        (a.cards/'cards').mkdir(parents=True,exist_ok=True)
    plan = []
    for ident, region in sectors.items():
        first,second = clip(prior,region),clip(final,region)
        p = edges(region)
        if a.pictures:
            picture(photo,ground,p,[[],first,second],['Photo','Prior','New'],a.pictures/f'sector-{ident}.jpg',pad)
        if a.cards:
            if not first and not second:
                continue
            for labels, panels in [('AB',[first,second]),('BA',[second,first])]:
                jpg(a.cards/'cards'/f'{ident}-{labels}.jpg',triptych(photo,ground,panels,cfg))
            plan.append(dict(id=ident,A=dict(paint=dict(paint_fraction=None)),B=dict(paint=dict(paint_fraction=None))))
    if a.cards:
        from dataclasses import asdict
        ballot_cfg = replace(cfg,swap_count=len(plan),batch_size=4,workers=2,max_sessions=2*((len(plan)+3)//4))
        put(a.cards/'plan.json',dict(pairs=plan, key={'A':'prior','B':'new'},settings=asdict(ballot_cfg)))
    if a.prior and total is not None and layers is not None:
        audit(a,ground,photo,total,sectors,layers,s,held,prior,final,cfg)
