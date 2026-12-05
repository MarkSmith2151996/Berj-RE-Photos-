"""Outline preset: boundary-following plan, mask geometry, and seam blending."""
from collections import Counter
from itertools import combinations

import cv2 as cv
import numpy as np
from PIL import Image, ImageColor

from .core import Control, Round, Sector

EDGE = {1:'curb', 2:'building edge', 4:'grass'}
SETTLEMENT = {'agree':'#2ce2ff','vote':'#6bff38','redo':'#ffc02b','unresolved':'#fb40d0'}


def edge(mask):
    m = (mask > 0).astype(np.uint8)
    return (m != 0) & (cv.erode(m,cv.getStructuringElement(cv.MORPH_CROSS,(3,3))) == 0)


def distance(features):
    return cv.distanceTransform((~features).astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_PRECISE)


def signed(mask):
    return distance(mask == 0) - distance(mask > 0)


def ease(t):
    t = np.clip(t,0,1)
    return t*t*(3-2*t)


class Outline:
    question = ('Choose the most accurate boundary of the subject parking pavement. Bright lines mark the '
                'candidate boundary, and subtle same-color shading marks included pavement near that boundary. '
                'At buildings, run along the outer roof/parapet including its cap, or visible wall base; '
                'zero gap there. At grass or curbs, run 3 native pixels inside the asphalt at width 5280 '
                '(scaled with width). Include the flush grass-side gutter. Include lot pavement visible '
                'past roof edges and include parked cars, trucks, carts, people, paint, puddles and shadows '
                'on that pavement. Exclude islands, sidewalks, aprons, street and other-property pavement. '
                'Ignore thin poles and wires. A tree crown boundary is acceptable when the canopy obscures '
                'the edge. Do not infer ownership of rear drives. Reject spurious loops and missing pavement.')

    def agree(self, sector, candidates, scale):
        edges = [edge(m) for m in candidates.values()]
        focus = sector.focus
        for (a,b),(u,v) in zip(combinations(edges,2),combinations(candidates.values(),2)):
            for x,y in ((a,b),(b,a)):
                selected = x & focus
                if selected.any() and distance(y)[selected].max() > 3*scale:
                    return False
            opposite = focus & ((u > 0) != (v > 0))
            if opposite.any() and (distance(a)[opposite] > 3*scale).any():
                return False
        return True

    def render(self, source, value, sector, color, scale):
        rgb = np.asarray(ImageColor.getrgb(color),np.float32)
        a = source.copy()
        outline = cv.dilate(edge(value).astype(np.uint8),np.ones((3,3),np.uint8)) > 0
        a[~sector.focus] = (a[~sector.focus]*.83).astype(np.uint8)
        # Light fill gives an orientation cue when a candidate drops an entire island or spur.
        fill = (value > 0) & sector.focus
        a[fill] = (.88*a[fill]+.12*rgb).astype(np.uint8)
        a[outline & sector.focus] = rgb
        return Image.fromarray(a)


def plan(contours, shape, targets=()):
    """Plan along source-relative contour arcs; named ROIs own dense/branching topology."""
    h,w = shape
    s = w/5280
    targets = list(targets)
    sectors, lengths = [], {label:Counter() for label,_ in targets}
    # Shapes use local crops so a full frame never needs one array per sector.
    def sector_for_arc(p, typ, ds):
        pad = max(5,round(152*s))
        x,y = np.maximum(np.floor(p.min(0)).astype(int)-pad,0)
        r,b = np.minimum(np.ceil(p.max(0)).astype(int)+pad+1,(w,h))
        seed = np.zeros((b-y,r-x),np.uint8)
        local = np.round(p-[x,y]).astype(np.int32)
        if len(p) == 1:
            seed[local[0,1],local[0,0]] = 1
        else:
            cv.polylines(seed,[local],False,1,1)
        d = distance(seed != 0)
        counts = Counter()
        for t, weight in zip(typ,ds):
            counts[EDGE.get(t,'other')] += float(weight)
        return Sector(f'S{len(sectors):03d}', (int(x),int(y),int(r),int(b)), counts.most_common(1)[0][0],
                      d<=84*s, ease((125*s-d)/(65*s)),dict(counts))

    for c in contours:
        p,typ = c['ps'],c['typ']
        ds = np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1)
        owner = np.zeros(len(p),int)
        for i,(label,(x,y,r,b)) in enumerate(targets,1):
            ids = (p[:,0]>=x)&(p[:,0]<r)&(p[:,1]>=y)&(p[:,1]<b)
            owner[ids] = i
        cuts = [0,*(np.flatnonzero(np.diff(owner))+1),len(p)]
        for a,b in zip(cuts,cuts[1:]):
            if owner[a]:
                for t, weight in zip(typ[a:b],ds[a:b]):
                    lengths[targets[owner[a]-1][0]][EDGE.get(t,'other')] += float(weight)
                continue
            # Use arc length, so diagonals get matching physical support.
            arc = np.cumsum(ds[a:b]); count = max(1,int(np.ceil(arc[-1]/max(1,360*s))))
            parts = np.split(np.arange(a,b),np.searchsorted(arc,np.linspace(0,arc[-1],count+1)[1:-1])+1)
            for ids in parts:
                if len(ids):
                    sectors.append(sector_for_arc(p[ids],typ[ids],ds[ids]))
    named = []
    for label,(x,y,r,b) in targets:
        pad = round(64*s)
        l,t,rr,bb = max(0,x-pad),max(0,y-pad),min(w,r+pad),min(h,b+pad)
        yy,xx = np.ogrid[t:bb,l:rr]
        d = np.hypot(np.maximum(0,np.maximum(x-xx,xx-r+1)),np.maximum(0,np.maximum(y-yy,yy-b+1)))
        counts = lengths[label] or Counter({'other':0})
        named.append(Sector(label,(l,t,rr,bb),counts.most_common(1)[0][0],d==0,
                           ease(1-d/max(1,pad)),dict(counts),True))
    return named+sectors


def controls(sectors, masks, scale, baseline, *, edge_types=('building edge',)):
    """Plant a displacement normal to a strongly straight typed arc."""
    picked = []
    for sec in sectors:
        if sec.force or max(sec.lengths.get(t,0) for t in edge_types) < 130*scale:
            continue
        opts = {k:m[sec.region] for k,m in masks.items()}
        m = opts[baseline]
        yy,xx = np.where(edge(m) & sec.focus)
        if len(xx) < 80*scale:
            continue
        points = np.c_[xx,yy].astype(float)
        _,sig,vec = np.linalg.svd(points-points.mean(0),full_matrices=False)
        if sig[1] > .11*sig[0]:
            continue
        off = vec[1]*18*scale
        shifted = cv.warpAffine(m,np.float32([[1,0,off[0]],[0,1,off[1]]]),m.shape[::-1],
                                flags=cv.INTER_NEAREST,borderMode=cv.BORDER_REPLICATE)
        control_sec = Sector(f'C{len(picked)}', sec.box, sec.edge_type, sec.focus, sec.weight)
        picked.append((sig[1]/sig[0],Control(Round(control_sec,{'reference':m,'shift':shifted}),'shift','reference')))
    if not picked and edge_types == ('building edge',):
        return controls(sectors,masks,scale,baseline,edge_types=('curb','grass'))
    return [control for _,control in sorted(picked,key=lambda x:x[0])[:3]]


def stitch(sectors, selected, rows, baseline):
    """Feather signed distances through overlapping support. Keep untouched baseline exact."""
    total, weight = (np.zeros(baseline.shape,np.float32) for _ in range(2))
    attribution = np.zeros(baseline.shape,np.uint8)
    influence = np.zeros_like(weight)
    by_id = {r['id']:r for r in rows}
    names = list(SETTLEMENT)
    s = baseline.shape[1]/5280
    clip = max(2,round(120*s))
    for sec in sectors:
        r = sec.region
        local_base, candidate = baseline[r],selected[sec.id]
        ww = sec.weight * (4 if sec.force else 1)
        win = ww > influence[r]
        attribution[r][win] = names.index(by_id[sec.id]['settlement'])+1
        influence[r][win] = ww[win]
        weight[r] += ww
        if not np.array_equal(local_base,candidate):
            total[r] += ww*(np.clip(signed(candidate),-clip,clip)-np.clip(signed(local_base),-clip,clip))
    active = total != 0
    result = baseline.copy()
    if active.any():
        field = np.clip(signed(baseline),-clip,clip)
        result[active] = (field[active]+total[active]/np.maximum(1,weight[active])>0)*255
    return result, attribution
