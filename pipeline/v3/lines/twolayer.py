"""Small-frame parking line agreement and bounded camera correction, in ground feet."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely import LineString, line_interpolate_point, get_coordinates

from .place2.merge import lookup


@dataclass(frozen=True)
class Rules:
    angle_deg: float = 6.
    review_angle_deg: float = 18.
    half_pitch: float = .5
    overlap_share: float = .72
    visible_overlap_share: float = .65
    review_overlap_share: float = .40
    straight_share: float = .96
    pitch_floor_to_stall_depth: float = .23  # Ignore twin strips/fragments when estimating bay pitch.
    distinct_share: float = .55
    min_bare_cells: int = 2
    robust_floor_cells: float = 3.
    neighbour_mad_scale: float = 3.
    fade_pitches: float = 2.5
    warp_max_pitch_share: float = .22
    warp_max_gradient: float = .20
    holdout_share: float = .25
    holdout_seed: int = 913
    score_tie_share: float = .03
    score_tie_cells: float = 1.


def samples(pts, step):
    path = LineString(pts)
    n = max(1, int(np.ceil(path.length / step)))
    return get_coordinates(line_interpolate_point(path, (np.arange(n)+.5)*path.length/n))


def direction(mark):
    a, b = np.asarray(mark['pts'])[[0,-1]]
    d = b-a
    return d/max(np.linalg.norm(d), 1e-12)


def observation(e, xy):
    p = e.td.to_px(np.asarray(xy).reshape(-1,2))
    return lookup(e.visible,p,False) & lookup(e.sharp,p,False), lookup(e.dist['all'], p, np.inf)


def measure_pitch(drone, e, rules):
    """Bay spacing from adjacent, parallel photo strokes, with no aerial/prior input."""
    marks = [m for m in drone if m['kind'] in ('stall_line','stripe') and
             e(samples(m['pts'], e.cfg.sample_ft))['on_paint']]
    gaps = []
    for m in marks:
        p = np.asarray(m['pts']); d = direction(m); n = np.array([-d[1],d[0]])
        nearest = []
        for other in marks:
            if other is m or m['kind'] != other['kind']: continue
            g = geometry(m, other)
            if g is None or g['angle'] > rules.review_angle_deg or g['overlap'] < rules.review_overlap_share:
                continue
            gap = abs((np.asarray(other['pts']).mean(0)-p.mean(0))@n)
            depth = max(LineString(p).length, LineString(other['pts']).length)
            floor = max(e.cfg.metric_cell_ft*rules.robust_floor_cells,
                        depth*rules.pitch_floor_to_stall_depth if m['kind']=='stall_line' else 0.)
            if gap>=floor: nearest.append(gap)
        if nearest: gaps.append(min(nearest))
    return float(np.median(gaps)) if gaps else None


def geometry(a, b):
    p, q = (np.asarray(m['pts']) for m in (a,b))
    u, v = direction(a), direction(b)
    if not np.any(u) or not np.any(v): return None
    d = u + (v if u@v>=0 else -v); d /= np.linalg.norm(d)
    origin = (p[0]+q[0])/2
    x, y = [np.sort((z[[0,-1]]-origin) @ d) for z in (p,q)]
    lo, hi = max(x[0],y[0]), min(x[1],y[1])
    if hi<=lo: return None
    n = np.array([-d[1],d[0]])
    def across(z, t):
        left,right = z[[0,-1]]-origin
        return left + (right-left)*(np.asarray(t)[...,None]-left@d)/((right-left)@d) + origin
    offsets = (across(q,[lo,hi])-across(p,[lo,hi])) @ n
    return dict(angle=float(np.degrees(np.arccos(np.clip(abs(u@v),0,1)))),
                straight=min(np.linalg.norm(z[-1]-z[0])/LineString(z).length for z in (p,q)),
                overlap=(hi-lo)/min(np.diff(x)[0],np.diff(y)[0]), offset=float(abs(offsets).max()),
                lo=lo, hi=hi, across=across, axis=d, origin=origin, normal=n)


def cross_sections(a,b,g,e):
    p, q = (g['across'](np.asarray(m['pts']), np.arange(g['lo'],g['hi'], e.cfg.sample_ft)) for m in (a,b))
    count = max(2, int(np.ceil(g['offset']/e.cfg.metric_cell_ft))+1)
    t = np.linspace(0,1,count)
    v, d = observation(e, p[:,None,:]*(1-t[None,:,None])+q[:,None,:]*t[None,:,None])
    return v.reshape(len(p),count), d.reshape(len(p),count)


def two_strips(a,b,g,e,rules):
    if g['offset'] < rules.min_bare_cells*e.cfg.metric_cell_ft: return False
    vis, dist = cross_sections(a,b,g,e)
    # Require a paint hit near both tracks and a resolved bare run strictly between.
    hits = dist <= e.cfg.metric_cell_ft / 2
    doubles, assessed = 0, 0
    for visible,h,d in zip(vis,hits,dist):
        if not visible.all(): continue
        assessed += 1
        hit = np.flatnonzero(h)
        for left,right in zip(hit,hit[1:]):
            if (abs(left)*g['offset']/(len(h)-1) <= e.cfg.paint_band_ft and
                    (len(h)-1-right)*g['offset']/(len(h)-1) <= e.cfg.paint_band_ft and
                    np.count_nonzero(d[left+1:right]>e.cfg.metric_cell_ft/2) >= rules.min_bare_cells):
                doubles += 1
                break
    return assessed>=e.cfg.min_samples and doubles>=assessed*rules.distinct_share


def pair_marks(drone,aerial,pitch,e,rules):
    """One-to-one assignment, prioritizing eligibility over a merely close dispute."""
    options = {}
    protected = []
    cost = np.full((len(drone),len(aerial)), np.inf)
    if pitch is None: return [], protected
    for i,d in enumerate(drone):
        for j,a in enumerate(aerial):
            g = geometry(d,a)
            if not g or g['straight']<rules.straight_share or g['angle']>rules.review_angle_deg or g['overlap']<rules.review_overlap_share or g['offset']>=pitch*rules.half_pitch:
                continue
            if two_strips(d,a,g,e,rules):
                protected.append([d['id'],a['id']]); continue
            reason = []
            if d['kind'] != a['kind']: reason.append('kind')
            if g['angle'] > rules.angle_deg: reason.append('angle')
            if g['overlap'] < rules.overlap_share: reason.append('overlap')
            pp=samples(a['pts'],e.cfg.sample_ft); along=(pp-g['origin'])@g['axis']
            visible,_=observation(e,pp)
            if visible.any() and np.mean(((along>=g['lo'])&(along<=g['hi']))[visible]) < rules.visible_overlap_share:
                reason.append('exposed aerial length outside overlap')
            dd=samples(d['pts'],e.cfg.sample_ft); v,dist=observation(e,dd)
            if np.count_nonzero(v & (dist<=e.cfg.paint_band_ft))<e.cfg.min_samples: reason.append('drone not confirmed on paint')
            options[i,j] = dict(drone=d,aerial=a,why=reason,offset_ft=g['offset'],angle_deg=g['angle'],overlap=g['overlap'])
            cost[i,j] = (g['offset']/pitch + 1-g['overlap'] + g['angle']/rules.review_angle_deg)
    pairs=[]; used_d=set(); used_a=set()
    for dispute in (False,True):
        viable = {ij for ij,v in options.items() if bool(v['why'])==dispute and ij[0] not in used_d and ij[1] not in used_a}
        if not viable: continue
        miss = (1+len(drone)+len(aerial))*rules.review_angle_deg
        mat = np.full(cost.shape,miss)
        for ij in viable: mat[ij]=cost[ij]
        for i,j in zip(*linear_sum_assignment(mat)):
            if (i,j) in viable:
                pairs.append(options[i,j]); used_d.add(i); used_a.add(j)
    return pairs,protected


def merged(d,a,e):
    """Keep the aerial's along-line span, taking drone position on supported parts."""
    p = np.asarray(a['pts']); q = samples(d['pts'],e.cfg.sample_ft)
    v, dist = observation(e,q)
    keep = v & (dist<=e.cfg.paint_band_ft)
    u = direction(a); n=np.array([-u[1],u[0]]); orig=p[0]
    x,y = (q-orig)@u,(q-orig)@n
    order = np.argsort(x[keep]); xx, yy = x[keep][order],y[keep][order]
    # Do not extrapolate a noisy trace's angle through its hidden tips. Continue in
    # the corrected aerial direction, carrying the closest confirmed lateral offset.
    lo, hi = np.min((p-orig)@u),np.max((p-orig)@u)
    t=np.unique(np.r_[lo,hi,xx[(xx>lo)&(xx<hi)]])
    xy=orig+t[:,None]*u+np.interp(t,xx,yy)[:,None]*n if len(xx) else p
    return dict(a,id=f'{d["id"]} + {a["id"]}',pts=xy.tolist(),tag='both',source='drone+aerial',
                source_ids=[d['id'],a['id']], correction=a.get('correction'), measured_from=q[keep].tolist())


def anchor(pair,e):
    """One normal constraint per whole line, using its exposed paint-backed samples."""
    d,a=pair['drone'],pair['aerial']; u=direction(a); normal=np.array([-u[1],u[0]])
    orig=np.asarray(a['pts'][0]); p=samples(d['pts'],e.cfg.sample_ft)
    v, dist=observation(e,p); x=(p-orig)@u
    use=v & (dist<=e.cfg.paint_band_ft) & (x>=0) & (x<=LineString(a['pts']).length)
    if use.sum()<e.cfg.min_samples: return None
    q=orig+x[use,None]*u
    return dict(id=a['id'], center=q.mean(0).tolist(), normal=normal.tolist(),
                offset=float(np.median((p[use]-q)@normal)), samples=q.tolist())


class Warp:
    """Compact C2 weighted field; zero beyond training neighbourhoods."""
    def __init__(self, anchors, pitch, cell, rules):
        self.radius = pitch*rules.fade_pitches
        self.rejected = []
        pos = np.asarray([a['center'] for a in anchors]).reshape(-1,2)
        n = np.asarray([a['normal'] for a in anchors]).reshape(-1,2)
        value = np.asarray([a['offset'] for a in anchors])
        retained = np.ones(len(pos),bool)
        for i in range(len(pos)):
            dot=n@n[i]; dst=np.linalg.norm(pos-pos[i],axis=1)
            close=(dst>cell)&(dst<self.radius)&(abs(dot)>=np.cos(np.deg2rad(rules.review_angle_deg)))
            if close.sum()<3: continue
            local=value[close]/dot[close]; med=np.median(local)
            spread=max(cell*rules.robust_floor_cells,np.median(abs(local-med))*1.4826*rules.neighbour_mad_scale)
            retained[i]=abs(value[i]-med)<=spread
        self.rejected=[a['id'] for a,ok in zip(anchors,retained) if not ok]
        self.centers=pos[retained]; self.normal=n[retained]
        self.value=np.clip(value[retained],-pitch*rules.warp_max_pitch_share,pitch*rules.warp_max_pitch_share)
        # Blend normal displacement vectors. A unit background weight keeps compact
        # support smooth at its edge. This conservative analytic gradient bound
        # (factor 3 exceeds the compact kernel's maximum slope) limits bending.
        bound=6*np.abs(self.value).sum()/self.radius
        self.scale=min(1.,rules.warp_max_gradient/max(bound,1e-12))

    def __call__(self, points):
        xy=np.asarray(points); r=np.minimum(1,np.linalg.norm(xy[:,None,:]-self.centers,axis=-1)/self.radius)
        k=(1-r)**4*(4*r+1)
        return self.scale*(k@(self.normal*self.value[:,None]))/(1+k.sum(axis=1,keepdims=True))


def corrected(mark, warp, step):
    p=np.asarray(mark['pts']); points=[]
    for a,b in zip(p,p[1:]):
        n=max(1,int(np.ceil(np.linalg.norm(b-a)/step)))
        points.extend(np.linspace(a,b,n,endpoint=False))
    points=np.vstack([points,p[-1]]); delta=warp(points)
    return dict(mark,pts=(points+delta).tolist(), correction=dict(from_ground_ft=points.tolist(),delta_ft=delta.tolist()))


def duplicates(marks,pitch,e,rules):
    if pitch is None: return []
    out=[]
    for a,b in combinations(marks,2):
        if a['kind']!=b['kind'] and 'other' not in (a['kind'],b['kind']): continue
        g=geometry(a,b)
        if (g and g['angle']<=rules.angle_deg and g['straight']>=rules.straight_share and
                g['overlap']>=rules.overlap_share and g['offset']<pitch*rules.half_pitch and not two_strips(a,b,g,e,rules)):
            out.append([a['id'],b['id']])
    return out


def guard(old,new,vote,rules,cell):
    """Require positive evidence and both visual orders; never trade away a good row."""
    if new['visible_ft']<=0: return False,'No resolved visible length in challenger'
    if old['visible_ft']>0:
        if new['paint_share'] < old['paint_share']-rules.score_tie_share: return False,'Lower visible paint share'
        if new['distance_ft'] > old['distance_ft']+cell*rules.score_tie_cells: return False,'Farther from paint'
    if new['doubles']>old['doubles']: return False,'Adds doubled lines'
    if new['uncovered']>old['uncovered']: return False,'More detected paint left uncovered'
    if new['extras']>old['extras']: return False,'More drawing on bare pavement'
    if vote!='challenger': return False,'No challenger win in both blind orders'
    return True,'Won both blind orders and passed numeric non-regression'
