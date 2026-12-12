"""Fuse clipped ground-space strokes. Distances are feet; angles are axial."""
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares
from shapely import LineString, Point, Polygon, distance, points
from shapely.ops import substring

from ..place2.merge import sample


def angle(p):
    return np.arctan2(*(p[-1]-p[0])[::-1]) % np.pi


def delta(a, b):
    return (a-b+np.pi/2) % np.pi-np.pi/2


def axes(a):
    return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def usable(ds):
    return [d for d in ds if d['visibility'] in ('partial', 'clear')]


def assign(aerial, drone, pairs):
    """Allow multiple observations of one slot, but only one slot per observation."""
    matches = defaultdict(list)
    hints = {p['agent']:p['aerial'] for p in pairs}
    for d in drone:
        p = np.asarray(d['pts'])
        costs = {}
        for m in aerial:
            if m['kind'] != d['kind']:
                continue
            q = np.asarray(m['pts'])
            target = LineString(q)
            if target.distance(LineString(p)) > 2:
                continue
            if d['kind'] == 'arrow':
                if hints.get(d['id']) == m['id']:
                    costs[m['id']] = 0
                continue
            if len(q)==2 and abs(delta(angle(p),angle(q))) > np.deg2rad(24):
                continue
            r = distance(points(sample(p)),target)
            err = np.median(r)
            if err < 1.85 and np.mean(r<2) >= .55:
                costs[m['id']] = err
        if costs:
            matches[min(costs,key=costs.get)].append(d)
    return matches


def align(ms, hits):
    """Robust point-to-path registration, equal sample count per piece."""
    pairs = [(LineString(m['pts']),np.asarray(d['pts'])) for m in ms for d in usable(hits[m['id']])]
    if len(pairs)<2:
        return None
    center = np.vstack([p for _,p in pairs]).mean(0)
    xy = np.vstack([sample(p)[np.linspace(0,len(sample(p))-1,9).astype(int)] for _,p in pairs])
    targets = np.repeat([l for l,_ in pairs],9)

    def residual(v):
        back = (xy-center-v[:2]) @ axes(-v[2])+center
        return np.r_[distance(points(back),targets),v[:2]*.25,v[2]*8]

    lim = np.array([2.,2.,np.deg2rad(4)])
    v = least_squares(residual,np.zeros(3),bounds=(-lim,lim),loss='soft_l1',f_scale=.18).x
    for m in ms:
        m['pts'] = (m['pts']-center) @ axes(v[2])+center+v[:2]
    return dict(shift_ft=v[:2].tolist(),rotation_deg=np.degrees(v[2]),origin_ft=center.tolist(),pieces=len(pairs))


def fit_row(ms, hits):
    """One direction vote per separator, then Theil-Sen pitch over aerial indices."""
    ref = np.median([angle(m['pts']) for m in ms])
    ms.sort(key=lambda m: m['pts'].mean(0) @ axes(ref)[1])
    votes,obs = [],{}
    for i,m in enumerate(ms):
        parts = [np.array(d['pts']) for d in usable(hits[m['id']])]
        if not parts:
            continue
        obs[i] = parts
        # Prefer long baselines across occlusions to short, noisy stub angles.
        ends = np.vstack([p[[0,-1]] for p in parts])
        spans = [(np.linalg.norm(b-a),delta(angle([a,b]),ref)) for a,b in combinations(ends,2)]
        longest = max(spans)[0]
        votes.append(np.median([v for l,v in spans if l>=longest*.55]))
    if len(obs)<2:
        return None
    a = ref+np.median(votes)
    u,n = axes(a)
    offsets = {i:np.median([np.mean(p@n) for p in ps]) for i,ps in obs.items()}
    pitch = np.median([(offsets[j]-offsets[i])/(j-i) for i,j in combinations(obs,2)])
    phase = np.median([x-i*pitch for i,x in offsets.items()])
    shifts,rotations = [],[]
    for i,m in enumerate(ms):
        p = m['pts']
        c = p.mean(0)
        mid = c+n*(phase+i*pitch-c@n)
        half = u*LineString(p).length/2
        q = np.array([mid-half,mid+half])
        if (p[-1]-p[0])@u<0:
            q = q[::-1]
        original = m['original']
        shifts.append(np.linalg.norm(mid-original.mean(0)))
        rotations.append(np.degrees(delta(a,angle(original))))
        m.update(pts=q,owner='drone-row',tag='confirmed' if i in obs else 'unconfirmed')
    return dict(pitch_ft=pitch,phase_ft=phase,angle_deg=np.degrees(a),shift_ft=np.median(shifts),
                max_shift_ft=max(shifts),rotation_deg=np.median(rotations),visible_slots=len(obs))


def splice(p, ds):
    """Replace measured intervals, retaining only uncovered aerial runs."""
    path = LineString(p)
    spans = []
    for d in ds:
        q = np.asarray(d['pts'])
        lo,hi = [path.project(Point(x)) for x in q[[0,-1]]]
        if lo>hi:
            lo,hi,q = hi,lo,q[::-1]
        if hi-lo>.2:
            spans.append((lo,hi,q))
    out,cursor = [],0
    for lo,hi,q in sorted(spans,key=lambda r:r[:2]):
        if hi<=cursor+.1:
            continue
        if lo<cursor:
            q = np.asarray(substring(LineString(q),(cursor-lo)/(hi-lo),1,normalized=True).coords)
        if lo-cursor>1:
            out.extend(substring(path,cursor,lo).coords[:-1])
        out.extend(q)
        cursor = hi
    if path.length-cursor>1 and out:
        out.extend(substring(path,cursor,path.length).coords[1:])
    return np.asarray(out) if out else p


def stripes(ms,hits,free):
    """Fit one comb; preserve separate spans of the same tooth across islands."""
    ds = usable([d for m in ms for d in hits[m['id']]])
    weak = False
    if len(ds)<3:
        # A faint explicit grid may correct an existing pattern, never add a mark.
        grid = [d for d in free if d.get('zones') and d['visibility']=='faint' and
                min(LineString(m['pts']).distance(LineString(d['pts'])) for m in ms)<2]
        if len(grid)<3:
            return None
        ds,weak = grid,True
    a = np.median([angle(np.asarray(d['pts'])) for d in ds])
    u,n = axes(a)
    # Recover skipped teeth between measured bars, not new output strokes.
    if not weak:
        anchors = [LineString(d['pts']) for d in ds]
        ds = ds + [d for d in usable(free) if d['kind']=='stripe' and d not in ds
                   and abs(delta(angle(np.asarray(d['pts'])),a))<.12
                   and min(l.distance(LineString(d['pts'])) for l in anchors)<5.2]
    levels = sorted(np.mean(np.asarray(d['pts'])@n) for d in ds)
    values = np.array([np.median(x) for x in np.split(levels,np.where(np.diff(levels)>.9)[0]+1)])
    if len(values)<3:
        return None
    gaps = np.diff(values)
    pitch = np.median(gaps)
    idx = np.rint((values-values[0])/pitch)
    pitch = np.median([(b-a)/(j-i) for (i,a),(j,b) in combinations(zip(idx,values),2) if j>i])
    phase = np.median(values-idx*pitch)
    occupied = defaultdict(list)
    for m in sorted(ms,key=lambda x:-LineString(x['pts']).length):
        raw = m['pts']
        support = usable(hits[m['id']])
        loc = np.mean(raw@n)
        if support and not weak:
            loc = np.median([np.mean(np.asarray(d['pts'])@n) for d in support])
        # A slot can be shared only by disjoint spans.
        lo,hi = sorted(raw@u)
        target = (loc-phase)/pitch
        k = min((j for j in range(round(target)-len(ms),round(target)+len(ms)+1)
                 if all(hi+.35<l or lo-.35>r for l,r in occupied[j])),key=lambda j:abs(j-target))
        occupied[k].append((lo,hi))
        q = np.outer(raw@u,u)+n*(phase+k*pitch)
        m.update(pts=q,owner='drone-grid',tag='unconfirmed' if weak or not support else 'confirmed')
    return dict(angle_deg=np.degrees(a),pitch_ft=pitch,phase_ft=phase,weak=weak,
                measurements=[d['id'] for d in ds])


def tidy(ms):
    """Close shared corners and seat hatch tips on adjacent borders along their axis."""
    edges = [m for m in ms if m['kind'] in ('zone_edge','stall_line','divider')]
    for a,b in combinations(edges,2):
        for i in (0,-1):
            for j in (0,-1):
                if np.linalg.norm(a['original'][i]-b['original'][j])<.25 and np.linalg.norm(a['pts'][i]-b['pts'][j])<2:
                    fixed,moving,s,t = (a,b,i,j) if a['kind']=='stall_line' or a['tag']=='confirmed' else (b,a,j,i)
                    if moving['kind']!='stall_line':
                        moving['pts'][t] = fixed['pts'][s]
    for m in ms:
        if m['kind']!='stripe':
            continue
        q = m['pts']
        for i in [0,-1]:
            v = q[i]-q[-1-i]
            v /= max(np.linalg.norm(v),1e-6)
            ray = LineString([q[i]-v*min(1.6,LineString(q).length*.4),q[i]+1.6*v])
            pts = [ray.intersection(LineString(e['pts'])) for e in edges]
            near = [np.array(pt.coords[0]) for pt in pts if pt.geom_type=='Point' and not pt.is_empty]
            if near:
                q[i] = min(near,key=lambda x:np.linalg.norm(x-q[i]))


def merge(data: dict, blind_ft: list) -> tuple:
    aerial = [dict(id=m['id'],kind=m['kind'],group=m['group'],color=m['color'],
                   pts=np.array(m['pts']),original=np.array(m['pts']),owner='aerial',tag='unconfirmed')
              for m in data['aerial_strokes']]
    drone = data['agent_strokes']
    blind = Polygon(blind_ft)
    hits = assign(aerial,drone,data['matches'])
    groups = defaultdict(list)
    for m in aerial:
        groups[m['id'] if m['kind']=='arrow' else m['group']].append(m)
    used,log = set(),{}
    for key,ms in groups.items():
        fit = align(ms,hits)
        rec = log[key] = dict(placement=fit or 'aerial-only placement')
        if not fit and ms[0]['kind']!='arrow':
            continue
        stalls = [m for m in ms if m['kind']=='stall_line']
        if len(stalls)>1:
            rec['row'] = fit_row(stalls,hits)
        bars = [m for m in ms if m['kind']=='stripe']
        if bars:
            rec['grid'] = stripes(bars,hits,drone)
            if rec['grid']:
                used.update(rec['grid']['measurements'])
        for m in ms:
            ds = usable(hits[m['id']])
            if not ds:
                continue
            used.update(d['id'] for d in ds)
            if m['kind'] in ('stripe','stall_line'):
                continue
            if m['kind']=='arrow':
                q = np.array(ds[0]['pts'])
            else:
                path = LineString(m['pts'])
                clipped = []
                for d in ds:
                    p = LineString(d['pts'])
                    inside = p.intersection(path.buffer(1.5).union(blind))
                    clipped.extend(dict(d,pts=list(part.coords)) for part in getattr(inside,'geoms',[inside])
                                   if part.geom_type=='LineString' and part.length>.2)
                q = splice(m['pts'],clipped)
            m.update(pts=q,owner='drone',tag='confirmed')
        tidy(ms)
    # Only extend existing zones inside the explicitly mapped aerial occluder.
    matched = {d['id'] for ds in hits.values() for d in ds}
    for d in usable(drone):
        if d['id'] in matched or d['kind'] not in ('stripe','zone_edge'):
            continue
        line = LineString(d['pts']).intersection(blind)
        if line.geom_type!='LineString' or line.length<1:
            continue
        candidates = [m for m in aerial if m['kind']==d['kind'] and m['owner'].startswith('drone')]
        if not candidates:
            continue
        base = min(candidates,key=lambda m:line.distance(LineString(m['pts'])))
        path = LineString(base['pts'])
        if line.intersection(path.buffer(.5)).length>.5*line.length:
            continue
        group = base['group']
        q = np.asarray(line.coords)
        if d['kind']=='stripe':
            grid = log[group].get('grid')
            if not grid or grid['weak'] or abs(delta(angle(q),np.radians(grid['angle_deg'])))>.15:
                continue
            u,n = axes(np.radians(grid['angle_deg']))
            k = (np.mean(q@n)-grid['phase_ft'])/grid['pitch_ft']
            if abs(k-round(k))>.25 or path.distance(line)>grid['pitch_ft']*1.4:
                continue
            line = LineString(np.outer(q@u,u)+n*(grid['phase_ft']+round(k)*grid['pitch_ft'])).intersection(blind)
            if line.length<1:
                continue
            q = np.array(line.coords)
            if abs(np.mean(base['pts']@n)-np.mean(q@n))<.2:
                # Attach the remote end only if the gap is also occluded.
                span = np.vstack([base['pts'],q])
                full = span[np.argsort(span@u)[[0,-1]]]
                if LineString(full).difference(blind.union(path.buffer(.1))).length>.2:
                    continue
                base.update(pts=full,tag='drone-added',evidence=d['id'])
                used.add(d['id'])
                continue
        elif min(np.linalg.norm(x-y) for x in q[[0,-1]] for y in base['pts'][[0,-1]])>1:
            continue
        aerial.append(dict(id='extension:'+d['id'],kind=d['kind'],group=group,color=d['color'],
                           owner='drone-added',tag='drone-added',pts=q,evidence=d['id']))
        used.add(d['id'])
    for m in aerial:
        m.pop('original',None)
        m['measurements'] = [d['id'] for d in hits[m['id']]]
        if m['kind']=='stall_line' and hits[m['id']]:
            # Independent slot intercept at the final row direction, not snapped phase.
            n = axes(angle(m['pts']))[1]
            ds = usable(hits[m['id']]) or hits[m['id']]
            m['error_ft'] = abs(np.mean(m['pts']@n)-np.median([np.mean(np.array(d['pts'])@n) for d in ds]))
        m['pts'] = m['pts'].tolist()
    return aerial,log,[d['id'] for d in drone if d['id'] not in used]
