"""Metric line fitting. No camera or job-specific state."""
from collections import defaultdict
from itertools import combinations
import cv2 as cv
import numpy as np
from shapely import LineString, Polygon, Point, unary_union, STRtree
from ..merge2.geometry import angle, delta, axes
from ..replay.audit import audit
from .settings import (ALIGN, JOIN_ANGLE, ROW_ANGLE, MATCH, GAP, AGREE, SHARP,
                       MIN_GRID, PITCH_FRACTION)


def parts(geom):
    if geom.geom_type == 'LineString' and geom.length:
        yield np.array(geom.coords)
    elif hasattr(geom,'geoms'):
        for part in geom.geoms:
            yield from parts(part)


def fit(pieces, extent=None):
    p = np.vstack(pieces)
    dx,dy,x,y = cv.fitLine(p.astype('f'),cv.DIST_HUBER,0,.001,.001).ravel().astype(float)
    u = np.array([dx,dy])
    t = ((p if extent is None else extent)-[x,y])@u
    return np.outer([min(t),max(t)],u)+[x,y]


def parallel(a,b,limit=JOIN_ANGLE):
    return abs(delta(angle(a),angle(b)))<np.deg2rad(limit)


def joinable(a,b):
    if not parallel(a,b) or LineString(a).distance(LineString(b))>=GAP:
        return False
    axis = axes(angle(fit([a,b])))[1]
    return np.ptp(np.vstack([a,b])@axis)<ALIGN


def neighbors(ms,dist):
    if not ms: return
    lines = [LineString(m['pts']) for m in ms]
    for i,j in STRtree(lines).query(lines,predicate='dwithin',distance=dist).T:
        if i<j: yield ms[i],ms[j]


def join(ms):
    active = {m['id']:m for m in ms}
    while True:
        removed = set()
        for a,b in neighbors(list(active.values()),GAP):
            if a['id'] in removed or b['id'] in removed: continue
            if a['kind']!=b['kind'] or a['kind'] in ('arrow','symbol','other'): continue
            if joinable(a['pts'],b['pts']):
                a['pts'] = fit([a['pts'],b['pts']])
                a['sources'] += b['sources']
                removed.add(b['id'])
                del active[b['id']]
        if not removed: return list(active.values())


def clean(doc,ms):
    evidence = [m for m in ms if (m['visibility'] in ('clear','partial') or m['paint']['on_paint'])
                and not any(s in (m.get('reason') or '').lower() for s in ('old paint','remnant','superseded'))]
    rows = defaultdict(list)
    for m in evidence:
        if m['kind']=='stall_line': rows[m.get('row')].append(m)
    # Do not compare unrelated unlabelled rows across independent sessions.
    lines = [dict(m,points=m['pts'].tolist(),row=m.get('row') or m.get('sector')) for m in evidence]
    flags = audit(dict(doc,lines=lines))
    rejected = {r['id']:r['flags'] for r in flags['lines'] if r['kind']=='stall_line' and
                {'angle','striped_zone'}.intersection(r['flags'])}
    return join([m for m in evidence if m['id'] not in rejected]), rejected, flags


def trend(index,offset):
    pairs = list(zip(index,offset))
    slopes = [(b-a)/(j-i) for (i,a),(j,b) in combinations(pairs,2) if i!=j]
    pitch = np.median(slopes)
    return pitch,np.median(offset-np.array(index)*pitch)


def rows(aerial,drone):
    """Use the map to number bays, never to regularize an observed line."""
    groups = defaultdict(list)
    for m in aerial:
        if m['kind'] in ('stall_line','divider'): groups[m['kind'],m.get('row')].append(m)
    hits = defaultdict(list)
    for d in drone:
        key = d['kind']
        if key not in ('stall_line','divider'): continue
        choices = []
        for (kind,row),ms in groups.items():
            if key!=kind: continue
            for m in ms:
                a,b=m['pts'],d['pts']
                if m['resolution']<AGREE or not parallel(a,b,ROW_ANGLE): continue
                err = LineString(a).distance(Point(b.mean(0)))
                if err<max(MATCH,PITCH_FRACTION*LineString(a).length/2) and err<GAP+MATCH:
                    choices.append((err,m['id']))
        if choices: hits[min(choices)[1]].append(d)
    for (kind,row),ms in groups.items():
        for m in ms:
            ds=hits.get(m['id'])
            if ds:
                m['fit']=fit([d['pts'] for d in ds],m['pts'])
                m['sources']+=sum((d['sources'] for d in ds),[])
        anchors=[m for m in ms if 'fit' in m]
        if kind!='stall_line' or len(anchors)<2: continue
        ref=angle(anchors[0]['fit'])
        u,n=axes(ref+np.median([delta(angle(m['fit']),ref) for m in anchors]))
        coords=np.array([m['pts'].mean(0)@n for m in ms])
        gaps=np.diff(np.sort(coords))
        if not np.any(gaps>GAP): continue
        ranks=np.rint((coords-min(coords))/np.median(gaps[gaps>GAP]))
        idx=[r for r,m in zip(ranks,ms) if 'fit' in m]
        if len(set(idx))<2: continue
        pitch,phase=trend(idx,np.array([m['fit'].mean(0)@n for m in anchors]))
        for r,m in zip(ranks,ms):
            if 'fit' not in m and m['resolution']>=AGREE:
                m['predicted']=np.outer(m['pts']@u,u)+(phase+pitch*r)*n
    return hits


def grid(poly,strokes):
    """Estimate a lattice from distinct normal offsets, clip even missing ranks."""
    if len(strokes)<2: return []
    ref=angle(max(strokes,key=lambda p:LineString(p).length))
    u,n=axes(ref+np.median([delta(angle(p),ref) for p in strokes]))
    offsets=np.sort([p.mean(0)@n for p in strokes])
    unique=np.array([np.median(s) for s in np.split(offsets,np.where(np.diff(offsets)>ALIGN*2)[0]+1)])
    if len(unique)<2: return []
    gaps=np.diff(unique)
    base=np.median(gaps[gaps<=np.median(gaps)])
    ranks=np.r_[0,np.cumsum(np.maximum(1,np.rint(gaps/base)))]
    pitch,phase=trend(ranks,unique)
    v=np.array(poly.exterior.coords)
    low,high=np.min(v@n),np.max(v@n)
    span=np.outer([min(v@u)-GAP,max(v@u)+GAP],u)
    out=[]
    for i in range(int(np.ceil((low-phase)/pitch)),int(np.floor((high-phase)/pitch))+1):
        for p in parts(poly.intersection(LineString(span+n*(phase+i*pitch)))):
            out.append((p,int(i),float(pitch)))
    return out


def outline(poly,edges):
    """Replace supporting lines independently, intersect adjacent sides at corners."""
    pts=np.array(poly.exterior.coords)
    sides=[]
    for a,b in zip(pts,pts[1:]):
        side=np.array([a,b])
        matches=[p for p in edges if parallel(side,p,ROW_ANGLE) and LineString(side).distance(Point(p.mean(0)))<MATCH]
        sides.append((fit(matches,side) if matches else side,bool(matches)))
    verts=[]
    for i,(p,seen) in enumerate(sides):
        q=sides[i-1][0]
        mat=np.array([axes(angle(r))[1] for r in (p,q)])
        v=np.linalg.solve(mat,[mat[0]@p[0],mat[1]@q[0]]) if abs(np.linalg.det(mat))>1e-6 else p[0]
        verts.append(v if np.linalg.norm(v-pts[i])<GAP else pts[i])
    candidate=Polygon(verts,poly.interiors)
    return (candidate if candidate.is_valid else poly),[s[1] for s in sides]


def unsupported(m):
    score=m['paint']
    return (m['kind']!='stall_line' and m['resolution']>=SHARP and
            score['eligible_samples']>0 and not score['paint_fraction'])


def merge(aerial,ds,zones):
    hits=rows(aerial,ds)
    used={d['id'] for group in hits.values() for d in group}
    result=[]
    shapes=[]
    drops={}
    def emit(m,p,owner,tag,**extra):
        result.append(dict(dict(m,pts=p,owner=owner,tag=tag),**extra))
    for z in zones:
        poly=z['poly']
        local=[m for m in aerial if m.get('zone')==z['id']]
        near=[m for m in ds if m['id'] not in used and m['kind'] in ('zone_edge','stripe') and
              poly.distance(Point(m['pts'].mean(0)))<MATCH]
        if not near and not local: continue
        edges=[m for m in near if m['kind']=='zone_edge']
        poly,visible=outline(poly,[m['pts'] for m in edges])
        hatch=[m for m in near if m['kind']=='stripe']
        template=[m for m in local if m['kind']=='stripe']
        direct=len(hatch)>=MIN_GRID
        seed=hatch if direct else template
        bars=grid(poly,[m['pts'] for m in seed])
        if not direct and template and all(unsupported(m) for m in template) and not hatch: bars=[]
        if bars:
            for p,i,pitch in bars:
                emit(seed[0],p,'drone' if direct else 'aerial','grid' if direct else 'unconfirmed',
                     zone=z['id'],rank=i,pitch=pitch,sources=[m['id'] for m in hatch+template])
            used.update(m['id'] for m in hatch+template)
        coords=np.array(poly.exterior.coords)
        shapes.append(dict(id=z['id'],kind=z['kind'],group=z.get('group'),polygon=coords.tolist(),striped=bool(bars)))
        borders=[m for m in local if m['kind']=='zone_edge']
        for i,(a,b) in enumerate(zip(coords,coords[1:])):
            p=np.array([a,b])
            close=[m for m in edges+borders if LineString(m['pts']).distance(Point(p.mean(0)))<MATCH and parallel(p,m['pts'],ROW_ANGLE)]
            if not close and not visible[i]: continue
            src=close or edges
            if not visible[i] and all(unsupported(m) for m in src): continue
            emit(src[0],p,'drone' if visible[i] else 'aerial','outline' if visible[i] else 'unconfirmed',zone=z['id'],sources=[m['id'] for m in src])
            used.update(m['id'] for m in close)
    for d in ds:
        if d['id'] not in used: emit(d,d['pts'],'drone','observed')
    for m in aerial:
        if 'fit' in m: emit(m,m['fit'],'drone','both')
    covered=unary_union([LineString(m['pts']).buffer(MATCH) for m in result if m['owner']=='drone'])
    for m in aerial:
        k=m['id']
        if k in used or 'fit' in m: continue
        if unsupported(m):
            drops[k]='sharp, no paint'
            continue
        p=m.get('predicted',m['pts'])
        stretches=list(parts(LineString(p).difference(covered)))
        if not stretches: drops[k]='covered by drone'
        for stretch in stretches:
            tag='unconfirmed' if m['resolution']<AGREE or not m['paint']['on_paint'] else 'fill'
            emit(m,stretch,'aerial',tag)
    return result,shapes,drops
