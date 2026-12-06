"""Construct and audit connected row geometry in feet; resolve occlusion in the native frame."""
from collections import Counter
from copy import deepcopy

import cv2 as cv
import numpy as np
from shapely import make_valid, union_all
from shapely.geometry import LineString, Point, Polygon
from scipy.optimize import linprog

from .chat import edges, frame, intersect, replace_edges
from .fable import statuses, unit

EPS = 1e-5


def parts(g, kind):
    if g.is_empty:
        return []
    if g.geom_type == kind:
        return [g]
    return [p for a in getattr(g, 'geoms', ()) for p in parts(a, kind)]


def mask_polygon(mask):
    rings, h = cv.findContours(mask.astype('uint8'), cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    if h is None:
        return Polygon()
    shell, holes = {}, {}
    for ring, (_, _, _, parent), i in zip(rings, h[0], range(len(rings))):
        if len(ring) >= 3:
            (holes.setdefault(parent, []) if parent >= 0 else shell.setdefault(i, [])).append(ring[:, 0])
    return union_all([make_valid(Polygon(v[0], holes.get(i, []))) for i, v in shell.items()])


def gnd(model, xf, p):
    return model.px_to_ground(np.asarray(p).reshape(-1, 2), *xf[3:6])


def norm(v):
    return v/max(np.linalg.norm(v), EPS)


def segs(path):
    return [np.r_[a,b] for a,b in zip(path[:-1], path[1:])]


def pxline(coords):
    return LineString(np.asarray(coords).reshape(-1,2))


def spans(geom):
    return [p.tolist() for q in parts(geom, 'LineString') for p in segs(np.asarray(q.coords))
            if np.linalg.norm(p[:2]-p[2:]) > EPS]


def audit(rows, zones, dividers, allowed, model, x, z, maps, structural=True):
    flags = []
    def flag(rule, item, **detail):
        flags.append(dict(rule=rule, item=item, **detail))
    shapes = {k:Polygon(h['outline_px']) for k,h in zones.items() if h['status'] != 'red' and h['outline_px']}
    for i,(k,p) in enumerate(shapes.items()):
        if p.difference(allowed.buffer(EPS)).area > .01:
            flag('zone_outside', k)
        for j,q in list(shapes.items())[:i]:
            area = p.intersection(q).area
            if area > .01:
                flag('zone_overlap',k,other=j,px2=area)
        for s in zones[k].get('stripes_px', []):
            if pxline(s).difference(p.buffer(EPS)).length > .01:
                flag('stripe_outside_zone',k)
    obstacle = union_all([p.buffer(-EPS) for p in shapes.values()])
    permitted = allowed.buffer(EPS)
    for name, r in rows.items():
        if r['status'] == 'red':
            continue
        xf = frame(x,z,r['pair'])
        sp = r.get('spine_ft')
        template = r.get('template')
        if structural and sp and template:
            a,u = np.asarray(sp)
            rail = template['rail_ft']
            origins = np.asarray(template['origins_ft'])
            for i,(q,xy) in enumerate(zip(r['ground'],r['px'])):
                A,B = np.asarray(q)
                k = r['slot_indices'][i]
                if Point(A).distance(LineString([a-2000*u,a+2000*u])) > EPS:
                    flag('spine_gap',name,line=i)
                if Point(B).distance(LineString(rail)) > EPS:
                    flag('rail_gap',name,line=i)
                if np.linalg.norm(A-origins[k]) > EPS:
                    flag('spacing',name,line=i)
                if rail and not template.get('curved'):
                    if abs(np.linalg.norm(B-A) - template['length_ft']) > EPS:
                        flag('length',name,line=i)
                    if np.linalg.norm(norm(B-A)-template['axis']) > EPS:
                        flag('angle',name,line=i)
                if r['src'][i] == 'paint':
                    off, pk, vis = model.paint_offset(xf,A,B,maps,reach=2.5)
                    # The original measured line identity is more reliable than a nearby new peak.
                    ref = np.asarray(template['reference_ft'][k])
                    distance = max(abs((v-A) @ np.array([-norm(B-A)[1],norm(B-A)[0]])) for v in ref)
                    if distance > .60001 or (off is not None and abs(off)>.60001 and pk>=.18):
                        flag('paint_offset',name,line=i,slot=k,ft=distance,peak_offset_ft=off,visible=vis)
        for i,s in enumerate(r['px']):
            q = pxline(s)
            if q.difference(permitted).length > .01:
                flag('stall_outside',name,line=i)
            if q.intersection(obstacle).length > .01:
                flag('stall_inside_zone',name,line=i)
    for k,d in dividers.items():
        for i,s in enumerate(d['px']):
            q = pxline(s)
            if q.difference(permitted).length > .01:
                flag('divider_outside',k,line=i)
            if q.intersection(obstacle).length > .01:
                flag('divider_inside_zone',k,line=i)
    return flags


def fit_spine(model, xf, rows, marks, maps, curb):
    first = np.asarray(next(iter(rows.values()))['ground'])
    u = norm(first[-1,0]-first[0,0]) if len(first)>1 else norm(np.array([first[0,1,1]-first[0,0,1],first[0,0,0]-first[0,1,0]]))
    endpoints = np.concatenate([r['ground'] for r in rows.values()])[:,0]
    origin = np.median(endpoints,axis=0)
    if marks:
        candidates = [gnd(model,xf,e['px'])[[0,-1]] for e in marks]
        A,B = max(candidates,key=lambda s:np.linalg.norm(s[1]-s[0]))
        direction = norm(B-A)
        if abs(direction@u)>.85:
            o,pk,vis = model.paint_offset(xf,A,B,maps,reach=2.5)
            shift = o if o is not None and pk>=.12 else 0.
            origin = A + shift*np.array([-direction[1],direction[0]])
            return origin,direction,'painted divider' if shift else 'fitted divider',candidates
    if len(rows)==1:
        # Select a nearby straight boundary with positional and directional agreement.
        q = model.g2p(xf, endpoints)
        lo,hi = np.floor(q.min(0)-80).astype(int),np.ceil(q.max(0)+80).astype(int)
        l,t=np.maximum(lo,0); r,b=np.minimum(hi,curb.shape[::-1]); candidates=[]
        if r>l and b>t:
            for c in cv.findContours(curb[t:b,l:r].astype('uint8'),cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
                p=cv.approxPolyDP(c,2,True)[:,0]+[l,t]
                if len(p)<2: continue
                G=gnd(model,xf,p)
                for A,d in edges(G):
                    if np.linalg.norm(d)<8 or abs(norm(d)@u)<.94: continue
                    s=LineString([A,A+d])
                    gap=np.median([s.distance(Point(E)) for E in endpoints])
                    if gap<4: candidates.append((gap,A,norm(d)))
        if candidates:
            _,A,d=min(candidates,key=lambda c:c[0]); return A,d,'curb/building edge',[]
    return origin,u,'shared inner ends' if len(rows)>1 else 'provisional single-row inner ends',[]


def fit_slots(model, x, z, rows, row_name, r, origin, u, maps, curb, ada):
    xf = frame(x,z,r['pair'])
    q=np.asarray(r['ground']); d=norm(np.median(q[:,1]-q[:,0],axis=0))
    length=float(np.median(np.linalg.norm(q[:,1]-q[:,0],axis=1)))
    feet=np.array([p if (a:=intersect(origin,u,p,d)) is None else a for p in q[:,0]])
    t=(feet-origin)@u
    order=np.argsort(t); t=t[order]; ref=q[order]
    source=[r['src'][i] for i in order]
    supported=np.array([s=='paint' for s in source]); k=np.arange(len(t),dtype=float)
    step=float(np.median(np.diff(t))) if len(t)>1 else 0.
    # A known wide slot replaces one interval, without accumulating spacing error.
    wide=[]
    for item in ada:
        if item['row']!=row_name or len(t)<2:
            continue
        center=(np.asarray(item['center_ft'])-origin)@u
        i=int(np.argmin(abs((t[1:]+t[:-1])/2-center)))
        observed=float(t[i+1]-t[i]); target=min((8.,11.),key=lambda w:abs(w-item['survey_width_ft']))
        item.update(slot=i, observed_width_ft=observed, standard_stall_ft=target)
        if abs(observed-target)<=2 and abs(target-step)>.4:
            wide.append((i,target-step)); item['applied']=True
        else:
            item['applied']=False
    base=k*step
    for i,delta in wide: base[i+1:]+=delta
    phase=float(np.median((t-base)[supported] if supported.any() else t-base))
    fitted=phase+base
    # Prefer a clean photo lattice over the survey phase/spacing. A split is only
    # retained with at least three reads on each side and a large coherent change.
    diff=np.abs(t-fitted)*abs(u[0]*d[1]-u[1]*d[0])
    splits=[]; trials=[]
    if supported.sum()>=3 and (diff[supported]>1).any():
        adjusted=t-base+k*step
        slope,offset=np.polyfit(k[supported],adjusted[supported],1)
        trial=fitted + offset-phase + (slope-step)*k
        def loss(v): return float(np.mean(np.minimum(abs(t[supported]-v[supported]),3)))
        if .75*step<=slope<=1.25*step and loss(trial)+.12<loss(fitted):
            fitted=trial; trials.append('photo lattice')
        for cut in range(3,len(t)-2):
            lhs=supported & (k<cut); rhs=supported & (k>=cut)
            if min(lhs.sum(),rhs.sum())<3: continue
            a,b=np.polyfit(k[lhs],adjusted[lhs],1); c,e=np.polyfit(k[rhs],adjusted[rhs],1)
            if min(a,c)<.65*step or max(a,c)>1.35*step: continue
            proposal=base-step*k+np.where(k<cut,a*k+b,c*k+e)
            gap=proposal[cut]-proposal[cut-1]
            if (abs(c-a)>.45 or gap>1.3*step) and gap>.45*step and loss(proposal)+.35<loss(fitted):
                fitted=proposal; splits=[int(cut)]; trials.append('split and local segment refit')
    if supported.sum()>=2 and not splits:
        # Shift the whole lattice, not individual lines. Minimize the worst
        # residual on the already-identified strokes while bounding any drift.
        index=k-(len(k)-1)/2
        design=np.column_stack([np.ones(supported.sum()),index[supported]])
        residual=(t-fitted)[supported]
        constraint=np.column_stack([np.vstack([design,-design]),-np.ones(2*len(residual))])
        fit=linprog([0,0,1],A_ub=constraint,b_ub=np.r_[residual,-residual],
                    bounds=[(-.75,.75),(-.12,.12),(0,None)],method='highs')
        if fit.success and max(abs(residual))-fit.x[2]>.12:
            fitted+=fit.x[0]+fit.x[1]*index
            trials.append('bounded max-error lattice refit')
    starts=origin+fitted[:,None]*u
    ends=starts+length*d
    curved=False
    # Require multiple independent endpoint observations on an actual curved curb.
    if supported.sum()>=5 and np.ptp(fitted)>30:
        shifts=[]
        for A,B,src in zip(starts,ends,source):
            if src!='paint': shifts.append(np.nan); continue
            _,end=model.ends(xf,A,B,maps)
            shifts.append(end if end is not None and abs(end)<=4 else np.nan)
        read=np.isfinite(shifts)
        if read.sum()>=5:
            qf=np.polyfit(fitted[read]-fitted.mean(),np.asarray(shifts)[read],2)
            delta=np.polyval(qf,fitted-fitted.mean())
            candidate=ends+delta[:,None]*d
            pix=np.rint(model.g2p(xf,candidate)).astype(int)
            near=[]
            for px,py in pix[read]:
                h,w=curb.shape; n=max(2,round(w/880))
                near.append(curb[max(0,py-n):min(h,py+n+1),max(0,px-n):min(w,px+n+1)].any() if 0<=px<w and 0<=py<h else False)
            if np.mean(near)>=.8 and .6<=np.ptp(delta)<=3 and np.median(abs(delta[read]-np.asarray(shifts)[read]))<.5:
                curved=True; ends=candidate
    rail=np.asarray([ends[0]-2000*u,ends[-1]+2000*u]) if not curved else ends
    return np.stack([starts,ends],axis=1),source,dict(axis=d,length_ft=length,spacing_ft=step,origins_ft=starts,
                rail_ft=rail.tolist(),curved=curved,split_slots=splits,refits=trials,reference_ft=ref,wide_slots=wide)


def set_row(r, model, xf, ground, source, indices):
    r.update(ground=np.asarray(ground).reshape(-1,2,2),src=source,slot_indices=list(indices),n=len(indices))
    r['px'] = [model.g2p(xf,p).flatten().tolist() for p in ground]
    r['ft_per_px'] = [scale(model,xf,p) for p in ground]


def scale(model, xf, p):
    a,b=np.asarray(p)
    d=norm(b-a); m=(a+b)/2
    v=model.g2p(xf,[m,m+[-d[1],d[0]]])
    return 1/max(EPS,np.linalg.norm(v[1]-v[0]))


def attach(h, rows, model, xf):
    poly=np.asarray(h['outline_ft']); lines=edges(poly)
    matches=[]
    for rid,r in rows.items():
        if r['pair']!=h['pair'] or r['status']=='red' or not r['n']: continue
        o,u=np.asarray(r['spine_ft']); middle=(poly.mean(0)-o)@u
        line_positions=(r['ground'][:,0]-o)@u
        interior=line_positions.min()+3<middle<line_positions.max()-3
        for i,(a,d) in enumerate(lines):
            if np.linalg.norm(d)<3: continue
            for j,(A,B) in enumerate(r['ground']):
                if not interior and j not in (0,r['n']-1): continue
                v=norm(B-A); n=np.array([-v[1],v[0]])
                gap=abs((a+d/2-A)@n)
                if abs(norm(d)@v)>.985 and gap<3 and abs((a+d/2-A)@v)<np.linalg.norm(B-A)+3:
                    matches.append((gap, rid!=h['row'],i,rid,j,A,v,interior))
    chosen=[]; used=set()
    for gap,_,i,rid,j,A,v,interior in sorted(matches,key=lambda a:a[:5]):
        if i in used or (chosen and (not interior or rid!=chosen[0]['row'] or len(chosen)==2 or j==chosen[0]['line'])): continue
        used.add(i); chosen.append(dict(edge=i,row=rid,line=j,gap_ft=gap)); lines[i]=(A,v)
    if chosen:
        # The short closing edge nearest the inner end belongs on the common spine.
        o,u=np.asarray(rows[chosen[0]['row']]['spine_ft']); n=np.array([-u[1],u[0]])
        close=[(abs((a+d/2-o)@n),i) for i,(a,d) in enumerate(lines) if i not in used and abs(norm(d)@u)>.93]
        if close and min(close)[0]<3.5:
            lines[min(close)[1]]=(o,u)
        q=replace_edges(poly,lines,(.6,1.6))
        if q is not poly:
            h['template_attach']=chosen
            return model.g2p(xf,q)
    h['template_attach']=[]
    return model.g2p(xf,poly)


def zone_stripes(h, model, xf, spacing):
    poly=Polygon(h['outline_ft']); pts=np.asarray(h['outline_ft']); s=h.get('stripes') if h['stripes_ok'] else None
    if not s:
        ang=h.get('fallback_angle_deg',45)
        s=dict(angle=ang,spacing=spacing,phase=float((pts@unit(ang+90)).min()+spacing/2))
    d=unit(s['angle']); n=unit(s['angle']+90); q=pts@n
    extent=pts@d; lo,hi=float(extent.min()-1),float(extent.max()+1)
    lines=[]
    for k in range(int(np.ceil((q.min()-s['phase'])/s['spacing'])),int(np.floor((q.max()-s['phase'])/s['spacing']))+1):
        c=n*(s['phase']+k*s['spacing']); l=LineString([c+d*lo,c+d*hi]); lines.extend(spans(l.intersection(poly)))
    h['stripes_px']=[model.g2p(xf,np.asarray(p).reshape(2,2)).flatten().tolist() for p in lines]
    h['stripe_pattern']=s


def ada_evidence(model,x,z,rs,photo,keep):
    result=[]
    elems=model.pattern.get('elements',[])
    for e in elems:
        if e['type']!='ada_stall' or e['id'] not in model.zone_rows: continue
        rid=model.zone_rows[e['id']]; r=rs['rows'][rid]; xf=frame(x,z,r['pair'])
        pts=model.moved_ground(x,rs['pairs'][r['pair']]['fit'],model.open_ring(e['feet']))
        rect=cv.minAreaRect(pts.astype('float32'))
        p=model.g2p(xf,pts); inside=np.zeros(keep.shape,'uint8'); cv.fillPoly(inside,[np.rint(p).astype('int32')],255)
        pix=photo[inside>0].astype('float32'); blue=(pix[:,0]-pix[:,2]>18)&(pix[:,0]-pix[:,1]>4)
        nearby=[s['id'] for s in elems if s['type']=='ada_symbol' and Polygon(e['feet']).buffer(4).covers(Point(np.mean(s['feet'],axis=0)))]
        rr=np.rint(p).astype(int); lo=np.maximum(rr.min(0)-12,0); hi=np.minimum(rr.max(0)+13,keep.shape[::-1])
        result.append(dict(id=e['id'],row=rid,center_ft=pts.mean(0),survey_width_ft=float(min(rect[1])),
                 blue_pixels=int(blue.sum()),symbol_ids=nearby,nearby_keep_pixels=int(keep[lo[1]:hi[1],lo[0]:hi[0]].sum()),
                 sign_post_verified=False,outline_px=p.tolist()))
    return result


def build(model, x, z, rs, zs, maps, photo, allowed_mask, curb, keep):
    rows,zones=deepcopy((rs['rows'],zs)); st,groups=statuses(rs,zs); allowed=mask_polygon(allowed_mask)
    div={}; edits=[]; spines={}; ada=ada_evidence(model,x,z,rs,photo,keep)
    for rid,r in rows.items(): r['status']=st[rid]
    for h in zones.values(): h['status']='green' if h['ok'] else 'blue' if groups[h['pair']]!='red' else 'red'
    for i,e in enumerate(rs['elements']):
        if e['kind']=='divider' and groups[e['pair']]!='red':
            div[f"{e['id']}-{i}"]=dict(pair=e['pair'],px=segs(e['px']))
    before=audit(rows,zones,div,allowed,model,x,z,maps,False)
    for group in model.groups:
        rr={n:r for n,r in rows.items() if r['pair']==group}; xf=frame(x,z,group)
        marks=[e for e in rs['elements'] if e['kind']=='divider' and e['pair']==group]
        a,u,reason,painted=fit_spine(model,xf,rr,marks,maps,curb)
        spines[group]=dict(origin_ft=a,axis=u,evidence=reason)
        for rid,r in rr.items():
            r['spine_ft']=[a,u]
            ground,src,t=fit_slots(model,x,z,rows,rid,r,a,u,maps,curb,ada)
            r['template']=t
            set_row(r,model,xf,ground,src,np.arange(len(ground)))
        for name in list(div):
            if div[name]['pair']==group: del div[name]
        if groups[group]!='red':
            for j,p in enumerate(painted):
                ends=a+((p-a)@u)[:,None]*u
                div[f'{group}-{j}']=dict(pair=group,px=[model.g2p(xf,ends).flatten()])
    spacing=float(np.median([h['stripes']['spacing'] for h in zones.values() if h['stripes_ok']])) if any(h['stripes_ok'] for h in zones.values()) else 3.
    if not np.isfinite(spacing) or spacing<=0: spacing=3.
    used=Polygon(); kept={}
    for zid,h in sorted(zones.items(),key=lambda q:(-int(q[1]['ok']),-q[1]['score'],q[0])):
        if h['status']=='red': continue
        xf=frame(x,z,h['pair']); p=make_valid(Polygon(attach(h,rows,model,xf)))
        for prev,shape in kept.items():
            overlap=p.intersection(shape).area
            if overlap>.01: edits.append(dict(item=zid,action='clip zone against stronger zone',winner=prev,overlap_px2=overlap))
        q=max(parts(p.intersection(allowed).difference(used),'Polygon'),key=lambda g:g.area,default=Polygon())
        if q.is_empty or q.area<.2*p.area or q.interiors:
            h['status']='red'; edits.append(dict(item=zid,action='withhold unusable clipped zone')); continue
        if q.area<p.area-.01:
            h['status']='blue'; edits.append(dict(item=zid,action='clip zone',removed_px2=p.area-q.area))
        used=used.union(q); kept[zid]=q
        h['outline_px']=list(q.exterior.coords); h['outline_ft']=gnd(model,xf,h['outline_px'][:-1])
        direction=rows[h['row']]['template']['axis']; h['fallback_angle_deg']=float(np.degrees(np.arctan2(direction[1],direction[0]))+90)
        zone_stripes(h,model,xf,spacing)
        h['ft_per_px']=scale(model,xf,np.asarray(h['outline_ft'])[:2])
    proposed=audit(rows,zones,div,allowed,model,x,z,maps)
    invalid={}
    for f in proposed:
        if f['rule'].startswith('stall_'):
            invalid.setdefault(f['item'],set()).add(f['line'])
            edits.append(dict(item=f['item'],slot=f['line'],action='delete obstructed full stall',rule=f['rule']))
    for rid,ids in invalid.items():
        r=rows[rid]; xf=frame(x,z,r['pair']); ix=[i for i in range(r['n']) if i not in ids]
        set_row(r,model,xf,r['ground'][ix],[r['src'][i] for i in ix],[r['slot_indices'][i] for i in ix])
    for k,d in div.items():
        repaired=[p for s in d['px'] for p in spans(pxline(s).intersection(allowed).difference(used.buffer(-EPS)))]
        if sum(pxline(s).length for s in d['px'])-sum(pxline(s).length for s in repaired)>.01:
            edits.append(dict(item=k,action='trim divider at lot or zone edge'))
        d['px']=repaired; xf=frame(x,z,d['pair']); d['ft_per_px']=[scale(model,xf,gnd(model,xf,s)) for s in repaired]
    after=audit(rows,zones,div,allowed,model,x,z,maps)
    # Held topology is a hard constraint: an attached boundary is not moved
    # independently merely to make a photometric reading pass.
    anchored={}
    for h in zones.values():
        if h['status']!='red':
            for a in h.get('template_attach',[]):
                anchored.setdefault(a['row'],set()).add(a['line'])
    for rid in sorted({f['item'] for f in after if f['rule']=='paint_offset'}):
        r=rows[rid]
        pins=anchored.get(rid,set())
        if len(pins)>1 or r['template']['curved']:
            edits.append(dict(item=rid,action='local re-fit held',reason='two anchored zone edges or curved rail'))
            continue
        xf=frame(x,z,r['pair']); direction=np.asarray(r['spine_ft'][1]); indices=np.asarray(r['slot_indices'])
        template=r['template']; n=len(template['origins_ft']); mid=next(iter(pins)) if pins else (n-1)/2
        count=sum(f['item']==rid for f in after)
        best=(count,0.,None)
        for phase in ([0.] if pins else np.arange(-1.2,1.21,.10)):
            for slope in np.arange(-.32,.321,.04):
                movement=(phase+slope*(indices-mid))[:,None]*direction
                mag=float(np.max(np.linalg.norm(movement,axis=1)))
                if mag<.001 or mag>1.3: continue
                q=deepcopy(r)
                q['template']['origins_ft']=np.asarray(template['origins_ft'])+(phase+slope*(np.arange(n)-mid))[:,None]*direction
                q['template']['spacing_ft']+=slope
                set_row(q,model,xf,r['ground']+movement[:,None,:],r['src'],indices)
                flags=[f for f in audit({rid:q},zones,{},allowed,model,x,z,maps) if f['item']==rid]
                if any(f['rule']!='paint_offset' for f in flags): continue
                rank=(len(flags),mag)
                if rank<best[:2]: best=(*rank,q)
        if best[2] is None:
            edits.append(dict(item=rid,action='local re-fit sought',reason='no bounded lattice move reduced the flags without adding a crossing'))
            continue
        rows[rid]=best[2]
        edits.append(dict(item=rid,action='bounded whole-half phase and spacing repair',previous=count,remaining=best[0],max_move_ft=best[1]))
    after=audit(rows,zones,div,allowed,model,x,z,maps)
    totals=lambda fs:dict(Counter(f['rule'] for f in fs))
    return dict(rows=rows,zones=zones,dividers=div,spines=spines,ada=ada,camera=x,relief=z),dict(
        before=before, proposed=proposed, after=after, edits=edits, counts=dict(before=totals(before),proposed=totals(proposed),after=totals(after)))
