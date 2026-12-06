"""Metric ridge registration and double-row placement, with no rendering."""
import cv2 as cv
import numpy as np
from scipy.optimize import minimize

from ..templates import axis, row_settings


def project(h, points):
    return cv.perspectiveTransform(np.asarray(points, dtype=np.float64).reshape(1,-1,2),h)[0]


def sample(im, m, pts, mode=cv.INTER_LINEAR):
    q=project(m,pts).astype('float32')
    n=len(q); q=np.pad(q,((0,(-n)%128),(0,0))).reshape(-1,128,2)
    return np.concatenate([cv.remap(im,b[...,0],b[...,1],mode).ravel()
                           for b in np.array_split(q,1+len(q)//30000)])[:n].reshape(pts.shape[:-1])


def layout(pattern, graph=None):
    rows, zones = {}, []
    if graph:
        for k, r in graph['rows'].items():
            rail = np.linspace(r['overhead_start_ft'], r['overhead_end_ft'], r['stall_count']+1)
            span = r['depth_ft']*axis(r['overhead_axis_deg']+r['lean_deg'])
            rows[k] = dict(paths=np.stack([rail, rail+span], axis=1), pair=r.get('paired_with'))
    else:
        for r in pattern['rows']:
            p = row_settings(r)
            rail = np.asarray(p['start_ft'])+np.arange(r['stall_count']+1)[:, None]*p['step_ft']*axis(p['heading_deg'])
            span = p['length_ft']*axis(p['heading_deg']+p['stall_angle_deg'])
            rows[r['id']] = dict(paths=np.stack([rail, rail+span], axis=1), pair=r.get('paired_with'))
    for z in (graph['zones'] if graph else pattern.get('elements', [])):
        if z['type']=='hatch_outline' and 'feet' in z:
            p=np.asarray(z['feet'],float)
            d=np.roll(p,-1,axis=0)-p; a=d[np.linalg.norm(d,axis=1).argmax()]
            z=dict(z,type='striped_zone',settings=dict(outline_ft=z['feet'],stripe_angle_deg=float(np.degrees(np.arctan2(a[1],a[0]))+45)))
        elif z['type']=='divider' and 'feet' in z:
            z=dict(z,type='single_line',settings=dict(endpoints_ft=z['feet']))
        if z['type'] == 'striped_zone' and 'settings' in z:
            zones.append(z)
        elif z['type'] == 'single_line' and 'settings' in z:
            zones.append(z)
    return rows, zones


def segpoints(paths, n=17, lo=.08, hi=.92):
    return paths[..., :1, :]+np.linspace(lo,hi,n)[:,None]*np.diff(paths,axis=-2)


def rotate(p, angle):
    c,s = axis(angle)
    return p @ np.array([[c,s],[-s,c]])


def transform(p, x):
    return rotate(p,x[0])*x[1]+x[2:4]


def register(rows, zones, ridge, valid, forbidden, frame, wide):
    paths = [p for r in rows.values() for p in r['paths']]
    for z in zones:
        s=z['settings']
        if z['type']=='single_line':
            paths.append(np.asarray(s['endpoints_ft']))
        else:
            p=np.asarray(s['outline_ft'])
            paths.extend(zip(p,np.roll(p,-1,axis=0)))
    paths = np.asarray(paths)
    anchor = paths.mean(axis=(0,1)); paths -= anchor
    coarse = 1.2
    factor = frame[0,0]*coarse
    size = tuple(np.ceil(np.array(ridge.shape[::-1])/factor).astype(int))
    ink = cv.resize(cv.dilate(ridge, np.ones((7,7),np.uint8)),size,interpolation=cv.INTER_AREA)
    neg = cv.resize(forbidden.astype('float32'), size, interpolation=cv.INTER_AREA)
    margin = int(np.ceil(np.max(np.linalg.norm(paths,axis=-1))*1.10/coarse))+3
    response = cv.copyMakeBorder(ink-15*neg, margin,margin,margin,margin,cv.BORDER_CONSTANT)
    # Each angle and scale searches every translation using cross-correlation.
    def search(angles, scales):
        best = []
        for a in angles:
            for s in scales:
                p = np.rint(rotate(paths,a)*s/coarse).astype('int32')
                lo=p.min(axis=(0,1)); hi=p.max(axis=(0,1))
                t=np.zeros(tuple((hi-lo+1)[::-1]),'uint8')
                for ab in p-lo:
                    cv.line(t,tuple(ab[0]),tuple(ab[1]),1)
                corr=cv.matchTemplate(response,t.astype('float32'),cv.TM_CCORR)/max(1,t.sum())
                _,v,_,pos=cv.minMaxLoc(corr)
                center=(np.asarray(pos)-margin-lo)*coarse-frame[:2,2]/frame[0,0]
                best.append((v,[float(a),float(s),*center]))
        return sorted(best,key=lambda a:a[0],reverse=True)

    coarse_best=search(range(0,360,10) if wide else range(-1,9,2),
                       [.92,1,1.08] if wide else [.95,1,1.05])
    refined=[]
    fine_seen=set()
    for _,x in coarse_best[:4 if wide else 2]:
        if wide:
            a=float(x[0]%360)
            if a%180 in fine_seen:
                continue
            fine_seen.add(a%180)
            for heading in (a,a+180):
                refined += search(np.arange(heading-10,heading+10.1,1),[.92,.95,1,1.05,1.08])[:10]
        else:
            refined += search(np.arange(x[0]-4,x[0]+4.1,2),
                              np.unique(np.clip(np.array([-.04,0,.04])+x[1],.95,1.05)))[:1]
    p=segpoints(paths,23)
    soft=cv.GaussianBlur(ridge,(0,0),2)
    def score(x, im):
        q=transform(p,x)
        return float((sample(im,frame,q)-15*sample(forbidden,frame,q)).mean())
    results=[]
    for _, x in sorted(coarse_best[:2]+refined,key=lambda a:a[0],reverse=True)[:20 if wide else 4]:
        step = [.5,.006,.8,.8]
        simplex=np.vstack([x,np.asarray(x)+np.diag(step)])
        def loss(y):
            return -score(y,soft) if abs(y[1]-1)<=(.0800001 if wide else .0500001) else 100
        sol=minimize(loss,x,method='Nelder-Mead',options=dict(initial_simplex=simplex,maxiter=160)).x
        results.append((score(sol,soft),sol))
    v,x=max(results,key=lambda a:a[0]); x[2:4]-=rotate(anchor,x[0])*x[1]
    return x,v


def groups(rows):
    done=set()
    for k,r in rows.items():
        if k in done:
            continue
        keys=[k]
        if r['pair'] in rows and r['pair'] not in done and r['pair'] != k:
            keys.append(r['pair'])
        done.update(keys)
        yield keys


def normals(paths):
    d=paths[:,1]-paths[:,0]
    return d[:,::-1]*[-1,1]/np.linalg.norm(d,axis=1)[:,None]


def stats(errors):
    x=np.asarray(errors)
    return dict(n=len(x),median_ft=float(np.median(x)) if len(x) else None,
                within_1ft=float(np.mean(x<=1)) if len(x) else None,
                within_half_ft=float(np.mean(x<=.5)) if len(x) else None,
                worst_ft=float(np.max(x)) if len(x) else None)


def assess(paths, ridge, valid, frame):
    """Read per-line paint, demanding contrast and distributed visible support."""
    n=normals(paths)
    offsets=np.linspace(-.6,.6,9)
    p=segpoints(paths,35)
    q=p[:,None]+offsets[None,:,None,None]*n[:,None,None]
    a=sample(ridge,frame,q)
    b=.5*(sample(ridge,frame,q+.50*n[:,None,None])+sample(ridge,frame,q-.50*n[:,None,None]))
    seen=(sample(valid,frame,q,cv.INTER_NEAREST)>.5)
    hit=seen&(a>=12)&(a-b>=4.0)
    scores=(np.minimum(36,np.maximum(0,a-b))*hit).sum(axis=2)/np.maximum(18,seen.sum(axis=2))
    j=(scores-.35*abs(offsets)).argmax(axis=1)
    hits=hit[np.arange(len(p)),j]
    measured=np.array([m.sum()>=8 and np.ptp(np.flatnonzero(m))>=10 for m in hits])
    return offsets[j], measured, hits


def fit_rows(rows,zones,ridge,valid,forbidden,frame,x,end_guard,relief=False,camera_height_ft=100):
    fitted={}; row_tx={}; ev={}
    ink=cv.GaussianBlur(ridge,(0,0),1.15)
    for keys in groups(rows):
        pp=[transform(rows[k]['paths'],x) for k in keys]
        center=np.concatenate(pp).mean(axis=(0,1))
        along=pp[0][-1,0]-pp[0][0,0]; along/=np.linalg.norm(along)
        cross=along[::-1]*[-1,1]
        anchors=[]
        for z in zones:
            if z.get('row') not in keys or z['type']!='striped_zone':
                continue
            zq=transform(np.asarray(z['settings']['outline_ft']),x)
            anchors.extend((a,b) for a,b in zip(zq,np.roll(zq,-1,axis=0)) if np.linalg.norm(a-b)>2)
        row_paths=np.concatenate(pp)
        pts=segpoints(np.concatenate([row_paths,np.asarray(anchors).reshape(-1,2,2)])-center,19)
        def move(p,y):
            return rotate(p,y[0])+center+y[1]*along+y[2]*cross
        def evidence(ys):
            a=np.deg2rad(ys[:,0])[:,None,None]; c=np.cos(a); s=np.sin(a)
            q=np.stack([pts[...,0]*c-pts[...,1]*s,pts[...,0]*s+pts[...,1]*c],axis=-1)
            q+=center+(ys[:,1,None]*along+ys[:,2,None]*cross)[:,None,None]
            if ys.shape[1]==4:
                q*=1+ys[:,3,None,None,None]/camera_height_ft
            obs=sample(ink,frame,q); neg=sample(forbidden,frame,q)
            quality=(np.minimum(obs,36)-14*neg).mean(axis=2)
            quality[:,len(row_paths):]*=.38
            return quality
        def penalty(ys):
            return .012*abs(ys[:,2])+.035*abs(ys[:,1])+.028*abs(ys[:,0])+(.18*abs(ys[:,3]) if ys.shape[1]==4 else 0)
        def scores(ys):
            return evidence(ys).mean(axis=1)-penalty(ys)
        grid=np.stack(np.meshgrid(np.arange(-9,10,3),np.arange(-4,4.1,1),np.arange(-12,12.1,1.25)),axis=-1).reshape(-1,3)
        observed=np.concatenate([evidence(g) for g in np.array_split(grid, max(1,len(grid)//48))])
        values=observed.mean(axis=1)-penalty(grid)
        best=grid[values.argmax()]
        sol=minimize(lambda y:-scores(np.asarray(y)[None])[0],best,method='Nelder-Mead',
                     bounds=[(-9,9),(-4.49,4.49),(-12,12)],options=dict(maxiter=85,initial_simplex=np.vstack([best,best+np.diag([.8,.5,.5])]))).x
        if relief:
            initial=np.r_[sol,0.]
            sol=minimize(lambda y:-scores(np.asarray(y)[None])[0],initial,method='Nelder-Mead',
                         bounds=[(-9,9),(-4.49,4.49),(-12,12),(-1.4,1.4)],
                         options=dict(maxiter=95,initial_simplex=np.vstack([initial,initial+np.diag([.35,.23,.23,.35])]))).x
        scale=1+sol[3]/camera_height_ft if relief else 1.
        records=[]
        for k,p in zip(keys,pp):
            base=move(p-center,sol)*scale
            residual,seen,hits=assess(base,ridge,valid,frame)
            ids=np.flatnonzero(seen)
            if len(ids)>=3:
                coef=np.polyfit(ids,residual[ids],1)
                scatter=float(np.sqrt(np.mean((residual[ids]-np.polyval(coef,ids))**2)))
            else:
                coef=np.array([0.,0.]); scatter=None
            own=len(ids)>=3 and scatter<=.5
            records.append((k,base,residual,ids,coef,scatter,own,hits))
            row_tx[k]=(center,along,cross,sol,scale)
        carried=any(r[6] for r in records)
        origin=0
        for k,base,residual,ids,coef,scatter,own,hits in records:
            status='green' if own else 'blue' if carried else 'red'
            ns=normals(base)
            paths=base.copy(); states=[status]*len(base); errors=[]; edge_old=[]; edge_new=[]
            for i in range(len(base)):
                if not own:
                    continue
                if i in ids:
                    others=ids[ids!=i]
                    # Omit this boundary from the double-row search, then read the remaining ridges.
                    held=origin+i
                    ix=(np.sum(observed,axis=1)-observed[:,held])/max(1,observed.shape[1]-1)-penalty(grid)
                    start=grid[ix.argmax()]
                    mask=np.arange(observed.shape[1])!=held
                    def without(y):
                        a=np.asarray(y)[None]
                        return -(evidence(a)[0,mask].mean()-penalty(a)[0])
                    if relief:
                        start=np.r_[start,0.]
                    bounds=[(-9,9),(-4.49,4.49),(-12,12)]+([(-1.4,1.4)] if relief else [])
                    steps=[.7,.4,.4]+([.3] if relief else [])
                    y=minimize(without,start,method='Nelder-Mead',bounds=bounds,
                               options=dict(maxiter=60,initial_simplex=np.vstack([start,start+np.diag(steps)]))).x
                    held_base=move(row_paths[origin:origin+len(base)]-center,y)
                    if relief: held_base*=1+y[3]/camera_height_ft
                    offset=(held_base.mean(axis=1)-base.mean(axis=1))@ns[i]
                    remain,_,_=assess(held_base[others],ridge,valid,frame)
                    prediction=offset[i]+np.polyval(np.polyfit(others,remain,1),i)
                    if i in (ids[0],ids[-1]):
                        edge_old.append(abs(prediction-residual[i])); edge_new.append(abs(offset[i]-residual[i]))
                    else:
                        errors.append(abs(prediction-residual[i]))
                    paths[i]+=residual[i]*ns[i]
                    # Read ends only if the observed paint comes close to a layout end.
                    t=np.linspace(.08,.92,hits.shape[1])[hits[i]]
                    span=paths[i,1]-paths[i,0]
                    if t[0]<.18: paths[i,0]+=max(0,t[0]-.09)*span
                    if t[-1]>.82: paths[i,1]-=max(0,.91-t[-1])*span
                elif end_guard and not ids[0]<i<ids[-1]:
                    states[i]='end'
                else:
                    paths[i]+=np.polyval(coef,i)*ns[i]
            fitted[k]=dict(status=status,paths=paths,base=base,states=states,measured=ids.tolist(),scatter_ft=scatter,
                           height_offset_ft=float(-sol[3]) if relief else 0.)
            ev[k]=dict(hidden=errors,end_trend=edge_old,end_base=edge_new)
            origin+=len(base)
    def zone_transform(z,p):
        p=transform(p,x)
        if z.get('row') in row_tx:
            c,u,v,a,scale=row_tx[z['row']]; p=(rotate(p-c,a[0])+c+a[1]*u+a[2]*v)*scale
        return p
    return fitted,zone_transform,ev
