"""Match independent paint segments, fit group translations, and apply visibility gates."""
from collections import Counter
import hashlib

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from .__main__ import im, masks
from ..autotrace.shape import TopDown
from ..natural.ground import Frame, Ground, apply
from ..replay.place import load, save


def sample(p, step=.15):
    return np.vstack([np.linspace(a,b,max(2,int(np.ceil(np.linalg.norm(b-a)/step))+1))
                      for a,b in zip(p[:-1],p[1:])])


def lookup(mask, points, outside=False):
    h,w = mask.shape
    xy = np.rint(points).astype(int)
    ok = np.all((xy >= 0) & (xy < [w,h]),axis=1)
    x,y = xy.clip([0,0],[w-1,h-1]).T
    return np.where(ok,mask[y,x],outside)


def match(marks, lines):
    cost = np.full((len(marks),len(lines)),1e5); pairs = {}
    for i,m in enumerate(marks):
        p = np.array(m['pts']); a,b = p[[0,-1]]; L = np.linalg.norm(b-a)
        if L < 1.25: continue
        u = (b-a)/L; n = u[::-1]*[-1,1]
        if np.max(np.abs((p-a)@n)) > .45: continue
        for j,d in enumerate(lines):
            q = np.array(d['pts']); sv = q[1]-q[0]; length=np.linalg.norm(sv)
            if length < 1.25 or abs(sv@u) < length*np.cos(np.radians(9)): continue
            if m['color']=='blue' and d['color']!='blue': continue
            order = np.argsort((q-a)@u); q = q[order]; starts, ends = (q-a)@u
            overlap = min(L,ends)-max(0,starts)
            if overlap < max(1.1,.33*L,.5*length): continue
            off = float((q.mean(0)-a)@n)
            if abs(off)>3.2: continue
            along = (q-p[[0,-1]])@u
            near_ends = np.array(d['ends'])[order] & (np.abs(along)<2.4)
            loc = a + ((max(0,starts)+min(L,ends))/2)*u
            normal = np.array([sv[1],-sv[0]])/length
            end_idx = np.flatnonzero(near_ends)
            cost[i,j] = abs(off)+.9*(1-overlap/max(L,length))+.05*abs(starts+ends-L)
            pairs[i,j] = dict(id=m['id'], normal=normal.tolist(), loc=loc.tolist(),
                              ref=q[0].tolist(), ends=[(p[[0,-1]][k].tolist(),q[k].tolist()) for k in end_idx],
                              drone=q.tolist(), score=float(cost[i,j]))
    return [pairs[i,j] for i,j in zip(*linear_sum_assignment(cost)) if (i,j) in pairs]


def fit(matches):
    if len(matches)<2: return np.zeros(2)
    A=[]; b=[]
    for m in matches:
        n=np.array(m['normal']); a=np.array(m['loc']); q=np.array(m['ref'])
        A.append(n); b.append((q-a)@n)
        for p,t in m['ends']:
            A.append(n[::-1]*[-.6,.6]); b.append((np.subtract(t,p))@A[-1])
    A=np.vstack([A,np.eye(2)*.45]); b=np.r_[b,0,0]
    return least_squares(lambda d:A@d-b,[0.,0.],loss='soft_l1',f_scale=.38,bounds=(-3.,3.)).x


def errors(m, shift):
    offsets=[float(abs((np.add(m['loc'],shift)-m['ref'])@m['normal']))]
    offsets.extend(float(np.linalg.norm(np.add(p,shift)-q)) for p,q in m['ends'])
    return offsets


def score(q, dist, td, g, blocked):
    valid=~lookup(blocked,g.to_photo(q),True)
    n=int(valid.sum())
    f=float(np.mean(lookup(dist,td.to_px(q),1e4)[valid] <= .30)) if n else 0.
    return dict(visible_fraction=float(valid.mean()), paint_fraction=f, on_paint=n>=5 and f>=.60)


def additions(job, families, original, am, h_inv, row_marks, g, blocked):
    out=[]; ledger=[]
    # Test this against all original strokes, not just members of the triggering box.
    for i,f in enumerate(families):
        paths=[m for m in f['marks'] if m['drawn'] and m['on_paint']>=.75 and not m.get('box_limit')]
        edges=[LineString(m['pts']) for m in paths if m['kind']!='stripe']
        support=unary_union(edges).buffer(.35)
        for j,ring in enumerate(f['parts']):
            poly=Polygon(ring)
            if not poly.is_valid or poly.area<2: continue
            pts=sample(np.array(ring)); blind=float(lookup(am,apply(h_inv,pts)).mean())
            if blind<.18: continue
            overlap=poly.boundary.intersection(original).length/poly.length
            outline=poly.boundary.intersection(support).length/poly.length
            stripes=[m for m in paths if m['kind']=='stripe' and m['part']==j]
            # Distinct physical stripe offsets, not disconnected pieces of one stripe.
            s=np.array([m['pts'] for m in stripes]); count=0; regular=False
            if len(s)>=3:
                dirs=s[:,1]-s[:,0]; lengths=np.linalg.norm(dirs,axis=1)
                u=dirs[0]/max(lengths[0],1e-9); n=u[::-1]*[-1,1]
                offs=np.sort(s.mean(1)@n); uniq=offs[np.r_[True,np.diff(offs)>.6]]; count=len(uniq)
                if count>=3:
                    gap=np.diff(uniq)
                    regular=bool(np.all(np.abs(dirs@u) >= .995*lengths) and np.max(abs(gap-np.median(gap)))<.2*np.median(gap))
            # Test a non-stripe edge against a nearby row, rather than trusting closure of an artificial box face.
            row_fit=False
            for edge in edges:
                a,b=np.asarray(edge.coords); u=b-a; u/=np.linalg.norm(u)
                for row in row_marks:
                    if row['type'] not in ('stall_line','divider'): continue
                    pp=np.array(row['pts']); v=pp[-1]-pp[0]
                    if abs(v@u)>.985*np.linalg.norm(v) and edge.distance(LineString(pp))<4.: row_fit=True
            available=~lookup(blocked,g.to_photo(pts),True)
            accept=f['F']>=.83 and outline>=.96 and count>=3 and regular and row_fit and overlap<.2 and blind>=.4 and available.mean()>=.85
            rec=dict(group=job['key'], id=f"D-{job['id']}-{i}-{j}", F=f['F'], ground_ring=ring, aerial_blocked=blind,
                     closed_support=outline, stripes=count, evenly_spaced=regular, row_fit=row_fit,
                     existing_overlap=overlap, accepted=bool(accept))
            ledger.append(rec)
            if accept:
                for k,m in enumerate(paths):
                    if m['part']!=j: continue
                    q=np.array(m['pts'])
                    out.append(dict(id=f"{rec['id']}/{k}", group=job['key'], source='drone', color=f['color'],
                                    type=m['kind'], ground_ft=q.tolist(),pts=g.to_photo(q).tolist()))
    return out,ledger


def merge(c, work):
    plan=load(work/'plan.json'); jobs=plan['jobs']; g=Ground.load(c['camera'])
    hi=np.linalg.inv(plan['screenshot_to_ground']); cls,lot,obj,wire,hard=masks(c)
    alpha=lambda a: (a[:,:,-1] if a.ndim==3 else a)>20
    fixed=hard | (cls==10) | alpha(obj)
    blocked=~lot | fixed | (cls==2) | (cls==11) | alpha(wire)
    am=im(c['aerial_blocked'],0)>0 if c.get('aerial_blocked') else np.zeros(im(c['screenshot']).shape[:2],bool)
    out=[]; rows=[]; dropped=[]; candidates=[]; checks=[]; data={}; field=[]
    decisions=load(work/'judge/verdicts.json') if (work/'judge/verdicts.json').exists() else {}
    all_marks=[m for j in jobs for m in j['marks']]
    original=unary_union([LineString(m['pts']) for m in all_marks]).buffer(.6)
    corners=np.array([j['box'] for j in jobs]); low=corners[:,:2].min(0); high=corners[:,2:].max(0)
    res=max(.5,float(max(high-low))/1600)
    frame=Frame(low,res,np.ceil((high-low)/res).astype(int)+1)
    aerial_pixels=cv.warpPerspective(np.where(am,2,1).astype(np.uint8),hi@np.linalg.inv(frame.s),
                                     (frame.w,frame.h),flags=cv.INTER_NEAREST|cv.WARP_INVERSE_MAP)
    drone_pixels=frame.from_photo_img(np.where(blocked,2,1).astype(np.uint8),g,cv.INTER_NEAREST)
    cv.imwrite(str(work/'visibility-aerial.png'),aerial_pixels)
    cv.imwrite(str(work/'visibility-drone.png'),drone_pixels)
    save(work/'visibility-frame.json',dict(frame=frame.meta(),codes={'0':'outside frame','1':'not masked','2':'blocked or non-lot'}))
    for j in jobs:
        path=work/'boxes'/j['id']/'trace.json'; r=load(path)
        pairs=match(j['marks'],r['lines'])
        train=[m for m in pairs if hashlib.sha256(m['id'].encode()).digest()[0]%3!=0]
        test=[m for m in pairs if m not in train]
        d=fit(train); center=np.mean(np.vstack([m['pts'] for m in j['marks']]),axis=0)
        before=[errors(m,[0,0])[0] for m in train]; after=[errors(m,d)[0] for m in train]
        reliable=len(train)>=2 and np.median(after)<.65 and np.median(before)>np.median(after)+.06
        data[j['key']]=(r,pairs,train,test,d,center,reliable)
        if reliable and np.linalg.norm(d)<=1.: field.append((center,d))
    for j in jobs:
        k=j['key']; r,pairs,train,test,d,center,reliable=data[k]; mm=j['marks']
        pfile=work/'boxes'/j['id']/'paint.png'
        td=TopDown(j['box'],r.get('res',.1))
        dist=cv.distanceTransform(255-im(pfile,0),cv.DIST_L2,cv.DIST_MASK_PRECISE)*td.res if pfile.is_file() else np.full((td.h,td.w),1e4,np.float32)
        conflict=any(max(errors(m,[0,0]))>1. for m in pairs)
        decision=decisions.get(j['id'],{}).get('decision')
        nearby=[(np.linalg.norm(center-p),s) for p,s in field if 0<np.linalg.norm(center-p)<32]
        smooth=(sum((1-dst/32)**2*s for dst,s in nearby)/(sum((1-dst/32)**2 for dst,_ in nearby)+.35)) if nearby else np.zeros(2)
        proposed=d.copy()
        accepted=reliable and decision!='keep' and (np.linalg.norm(d)<=1. or decision=='drone')
        d=d if accepted else (np.zeros(2) if decision=='keep' else smooth)
        by_id={m['id']:m for m in pairs}
        for m in mm:
            p=np.array(m['pts']); q=p+d; s=sample(p); t=s+d
            before=score(s,dist,td,g,blocked); after=score(t,dist,td,g,blocked)
            tp=g.to_photo(t); aerial_occ=float(lookup(am,apply(hi,s)).mean())
            # A building intersection makes a line unsafe to assert as a full mark. Thin wires/poles alone are occlusions.
            on_hard=lookup(hard,tp); on_fixed=lookup(fixed,tp)
            remove=bool(on_hard.any() or on_fixed.mean()>=.45)
            if remove:
                reason='building' if on_hard.any() else 'standing fixture'; dropped.append(dict(id=m['id'],group=k,reason=reason))
            same=by_id.get(m['id']); seen=after['on_paint'] and same is not None and errors(same,d)[0]<=.65
            tag='both' if seen and m['source']=='aerial' and aerial_occ<.95 else m['source']
            if aerial_occ>=.95 and not seen: tag='inferred'
            if not remove:
                out.append(dict(m, source=tag, pts=g.to_photo(q).tolist(), ground_ft=q.tolist(),
                                drone_visibility=after['visible_fraction'], aerial_blocked=aerial_occ))
            checks.append(dict(id=m['id'],group=k,before=before,after=after,dropped=remove))
        drone, cand=additions(j,r['families'],original,am,hi,all_marks,g,blocked)
        out+=drone; candidates+=cand
        if drone:
            original=unary_union([original, *(LineString(m['ground_ft']).buffer(.6) for m in drone)])
        rows.append(dict(id=j['id'],group=k,status=r['status'],seconds=r.get('seconds'),lines=len(r['lines']),
                         matches=len(pairs),fit_marks=len(train),held_out_marks=len(test),
                         proposal_ft=proposed.tolist(),shift_ft=d.tolist(), applied_fit=bool(accepted), conflict=conflict,
                         decision=decision, match_detail=[dict(m, held_out=m in test, before_ft=errors(m,[0,0]), after_ft=errors(m,d)) for m in pairs]))
    held=[m for j in rows for m in j['match_detail'] if m['held_out']]
    summary={}
    for side in ('before','after'):
        scoped=[m[side] for m in checks if side=='before' or not m['dropped']]
        comparable=[m[side]['on_paint'] for m in checks if not m['dropped']]
        offsets=[e for m in held for e in m[side+'_ft']]
        ends=[e for m in held for e in m[side+'_ft'][1:]]
        summary[side]=dict(drone_supported=sum(q['on_paint'] for q in scoped), aerial_marks=len(scoped),
                           common_supported=sum(comparable), common_total=len(comparable), held_out_points=len(offsets),
                           held_out_median_p90_ft=np.percentile(offsets,[50,90]).tolist() if offsets else None,
                           held_out_ends=len(ends), endpoint_median_p90_ft=np.percentile(ends,[50,90]).tolist() if ends else None)
    save(work/'placed.json',dict(frame='native drone photo pixels; x right, y down',marks=out))
    save(work/'measurements.json',dict(summary=summary, sources=dict(Counter(m['source'] for m in out)), dropped=dropped,
                                     groups=rows, candidates=candidates, marks=checks))
