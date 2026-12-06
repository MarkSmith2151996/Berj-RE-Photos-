"""Review-only export and reproducible before/after experiments."""
from collections import Counter
import json
from time import monotonic

import cv2 as cv
import numpy as np

from .calibration import candidate, horizon, remap
from .fit import fit_rows, project, register, stats
from .vehicles import contacts, vehicle_check
from .zones import fit_zones


COLORS={'green':(65,240,55),'blue':(255,150,45),'end':(255,224,165),'red':(65,65,250)}


def clean(obj):
    if isinstance(obj,np.ndarray): return obj.tolist()
    if isinstance(obj,np.generic): return obj.item()
    if isinstance(obj,dict): return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)): return [clean(x) for x in obj]
    return obj


def summary(fit,ev):
    return dict(rows=dict(Counter(r['status'] for r in fit.values())),lines=dict(Counter(s for r in fit.values() for s in r['states'])),
                own_measured=sum(len(r['measured']) for r in fit.values() if r['status']=='green'),
                **{k:stats([e for r in ev.values() for e in r[k]]) for k in ('hidden','end_trend','end_base')})


def finish(args,photo,body,rows,zones,cal,h,x,score,ridge,combo,valid,neg,frame,base,zt0,ev0,baseline,t):
    height=(cal.get('height_m') or 30)/.3048
    guard_map=lambda fit:summary(fit[0],fit[2]); fits={}; starts={}; payload={}
    for start in ('metadata','joint'):
        xx,ch,params=candidate(rows,cal,h,x,ridge,neg,frame,start,photo.shape)
        ri,va,ne=remap(ridge,valid,neg,frame,h,ch)
        fit=fit_rows(rows,zones,ri,va,ne,frame,xx,False,True,height)
        fits[start]=fit; starts[start]=dict(guard_map(fit),camera=params,registration=xx.tolist())
        payload[start]=(xx,ch,ri,va,ne)
        print(start,starts[start],flush=True)
    win=max(('joint','metadata'),key=lambda k:starts[k]['own_measured']); other='metadata' if win=='joint' else 'joint'
    xx,ch,ri,va,ne=payload[win]; fit,zt,ev=fits[win]
    def delta(k):
        q=project(np.linalg.inv(payload[other][1]),fits[other][0][k]['paths']).reshape(-1,2,2)
        q=project(ch,q).reshape(-1,2,2)
        return float(np.median(np.linalg.norm(q-fit[k]['paths'],axis=-1)))
    differences={k:delta(k) for k in fit}
    bmed=baseline['hidden']['median_ft']; cmed=starts[win]['hidden']['median_ft']
    retain_camera=(starts[win]['rows'].get('green',0)>=baseline['rows'].get('green',0)
                   and (bmed is None or (cmed is not None and cmed<=bmed)))
    stage=win if retain_camera else 'locked'
    if not retain_camera:
        xx,ch,ri,va,ne=x,h,ridge,valid,neg
        fit,zt,ev=base,zt0,ev0
    selected_before=summary(fit,ev)
    ends=selected_before['end_base']['median_ft']; trends=selected_before['end_trend']['median_ft']; apply_end=ends is not None and ends<=trends
    if apply_end:
        for r in fit.values():
            if r['status']!='green': continue
            measured=r['measured']
            for i in range(len(r['paths'])):
                if i<measured[0] or i>measured[-1]:
                    r['paths'][i]=r['base'][i]; r['states'][i]='end'
    guarded=summary(fit,ev)
    zfit,stripe_compare=fit_zones(zones,fit,zt,ri,va,frame)
    dusk={}; ds=None
    if combo is not None:
        cr,_,_=remap(combo,valid,neg,frame,h,ch)
        alt,_,alt_ev=fit_rows(rows,zones,cr,va,ne,frame,xx,apply_end,retain_camera,height)
        ds=summary(alt,alt_ev)
        dusk={k:dict(v1=len(r['measured']),combined=len(alt[k]['measured']),delta=len(alt[k]['measured'])-len(r['measured']),
                     status_before=r['status'],status_after=alt[k]['status']) for k,r in fit.items()}
    car,cs=vehicle_check(fit,contacts(body,ch))
    cross=horizon(fit,ch,h,photo.shape[1],args.tree_line)
    # The chosen projection is used for these review coordinates only. Camera input stays untouched.
    inv=np.linalg.inv(ch)
    path=lambda p:dict(ground_ft=np.asarray(p),photo_px=project(inv,p))
    ledger=[]; lines=[]
    for k,r in fit.items():
        ledger.append(dict(row=k,status=r['status'],lines=len(r['paths']),measured=len(r['measured']),scatter_ft=r['scatter_ft'],
                           hidden=stats(ev[k]['hidden']),end_trend=stats(ev[k]['end_trend']),end_base=stats(ev[k]['end_base']),
                           two_start_delta_ft=differences[k],height_offset_ft=r['height_offset_ft'],car=car[k],dusk=dusk.get(k)))
        for i,p in enumerate(r['paths']):
            lines.append(dict(row=k,index=i,status=r['states'][i],measured=i in r['measured'],**path(p)))
    zone_geometry=[dict(id=z['id'],type=z['type'],owner=z['owner'],status=z['status'],outline=path(z['outline']),
                        stripes=[path(p) for p in z.get('paths',[])]) for z in zfit]
    metrics=dict(rebuild_unmodified=baseline,two_start_winner=win,selected_start=stage,starts=starts,before_end_guard=selected_before,
                 end_guard_retained=apply_end,after_end_guard=guarded,stripe_comparison=stripe_compare,
                 final=summary(fit,ev),zones=dict(Counter(z['status'] for z in zfit if z['type']=='striped_zone')),
                 dusk_combined=ds,vehicle_check=cs,horizon=cross,seconds=monotonic()-t)
    write=lambda n,o:(args.out/n).write_text(json.dumps(clean(o),indent=2,allow_nan=False)+'\n')
    write('placement.json',dict(units=dict(ground='feet',photo='pixels'),photo_to_feet=ch,lines=lines,zones=zone_geometry))
    write('row_ledger.json',ledger); write('zone_ledger.json',[{k:v for k,v in z.items() if k not in ('outline','paths')} for z in zfit]); write('experiments.json',metrics)
    overlays(photo,lines,zone_geometry,args.out)
    topdown(photo,ch,zfit,args.out)
    print('final',metrics,flush=True)


def save(out,name,b):
    if not cv.imwrite(str(out/name),b,[cv.IMWRITE_JPEG_QUALITY,92]):
        raise OSError(f'Cannot write {name}')


def overlays(photo,lines,zones,out):
    b=photo.copy(); height,width=b.shape[:2]; s=max(1,width/1800)
    def draw(p,status,width,closed=False):
        points=np.rint(np.clip(p,-100000,100000)).astype('int32')
        cv.polylines(b,[points],closed,COLORS[status],max(1,round(width*s)),cv.LINE_AA)
    for a in lines:
        p=a['photo_px']; state=a['status']
        if state=='red':
            # Marker only: red geometry stays blank.
            u=(p[0]+p[1])*.5; cv.circle(b,tuple(np.rint(u).astype(int)),max(2,round(s)),COLORS[state],-1,cv.LINE_AA)
        else:
            draw(p,state,1.5)
    for z in zones:
        if z['status']=='red':
            if z['type']=='striped_zone':
                center=z['outline']['photo_px'].mean(axis=0)
                cv.putText(b,z['id'],tuple(np.rint(center).astype(int)),cv.FONT_HERSHEY_SIMPLEX,.39*s,COLORS['red'],max(1,round(s)),cv.LINE_AA)
            continue
        draw(z['outline']['photo_px'],z['status'],1.8,z['type']=='striped_zone')
        for p in z['stripes']: draw(p['photo_px'],z['status'],1.)
    # Derived crop vertical extent; horizontal split is normalized and review-only.
    visible=np.concatenate([a['photo_px'] for a in lines]); ymin=int(np.clip(np.percentile(visible[:,1],2)-.07*height,0,height-1))
    ymax=int(np.clip(np.percentile(visible[:,1],99)+.06*height,ymin+1,height))
    crop_ranges={'left':(0,.40),'corrals':(.24,.62),'center':(.34,.74),'right':(.60,1.)}
    save(out,'line_placement_v2_full.jpg',b)
    for key,(lo,hi) in crop_ranges.items():
        save(out,f'line_placement_v2_{key}.jpg',b[ymin:ymax,int(lo*width):int(hi*width)])


def topdown(photo,ch,zones,out):
    striped=[z for z in zones if z['type']=='striped_zone']; tiles=[]
    for z in striped:
        p=z['outline']; lo=p.min(axis=0)-2; hi=p.max(axis=0)+2
        s=min(340/max(1,hi[0]-lo[0]),160/max(1,hi[1]-lo[1])); m=np.array([[s,0,12-s*lo[0]],[0,s,21-s*lo[1]],[0,0,1]])
        top=cv.warpPerspective(photo,m@ch,(364,188)); bottom=top.copy(); color=COLORS[z['status']]
        if z['status']!='red':
            for q in [p,*z['paths']]:
                cv.polylines(bottom,[np.rint(project(m,q)).astype('int32')],len(q)>2,color,2,cv.LINE_AA)
        cv.putText(top,f"{z['id']}  {z['status']}",(10,17),cv.FONT_HERSHEY_SIMPLEX,.49,color,1,cv.LINE_AA)
        tiles.append(np.vstack([top,bottom]))
    if tiles:
        blank=np.zeros_like(tiles[0]); tiles+= [blank]*((-len(tiles))%4)
        save(out,'striped_zones_topdown.jpg',np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
