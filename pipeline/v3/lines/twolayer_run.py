"""Run one overlay-only two-layer frame from a private JSON manifest."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt
from shapely import LineString, Polygon, get_parts

from .champion.blind import ballots, key
from .champion.coverage import Audit
from .droneagent.compare import image, marks, masks, svg
from .finish.marks import segments
from .grade.ballot import put, take
from .grade.evidence import Evidence
from .grade.geometry import Settings
from .grade.pictures import caption, crop, jpg, overlay, triptych
from .natural.ground import Ground
from .place2.merge import lookup
from .twolayer import (Rules,Warp,anchor,corrected,direction,duplicates,guard,measure_pitch,merged,
                       observation,pair_marks,samples)

INK = {'both':'#48ff70','drone-only':'#ffea35','aerial-only':'#ffea35','disagree':'#ff4545','prior':'#ed44e8'}
MODELS = ('matched','corrected')


def adapt(doc,ground,source):
    if 'lines' in doc:
        seq=marks(doc)
    elif not doc['marks'] or 'ground_ft' in doc['marks'][0] or 'pts' in doc['marks'][0]:
        seq=[dict(m,pts=m.get('ground_ft',m.get('pts')),kind=m.get('type',m.get('kind'))) for m in doc['marks']]
    else:
        seq=[]
        for m in doc['marks']:
            for i,(cls,px,closed) in enumerate(segments(m)):
                if closed and not np.array_equal(px[0],px[-1]): px=np.vstack([px,px[0]])
                kind={'stall':'stall_line','wedge':'zone_edge','mark':m['kind']}.get(cls,cls)
                seq.append(dict(id=f'{m["id"]}:{i}',kind=kind,pts=ground.to_ground(px).tolist(),color=m.get('color')))
    tag=source+'-only' if source in ('drone','aerial') else 'prior'
    return [dict(m,source=source,tag=tag) for m in seq if LineString(m['pts']).length>0]


def clipped(mark,region):
    line=LineString(mark['pts'])
    if not line.intersects(region): return []
    if region.covers(line): return [mark]
    return [dict(mark,id=f'{mark["id"]}@{i}',source_ids=mark.get('source_ids',[mark['id']]),pts=list(map(list,p.coords)))
            for i,p in enumerate(get_parts(line.intersection(region))) if p.geom_type=='LineString' and p.length>0]


class Frame:
    def __init__(self,cfg,cache=None):
        self.g=g=Ground.load(cfg['camera']); self.photo=image(cfg['photo'])
        self.regions={key:Polygon(g.to_ground(px)) for key,px in cfg['scopes_photo_px'].items()}
        if not self.regions or any(not p.is_valid or p.area<=0 for p in self.regions.values()):
            raise ValueError('Review scopes must be nonempty, valid polygons')
        if any(a.intersection(b).area>1e-8 for a,b in combinations(self.regions.values(),2)):
            raise ValueError('Review scopes must not overlap')
        self.bounds=np.vstack([np.asarray(r.exterior.coords) for r in self.regions.values()])
        from shapely import unary_union
        union=unary_union(list(self.regions.values()))
        self.cfg=Settings(max_shift_ft=4.,max_card_px=1650,batch_size=6)
        self.rules=Rules()
        if cache is not None:
            cache=cache/f'evidence-{key([cfg,asdict(self.cfg)])[:16]}.npz'
        if cache is not None and cache.exists():
            from .autotrace.shape import TopDown
            self.e=Evidence.__new__(Evidence); self.e.cfg=self.cfg
            with np.load(cache) as data:
                self.e.td=TopDown(data['bounds'],self.cfg.metric_cell_ft)
                for p in ('visible','sharp','surface','hidden'): setattr(self.e,p,data[p])
                self.e.dist={k:data[k] for k in ('all','blue')}
        else:
            self.e=Evidence(self.photo,g,union,masks(cfg),self.cfg)
            if cache is not None:
                tmp=cache.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,bounds=self.e.td.box,**{p:getattr(self.e,p) for p in ('visible','sharp','surface','hidden')},**self.e.dist)
                tmp.replace(cache)
        self.indices=None
        d=adapt(take(Path(cfg['drone'])),g,'drone')
        seen={m['id'] for m in d}
        if cfg.get('catalog'):
            for t in take(Path(cfg['catalog']))['tries']:
                if t['kind']!='retrace' or t['status']!='accepted': continue
                for m in t['after']:
                    if m['id'] not in seen:
                        seen.add(m['id']); d.append(dict(m,tag='drone-only',source='drone',trace_provenance='accepted retrace'))
        a=adapt(take(Path(cfg['aerial'])),g,'aerial')
        self.d=self.split(d); self.a=self.split(a); self.aerial_all=a
        self.priors={k:self.split(adapt(take(Path(path)),g,k)) for k,path in cfg['prior'].items()}
        self.pitch={k:measure_pitch(d,self.e,self.rules) for k,d in self.d.items()}
        self.audits={k:Audit(self.e,r) for k,r in self.regions.items()}

    def spacing(self,key):
        pitch=self.pitch[key]
        if pitch is None: return None
        strokes=[m for m in self.d[key] if m['kind'] in ('stall_line','stripe')]
        ppf=[]
        for m in strokes:
            pivot=np.asarray(m['pts']).mean(0)
            axis=direction(m); normal=np.array([-axis[1],axis[0]])
            xy=self.g.to_photo([pivot-normal*pitch/2,pivot+normal*pitch/2])
            ppf.append(float(np.linalg.norm(xy[1]-xy[0])/pitch))
        scale=float(np.median(ppf))
        return dict(pitch_ft=pitch,pitch_photo_px=pitch*scale,normal_photo_px_per_ft=scale)

    def split(self,items):
        return {k:[p for m in items for p in clipped(m,r)] for k,r in self.regions.items()}

    def measure(self,key,marks):
        weights=[]; distances=[]
        for m in marks:
            p=samples(m['pts'],self.cfg.sample_ft); valid,d=observation(self.e,p)
            distances.extend(d[valid]); weights.extend([LineString(m['pts']).length/len(p)]*int(valid.sum()))
        dis,w=np.asarray(distances),np.asarray(weights)
        ix=np.argsort(dis); median=float(dis[ix][np.searchsorted(np.cumsum(w[ix]),w.sum()/2)]) if len(w) else None
        missing,extra=self.audits[key].masks(marks)
        dup=duplicates(marks,self.pitch[key],self.e,self.rules)
        return dict(visible_ft=float(w.sum()),paint_share=float(w[dis<=self.cfg.paint_band_ft].sum()/w.sum()) if len(w) else None,
                    distance_ft=median,doubles=len(dup),double_pairs=dup,uncovered=int(missing.sum()),extras=int(extra.sum()))

    def held_result(self,training,held,warp):
        if not held: return dict(lines=[],train_ids=[a['id'] for a in training],rejected=warp.rejected)
        _,ij=distance_transform_edt(self.e.dist['all']>0,return_indices=True)
        ys,xs=ij; e=self.e
        def distance(p):
            xy=e.td.to_px(p); v,d=observation(e,p)
            ne=e.td.to_ground(np.c_[lookup(xs,xy),lookup(ys,xy)])
            px=np.linalg.norm(self.g.to_photo(ne)-self.g.to_photo(p),axis=1)
            return v & (d<e.cfg.max_shift_ft),d,px
        rows=[]
        for a in held:
            p=np.asarray(a['samples']); v,d,pix=distance(p); w,e2,pix2=distance(p+warp(p)); common=v&w
            rows.append(dict(id=a['id'],common_samples=int(common.sum()),
                             before_ft=float(np.median(d[common])) if common.any() else None,
                             after_ft=float(np.median(e2[common])) if common.any() else None,
                             before_px=float(np.median(pix[common])) if common.any() else None,
                             after_px=float(np.median(pix2[common])) if common.any() else None))
        return dict(lines=rows,train_ids=[a['id'] for a in training],rejected=warp.rejected)

    def match(self,aerial):
        rows={}; hairpins={}
        for k in self.regions:
            rows[k],hairpins[k]=pair_marks(self.d[k],aerial[k],self.pitch[k],self.e,self.rules)
        return rows,hairpins

    def correction(self):
        self.pairs, self.hairpins=self.match(self.a)
        aa=[a for pp in self.pairs.values() for p in pp if not p['why'] and (a:=anchor(p,self.e))]
        # Group halves/clips of the same source line before partition, to avoid leakage.
        by_source={}
        for a in aa: by_source.setdefault(a['id'].split('@')[0],[]).append(a)
        names=sorted(by_source); order=np.random.default_rng(self.rules.holdout_seed).permutation(len(names))
        n=min(len(names)-1,max(1,round(len(names)*self.rules.holdout_share))) if len(names)>=2 else 0
        held_ids={names[i] for i in order[:n]}
        train=[a for k in names if k not in held_ids for a in by_source[k]]
        held=[a for k in names if k in held_ids for a in by_source[k]]
        pitch=float(np.median([p for p in self.pitch.values() if p is not None])) if any(self.pitch.values()) else self.cfg.max_shift_ft
        fit=Warp(train,pitch,self.cfg.metric_cell_ft,self.rules)
        self.validation=self.held_result(train,held,fit)
        # Same non-leaking map is evaluated and rendered. No test-line refit.
        self.validation.update(anchors=aa,field_scale=fit.scale,radius_ft=fit.radius)
        from shapely import unary_union
        local=unary_union(list(self.regions.values())).buffer(fit.radius)
        self.fixed=self.split([corrected(p,fit,self.cfg.sample_ft) if train else p
                               for m in self.aerial_all for p in clipped(m,local)])
        self.redone,self.redone_hairpins=self.match(self.fixed)

    def ballot_cards(self,work,items):
        work.mkdir(parents=True,exist_ok=True)
        cfg=replace(self.cfg,panel_scale=2.)
        paths={}
        for ident,(a,b) in items.items():
            path=[work/f'{ident}-{i}.jpg' for i in range(2)]
            for f,seq in zip(path,((a,b),(b,a))):
                if not f.is_file(): jpg(f,triptych(self.photo,self.g,[[dict(pts=m['pts']) for m in s] for s in seq],cfg))
            paths[ident]=path
        return paths

    def color_sample(self,mark):
        p=np.asarray(mark.get('measured_from',[]))
        if p.size==0: return None
        if self.indices is None: self.indices=distance_transform_edt(self.e.dist['all']>0,return_distances=False,return_indices=True)
        xy=self.e.td.to_px(p); iy,ix=self.indices
        g=self.e.td.to_ground(np.c_[lookup(ix,xy),lookup(iy,xy)])
        native=np.rint(self.g.to_photo(g)).astype(int)
        x,y=native.clip([0,0],np.array(self.photo.shape[1::-1])-1).T
        rgb=self.photo[y,x,::-1]
        return np.rint(np.median(rgb,axis=0)).astype(int).tolist()

    def merge_variants(self,votes):
        self.candidates={}; self.conf={}; self.disputes={}
        for mode,air,pairs in zip(MODELS,(self.a,self.fixed),(self.pairs,self.redone)):
            self.candidates[mode]={}; self.conf[mode]={}; self.disputes[mode]={}
            for k,pp in pairs.items():
                used={side:set() for side in ('drone','aerial')}; rows=[]; conf=[]; receipt=[]
                for pair in pp:
                    d,a=(pair[s] for s in used)
                    for s,m in zip(used,(d,a)): used[s].add(m['id'])
                    if not pair['why']:
                        m=merged(d,a,self.e); m['measured_paint_rgb']=self.color_sample(m)
                        rows.append(m); conf.append(m); continue
                    ident=dispute_id(mode,k,pair)
                    vv=votes.get(ident,{})
                    outcome=consensus(vv)
                    conf.extend(dict(m,tag='disagree') for m in (d,a))
                    if outcome in ('champion','challenger'):
                        rows.append(dict(d if outcome=='champion' else a,tag='disagree',source_ids=[d['id'],a['id']]))
                    receipt.append(dict(id=ident,source_ids=[d['id'],a['id']],why=pair['why'],votes=vv,
                                        outcome={'champion':'drone','challenger':'aerial'}.get(outcome,outcome)))
                singles=[m for side,seq in zip(used,(self.d[k],air[k])) for m in seq if m['id'] not in used[side]]
                self.candidates[mode][k]=rows+singles; self.conf[mode][k]=conf+singles; self.disputes[mode][k]=receipt


def dispute_id(mode,key,p):
    from .champion.blind import key as digest
    return 'dispute-'+digest([mode,key,p['drone']['id'],p['aerial']['id']])[:16]


def consensus(votes):
    choices=[votes.get(str(i),{}).get('choice') for i in range(2)]
    if None in choices: return 'unvoted'
    return choices[0] if choices[0]==choices[1] else 'order disagreement'


def compare_rows(frame):
    f=frame; scores={}; ballots={}
    for k in f.regions:
        old={v:rows[k] for v,rows in f.priors.items() if rows[k]}
        views=old|{v:rows[k] for v,rows in f.candidates.items()}
        if not old: views={'empty prior':[]}|views
        scores[k]={v:f.measure(k,ms) for v,ms in views.items()}
        for (v,a),(u,b) in combinations(views.items(),2):
            if v in MODELS or u in MODELS or near(scores[k][v],scores[k][u],f):
                if a or b:
                    if not same_geometry(a,b): ballots[f'{k}:{v}:{u}']=(a,b)
    return scores,ballots


def near(a,b,f):
    return (abs((a['paint_share'] or 0)-(b['paint_share'] or 0))<=f.rules.score_tie_share and a['doubles']==b['doubles']
            and abs((a['distance_ft'] or 0)-(b['distance_ft'] or 0))<=f.cfg.metric_cell_ft*f.rules.score_tie_cells)


def same_geometry(a,b):
    def normalized(group):
        return sorted(min(tuple(map(tuple,m['pts'])),tuple(map(tuple,reversed(m['pts'])))) for m in group)
    return normalized(a)==normalized(b)


def settlement(f,scores,votes):
    rows={}
    for k,sc in scores.items():
        old=sorted((v for v in sc if v not in MODELS),key=lambda v:(sc[v]['visible_ft']>0, sc[v]['paint_share'] or 0,
                              -sc[v]['doubles'], -sc[v]['uncovered'], -(sc[v]['distance_ft'] or 0)),reverse=True)
        best=old[0]; basis='Measured visible paint share, doubles, missed paint and distance'
        for alt in old[1:]:
            if not near(sc[best],sc[alt],f): continue
            direct=votes.get(f'{k}:{best}:{alt}'); swapped=votes.get(f'{k}:{alt}:{best}')
            if (direct and consensus(direct)=='challenger') or (swapped and consensus(swapped)=='champion'):
                best=alt; basis='Close numeric scores; selected in both blind orders'
        choices={}
        for mode in MODELS:
            vv=votes.get(f'{k}:{best}:{mode}',{}); vote=consensus(vv)
            accept,reason=guard(sc[best],sc[mode],vote,f.rules,f.cfg.metric_cell_ft)
            if same_geometry(f.priors.get(best,{}).get(k,[]),f.candidates[mode][k]):
                accept,reason=False,'Identical geometry; retained the prior'
            choices[mode]=dict(winner=mode if accept else best,reason=reason,votes=vv)
        rows[k]=dict(best=best,basis=basis,variants=choices)
    return rows


def publish_frame(f,shared,pictures,scores,rows,row_votes,mode):
    shared.mkdir(parents=True,exist_ok=True); pictures.mkdir(parents=True,exist_ok=True)
    def flatten(group): return [m for items in group.values() for m in items]
    best=[]; final=[]
    for k,r in rows.items():
        old=f.priors.get(r['best'],{}).get(k,[]); best+=old
        winner=r['variants'][mode]['winner'] if mode in MODELS else r['best']
        r['selected']=winner
        final.extend(f.candidates[mode][k] if winner==mode else old)
    raw={k:f.d[k]+f.a[k] for k in f.regions}
    groups=dict(drone=flatten(f.d),aerial=flatten(f.a),raw=flatten(raw),aerial_corrected=flatten(f.fixed),
                confidence=flatten(f.conf['matched']),confidence_corrected=flatten(f.conf['corrected']),
                matched=flatten(f.candidates['matched']),corrected=flatten(f.candidates['corrected']),best=best,final=final)
    base,orig=crop(f.photo,f.g,f.bounds,0)
    def render(ms,ink=None,im=base,o=orig):
        return overlay(im,f.g,[dict(m,review_color=ink or INK[m['tag']]) for m in ms],o,1.)
    def panel(name,images):
        h=max(x.shape[0] for x in images)
        jpg(pictures/f'{name}.jpg',np.hstack([cv.copyMakeBorder(x,0,h-x.shape[0],0,0,cv.BORDER_CONSTANT) for x in images]))
    d,a=groups['drone'],groups['aerial']; ai='#5bceff'; di='#ff924b'
    def card(im,text): return caption(im,text,bottom=True)
    panel('two-layers',[card(render(d,di),'Drone'),card(render(a,ai),'Aerial'),
                       card(render(a,ai,render(d,di)),'Both overlaid | orange drone, cyan aerial')])
    panel('confidence',[card(render(groups['confidence']),'Before correction | green both, yellow one, red dispute'),
                        card(render(groups['confidence_corrected']),'After correction | green both, yellow one, red dispute')])
    panel('camera',[card(render(a,ai),'Aerial before correction'),card(render(groups['aerial_corrected'],ai),'Aerial after correction (trial)')])
    panel('final-vs-best',[card(render(best,'#ed44e8'),'Best prior, by row / zone'),card(render(final,'#ed44e8'),'Final guarded drawing')])
    close=[]
    for key,r in f.regions.items():
        from shapely import Point
        target=next((a['samples'] for a in f.validation['anchors'] if r.covers(Point(a['center']))),None)
        pt=f.g.to_photo(target).mean(0) if target else f.g.to_photo([r.centroid.coords[0]])[0]
        x,y=np.rint(pt).astype(int); pad=f.cfg.crop_pad_px*3
        xx,yy=max(0,x-pad),max(0,y-pad); native=f.photo[yy:y+pad,xx:x+pad]; offset=np.array([xx,yy])
        for title, pictured in [('Source',[]),('Aerial before',a),('Aerial after',groups['aerial_corrected']),('Final',final)]:
            close.append(card(render(pictured,'#ed44e8',native,offset),f'{key} | {title}'))
    panel('native-closeups',close)
    td=f.e.td
    def export(m):
        p=m['pts']; out={k:m[k] for k in ('id','kind','tag','source','source_ids','trace_provenance','measured_paint_rgb') if k in m}
        correction=m.get('correction'); out.update(ground_ft=p,photo_px=f.g.to_photo(p).tolist(),correction=None)
        if correction:
            p0=np.asarray(correction['from_ground_ft']); dp=np.asarray(correction['delta_ft'])
            out['correction']=dict(correction,delta_photo_px=(f.g.to_photo(p0+dp)-f.g.to_photo(p0)).tolist())
        return out
    for v,mm in groups.items():
        for units,shape,project in [('photo-px',base.shape,lambda p:f.g.to_photo(p)-orig),('ground-ft-grid',(td.h,td.w),td.to_px)]:
            svg(shared/f'{v}-{units}.svg',shape,[(m['id'],project(m['pts']),INK[m['tag']]) for m in mm])
    put(shared/'result.json',dict(photo_origin_px=orig.tolist(),grid_origin_ft=list(td.box[:2]),grid_ft_per_unit=td.res,
        ground_to_photo=f.g.h.tolist(),settings=asdict(f.rules),grade_settings=asdict(f.cfg),pitch_ft=f.pitch,
        measured_spacing={k:f.spacing(k) for k in f.regions},
        selected_mode=mode,scopes_ft={k:list(map(list,r.exterior.coords)) for k,r in f.regions.items()},
        marks=[export(m) for m in final],layers={v:[export(m) for m in mm] for v,mm in groups.items() if v!='final'},
        counts={mode:dict(Counter(m['tag'] for m in flatten(f.conf[mode]))) for mode in MODELS},
        source_counts={s:len(groups[s]) for s in ('drone','aerial')},
        disputes=f.disputes,separate_strips={'matched':f.hairpins,'corrected':f.redone_hairpins},held_out=f.validation,
        metrics=scores,raw_metrics={k:f.measure(k,ms) for k,ms in raw.items()},
        aerial_metrics={k:[f.measure(k,u[k]) for u in (f.a,f.fixed)] for k in f.regions},
        final_metrics={k:f.measure(k,f.candidates[mode][k] if r['selected']==mode else f.priors.get(r['best'],{}).get(k,[])) for k,r in rows.items()},
        rows=rows,row_votes=row_votes))


def main():
    cv.setNumThreads(1)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('disputes','guard','render'))
    for name in ('inputs','work','shared','pictures'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--workers',type=int,choices=(1,2),default=2)
    p.add_argument('--mode',choices=(*MODELS,'prior'),default='corrected')
    a=p.parse_args(); a.work.mkdir(parents=True,exist_ok=True)
    f=Frame(take(a.inputs),a.work); f.correction()
    print('Pitch:',f.pitch,'Anchors:',len(f.validation['anchors']),'held:',f.validation['lines'],flush=True)
    def review(group,items):
        # Opaque staged filenames even before copy into the isolated session.
        alias={'pair-'+key(n)[:16]:n for n in items}
        cards=f.ballot_cards(a.work/f'{group}-cards',{t:items[n] for t,n in alias.items()})
        print(group,len(cards),flush=True)
        state=ballots(a.work/group,cards,f.cfg,a.model,a.workers,swap_control_modulus=1) if cards else {'votes':{}}
        return {alias[n]:v for n,v in state['votes'].items()}
    if a.phase=='disputes':
        items={dispute_id(mode,k,p):([p['drone']],[p['aerial']]) for mode,rs in zip(MODELS,(f.pairs,f.redone))
               for k,pairs in rs.items() for p in pairs if p['why']}
        put(a.work/'dispute-votes.json',review('disputes',items)); return
    f.merge_variants(take(a.work/'dispute-votes.json'))
    scores,items=compare_rows(f)
    if a.phase=='guard':
        put(a.work/'row-votes.json',review('rows',items)); return
    votes=take(a.work/'row-votes.json'); rows=settlement(f,scores,votes)
    publish_frame(f,a.shared,a.pictures,scores,rows,votes,a.mode)


if __name__=='__main__': main()
