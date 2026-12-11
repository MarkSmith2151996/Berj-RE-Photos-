"""Parent-only scoring and screenshot-aligned review sheets for the replay experiment."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from shapely.geometry import LineString, Polygon, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

from .evaluate import direct, dump, grouped, load, reconstruct, source_scores
from .render import boost, clip, paint, render
from ..v22method.grade import __main__ as grader, pictures, register, score, v22


def write_sheet(path, panels, crop=None):
    if crop:
        x,y,X,Y=map(int,crop)
        panels=[(k,cv.resize(im[y:Y,x:X],None,fx=3,fy=3,interpolation=cv.INTER_NEAREST)) for k,im in panels]
    pictures.save_jpg(np.hstack([pictures.label(im,k,22) for k,im in panels]),path)


def line_qa(lines, mouths, field, pf):
    """Screen centre lines; a guard hit or a mask miss is a lead, not physical ground truth."""
    lines=[LineString(x) for x in lines if len(x)>=2 and LineString(x).length>0]
    tree=STRtree(lines)
    d=.16/pf
    dup=0
    for i,line in enumerate(lines):
        for j in tree.query(line.buffer(d)):
            if j <= i:
                continue
            other=lines[j]
            if min(line.length,other.length)*pf >= 1 and line.intersection(other.buffer(d)).length >= .8*min(line.length,other.length):
                dup+=1
    guards={name:round(sum(l.intersection(poly).length for l in lines)*pf,2) for name,poly in mouths.items()}
    unsupported=0
    for l in lines:
        hit,n=field.on_counts([np.asarray(l.coords)],'any_faint',~field.masks['occluded'])
        unsupported+=int(n>=5 and hit==0)
    return dict(near_duplicate_stroke_pairs=dup,mouth_guard_intrusion_ft=guards,fully_mask_unsupported_strokes=unsupported)


def supplement(feats, field, pf, mouths, replay_lines):
    ref=feats['v22']
    curves={'area_0005'}  # this exact reference ID denotes the northwest curved area
    curve_ref=[z for z in ref['sign_zones'] if z['id'] in curves]
    # Fixed reference neighborhood; keep distinct from the three eastern sign-side clips.
    curveroi=unary_union([Polygon(z['polygon']).buffer(6/pf) for z in curve_ref])
    curve=lambda f:[z for z in f['sign_zones'] if curveroi.intersects(Polygon(z['polygon']))]
    signs=lambda f:[z for z in f['sign_zones'] if not curveroi.intersects(Polygon(z['polygon']))]
    rmask=score.region_masks(field,[dict(sign_zones=curve(f)) for f in feats.values()])
    smask=score.region_masks(field,[dict(sign_zones=signs(f)) for f in feats.values()])
    output={}
    regions=score.region_masks(field,list(feats.values()))
    rm=np.logical_or.reduce(list(regions.values()))
    for label,f in feats.items():
        c=score.score_category('sign_zones',dict(sign_zones=curve_ref),dict(sign_zones=curve(f)),pf,field,rmask)
        s=score.score_category('sign_zones',dict(sign_zones=signs(ref)),dict(sign_zones=signs(f)),pf,field,smask)
        lines=[s for k in score.CATEGORIES for q in f[k] for s in score.marks_of(q,k)]
        p,n=field.on_counts(lines,'any_faint',rm)
        union=lambda g: unary_union([Polygon(p['polygon']).buffer(0) for p in g['parts']])
        complexes={}
        for rg in ref['handicap_groups']:
            u=union(rg)
            gs=[g for g in f['handicap_groups'] if u.intersection(union(g)).area > 0.025*u.area]
            def topo(g):
                q=union(g).buffer(.25/pf)
                return dict(parts=len(g['parts']), components=len(getattr(q,'geoms',(q,))),
                            holes=sum(len(p.interiors) for p in getattr(q,'geoms',(q,)) if p.geom_type=='Polygon'))
            # Compare grid displacement at the reference centroid, along its normal.
            s0=score.stripe_stats([rg['stripes']]); pitch=s0.get('spacing_px'); phase=None
            if pitch and len(gs)==1 and gs[0]['stripes']:
                center=np.array(u.centroid.coords[0]); a=np.radians(s0['angle_deg']); norm=np.array([-np.sin(a),np.cos(a)])
                def intercepts(segs):
                    out=[]
                    for s in segs:
                        p,q=np.asarray(s)[[0,-1]]-center; along=np.array([norm[1],-norm[0]])
                        den=(q-p)@along
                        if abs(den)>1e-6:
                            out.append((p-((p@along)/den)*(q-p))@norm)
                    return np.array(out)
                r,t=intercepts(rg['stripes']),intercepts(gs[0]['stripes'])
                if len(r) and len(t):
                    d=t[np.argmin(abs(t))]-r[np.argmin(abs(r))]
                    phase=100*abs((d+pitch/2)%pitch-pitch/2)/pitch
            complexes[rg['id']]=dict(reference=topo(rg),trace=[dict(id=g['id'],**topo(g)) for g in gs],phase_pct_pitch=phase)
        output[label]=dict(curved=c,signs_only=s,linework_paint=dict(on_paint=p/n if n else None,
                    explained=score._explained(field,lines,field.masks['any_faint'] & rm)),topology=complexes,
                    line_qa=line_qa(replay_lines.get(label,lines),mouths,field,pf))
    return output


def main():
    cv.setNumThreads(4)
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('B','C','overhead','v22','re060','re054','out','private','vectors'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    for d in (a.out,a.private,a.vectors):
        grader.outside_repo(d).mkdir(parents=True,exist_ok=True)
    source=cv.imread(str(a.v22/'source.png')); h,w=source.shape[:2]
    aerial,meta=register.read_overhead(a.overhead)
    regpath=a.out/'registration.json'
    reg=register.load(regpath) if regpath.is_file() else register.run(a.v22,a.overhead,aerial,meta)
    H=np.asarray(reg['H_v22_to_aerial']); inv=np.linalg.inv(H)
    register.save(reg,regpath)
    b,c=load(a.B),load(a.C)
    pf=.43  # same source-only scale as the reviewer gate; not the county registration scale
    dump(a.out/'source-scores.json',dict(B=source_scores(source,b,pf,b),C=source_scores(source,c,pf,b)))
    tb,bf=direct(b,H,meta,(w,h)); tc,cf=direct(c,H,meta,(w,h))
    best,base,frame=(c,tc,cf) if b!=c else (b,tb,bf)
    rebuilt,ledger=reconstruct(best,base,frame,aerial,meta,H)
    dump(a.out/'reconstruction.json',ledger)
    paths={lab:a.out/f'{lab}.json' for lab in ('B','C','D1','D2')}
    for lab,trace in zip(paths,(tb,tc,base,rebuilt)):
        dump(paths[lab],trace)
    paths.update(RE060=a.re060,RE054=a.re054)
    del aerial
    argv=['--overhead',str(a.overhead),'--v22',str(a.v22),'--out',str(a.out),'--registration',str(regpath)]
    for lab,path in paths.items():
        argv.extend(('--trace',f'{lab}={path}'))
    grader.main(argv)
    ctx=score.prepare(a.v22,a.overhead,reg)
    scores,feats=score.score_all(ctx,paths)
    doc=v22.load_geometry(a.v22)
    mouths={m['id']:Polygon(register.apply_h(H,shape(m['guard_polygon']).exterior.coords)).buffer(-.2/meta['pixel_ft'])
            for m in doc['stall_mouths'] if m.get('guard_polygon')}
    replay_lines={lab:[register.apply_h(H,p) for _,_,p,_ in paint(g)] for lab,g in [('B',b),('C',c),('D1',best)]}
    dump(a.out/'supplement.json',supplement(feats,ctx['field'],meta['pixel_ft'],mouths,replay_lines))
    # Render benchmark exact overlay for photo sheets; derive vector-only sheets without RGB source.
    ov,_=v22.render_overlay(a.v22,verify=True)
    ov=cv.resize(ov,(w,h),interpolation=cv.INTER_AREA)
    alpha=ov[:,:,3:4].astype(float)/255
    re_native={lab:score.trace_features(load(path),lab,inv@score.trace_to_overhead(load(path),meta)[0]) for lab,path in paths.items() if lab in ('RE060','D2')}
    reference=v22.native_features(doc)
    cropbox=lambda poly:[max(0,poly.bounds[0]-14),max(0,poly.bounds[1]-14),min(w,poly.bounds[2]+15),min(h,poly.bounds[3]+15)]
    for folder,vectors in ((a.private,False),(a.vectors,True)):
        back=np.full_like(source,36) if vectors else source
        def fdraw(lab):
            f=re_native[lab]
            return pictures.draw_features(back.copy(),f,0,0,1,th=1)
        p_b,p_c=[render(source,g,vectors=vectors) for g in (b,c)]
        pp1=render(source,best,vectors=vectors); pp2=fdraw('D2')
        ref=(back*(1-alpha)+ov[:,:,:3]*alpha).astype(np.uint8)
        write_sheet(folder/'full-lot.jpg',[('B',p_b),('C',p_c),('v22',ref),('RE-060',fdraw('RE060'))])
        for group in reference['handicap_groups']:
            nick=group['id']; poly=unary_union([Polygon(p['polygon']) for p in group['parts']]); crop=cropbox(poly)
            baseline=[] if vectors else [('Boosted source',boost(source))]
            write_sheet(folder/f'{nick}.jpg',baseline+[('B',p_b),('C',p_c),('v22',ref)],crop)
            dpoly=unary_union([poly]+[Polygon(q['polygon']) for z in grouped(best).values() for q in z if poly.buffer(25).intersects(clip(q))])
            write_sheet(folder/f'D-{nick}.jpg',[('D1 direct',pp1),('D2 RE-060 reconstruction',pp2)],cropbox(dpoly))
        curve=next(z for z in reference['sign_zones'] if z['id']=='area_0005')
        write_sheet(folder/'curved-zone.jpg',([] if vectors else [('Boosted source',boost(source))])+[('B',p_b),('C',p_c),('v22',ref)],cropbox(Polygon(curve['polygon'])))
        remnant=[pt for s in b['lines'] if 'remnant' in s['id'] for pt in s['points']]
        if remnant:
            write_sheet(folder/'worn-paint-discrepancy.jpg',([] if vectors else [('Boosted source',boost(source))])+
                        [('B',p_b),('C',p_c),('v22',ref)],cropbox(LineString(remnant)))
        pictures.score_table(scores,folder/'score-table.jpg')


if __name__=='__main__':
    main()
