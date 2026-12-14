"""Stage, grade, and render a blind per-marking review on the original perspective."""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np
from shapely import Polygon

from ..droneagent.compare import image, masks, marks
from ..natural.ground import Ground
from .ballot import grade, put, take
from .evidence import Evidence
from .geometry import Settings, align, conflicts, groups, in_sector, pair, repeated_traces, samples
from .pictures import OWNER, caption, jpg, overview, triptych, vector


def prepare(a, cfg):
    out = a.work; out.mkdir(mode=0o700, exist_ok=True)
    cards = out/'cards'; cards.mkdir(mode=0o700, exist_ok=True)
    photo, g = image(a.photo), Ground.load(a.camera)
    region = Polygon(take(a.bounds))
    if not region.is_valid or region.area <= 0:
        raise ValueError('Bounds must define a valid ground-foot polygon')
    drone = groups(take(a.drone), True, region, cfg, a.sector)
    aerial = groups(take(a.aerial), False, region, cfg)
    if not drone and not aerial:
        raise ValueError('No source has markings in the requested sector')
    print(f'{len(drone)} drone / {len(aerial)} aerial groups',flush=True)
    p = np.vstack([samples(m['strokes'],cfg) for m in drone+aerial])
    evidence = Evidence(photo,g,Polygon(take(a.bounds)).union(Polygon(p).convex_hull).envelope,
                        masks({k:getattr(a,k) for k in ('map','lot','objects','wires','hard')}),cfg)
    for item in drone:
        item['paint'] = evidence(samples(item['strokes'],cfg))
        item['by_stroke'] = {m['id']:evidence(samples([m],cfg)) for m in item['strokes']}
    drone, duplicates = repeated_traces(drone,cfg)
    for item in aerial:
        channel = 'blue' if all(m.get('color')=='blue' for m in item['strokes']) else 'all'
        before = evidence(samples(item['strokes'],cfg))
        strokes,shift,fit_before,fit_after = align(item['strokes'],lambda p:evidence(p,channel),cfg)
        item.update(strokes=strokes, shift=shift, before=before, paint=evidence(samples(strokes,cfg)),
                    alignment=dict(channel=channel,before=fit_before,after=fit_after))
    pairs, used_a, used_b = [],set(),set()
    for i,j,detail in pair(drone,aerial,cfg):
        key = f'pair-{len(pairs)+1:02d}'
        d,b = drone[i],aerial[j]
        pairs.append(dict(id=key,A=d,B=b,match=detail))
        used_a.add(i); used_b.add(j)
        for label,seq in [('AB',(d,b)),('BA',(b,d))]:
            jpg(cards/f'{key}-{label}.jpg',triptych(photo,g,[item['strokes'] for item in seq],cfg))
        print(key,d['id'],b['id'],b['shift'],flush=True)
    singles = []
    for k,items,used in [('A',drone,used_a),('A',duplicates,set()),('B',aerial,used_b)]:
        for i,item in enumerate(items):
            if i not in used:
                singles.append(dict(id=f'solo-{len(singles)+1:02d}',**{k:item}))
    put(out/'plan.json',dict(settings=asdict(cfg),pairs=pairs,singles=singles))
    print(f'{len(pairs)} pairs; {len(singles)} singles',flush=True)


def decision(row, progress):
    key = row['id']; votes = progress['votes'].get(key,{})
    row.update(votes=votes, key={'A':'drone','B':'aerial'})
    ballot = votes.get('first')
    if not ballot:
        return 'flagged','Missing or invalid primary ballot',None
    choice = ballot['choice']
    if choice=='neither':
        return 'flagged',f'Neither: {ballot["reason"]}',None
    for rnd,required in [('swap', 'swap_ids'), ('second_opinion','second_opinion')]:
        if key in progress[required]:
            if rnd not in votes:
                return 'flagged',f'Missing required {rnd.replace("_"," ")} ballot',None
            if votes[rnd]['choice'] != choice:
                return 'flagged',f'{rnd.replace("_"," ").capitalize()} disagreed: {votes[rnd]["reason"]}',None
    return 'winner',ballot['reason'],choice


def classify(row, cfg):
    if 'A' in row:
        a = row['A']; accepted = []
        if a.get('covered_by'):
            return 'dropped',f'Repeated overlap-tile trace of {a["covered_by"]}',None,[]
        for m in a['strokes']:
            if m.get('visibility') in {'clear','partial'} or a['by_stroke'][m['id']]['on_paint']:
                accepted.append(m)
        return ('blind-spot','Drone clear/partial or independently supported paint','A',accepted) if accepted else (
            'flagged','Drone marked faint and the detector did not confirm',None,[])
    b = row['B']; p = b['paint']
    if p['hidden_fraction']+p['blurry_fraction'] >= cfg.hidden_share:
        return 'hidden-fill','The drone view is occluded or too blurry over this marking','B',b['strokes']
    if p['open_sharp_fraction'] >= cfg.open_share and p['paint_fraction'] is not None and p['paint_fraction'] <= cfg.no_paint_share:
        return 'dropped','Sharp, open pavement has no convincing paint support',None,[]
    return 'flagged','Aerial only: inadequate evidence of either a visible match or a hidden fill',None,[]


def render(a, cfg):
    work=a.work; plan=take(work/'plan.json'); progress=take(work/'progress.json')
    if progress['status'] != 'done' or Settings(**plan['settings']) != cfg:
        raise ValueError('Grading must be complete and use the staged settings')
    photo,g = image(a.photo),Ground.load(a.camera)
    out=a.pictures; out.mkdir(parents=True,exist_ok=True)
    vec=a.shared/'vectors'; vec.mkdir(parents=True,exist_ok=True)
    chosen = []

    def emit(row, choice, candidates):
        owner = {'A':'drone','B':'aerial'}[choice]
        row['drawn'] = [m['id'] for m in candidates]
        row['final_owner'] = owner
        chosen.extend(dict(m, marking=row['id'], owner=owner, review_color=OWNER[owner]) for m in candidates)

    # Render paired winners verbatim. Reject entire conflicting paired alternatives, never cut them.
    for row in plan['pairs']:
        row['status'],row['reason'],choice = decision(row,progress)
        row.update(final_owner=None,drawn=[],excluded=[])
        if choice:
            candidates = row[choice]['strokes']
            blockers = [(m['id'],other['id']) for m in candidates for other in chosen if conflicts(m,other,cfg)]
            if blockers:
                row.update(status='flagged',reason='Paired winner conflicts with a previously selected marking',excluded=blockers)
            else:
                emit(row,choice,candidates)
        order = progress['votes'].get(row['id'],{}).get('first',{}).get('order')
        if not order:
            order = next((v['order'] for j in progress['jobs'] for v in j['keys'].values()
                          if v['id']==row['id'] and v['round']=='first'), ['A','B'])
        chart = image(work/'cards'/f'{row["id"]}-{"".join(order)}.jpg')
        label = ' | '.join(f'{name} = {row["key"][source]}' for name,source in zip(('First','Second'),order))
        text = f'{row["id"]} | {label} | {row["final_owner"] or row["status"]}: {row["reason"]}'
        ballot = row['votes'].get('first', {})
        if row['status']=='flagged' and ballot.get('choice') in row['key']:
            text += f' | Ballot picked {row["key"][ballot["choice"]]}: {ballot["reason"]}'
        jpg(out/f'{row["id"]}.jpg',caption(chart,text,bottom=True))
    # Blind spots outrank extrapolated fills. Whole unchanged strokes only; rejected strokes are audited.
    for row in sorted(plan['singles'],key=lambda r: ('B' in r, -r.get('A',r.get('B'))['paint']['objective'])):
        row.update(key={'A':'drone','B':'aerial'},final_owner=None,drawn=[],excluded=[])
        row['status'],row['reason'],choice,candidates = classify(row,cfg)
        if candidates:
            accepted = []
            for m in candidates:
                blocker = next((n for n in chosen+accepted if conflicts(m,n,cfg)),None)
                if blocker is not None:
                    row['excluded'].append(dict(id=m['id'],reason='Crosses or doubles a drawn stroke',conflict=blocker['id']))
                else:
                    accepted.append(m)
            if accepted:
                emit(row,choice,accepted)
            else:
                row.update(status='dropped',reason='All candidate strokes crossed or doubled drawn strokes')
            for m in row[choice]['strokes']:
                if m not in candidates:
                    row['excluded'].append(dict(id=m['id'],reason='Faint and unsupported'))
        if row['status'] in {'dropped','flagged','hidden-fill'} or row['excluded']:
            c = row.get('A',row.get('B'))['strokes']
            jpg(out/f'{row["id"]}.jpg',caption(triptych(photo,g,[c],cfg),f'{row["status"]}: {row["reason"]} | {len(row["excluded"])} strokes withheld',bottom=True))
    region = Polygon(take(a.bounds))
    d = [dict(m,review_color=OWNER['drone']) for m in marks(take(a.drone))
         if (a.sector is not None and m.get('sector')==a.sector) or in_sector(m,region,cfg)]
    merged = [dict(m,pts=m['ground_ft'],review_color=OWNER.get(m.get('owner'),OWNER['drone']))
              for m in take(a.merged)['marks'] if (m.get('sector')==a.sector if a.sector is not None else in_sector(dict(m,pts=m['ground_ft']),region,cfg))]
    overview(photo,g,take(a.bounds),d,merged,chosen,cfg,out)
    for stem,items in [('drone',d),('previous',merged),('graded',chosen)]:
        vector(vec/f'{stem}.svg',items,g,photo.shape)
    for m in chosen:
        m.update(ground_ft=m.pop('pts')); m['photo_px']=g.to_photo(m['ground_ft']).tolist()
    checks = {p:dict(first=v.get('first',{}).get('choice'), swapped=v.get('swap',{}).get('choice'))
              for p,v in progress['votes'].items() if p in progress['swap_ids']}
    result = dict(units='ground_ft', settings=asdict(cfg), bounds=take(a.bounds),
                  counts=Counter(r['status'] for r in plan['pairs']+plan['singles']),
                  pairs=plan['pairs'], singles=plan['singles'], marks=chosen, swapped=checks,
                  grading={k:v for k,v in progress.items() if k!='votes'})
    put(a.shared/'graded.json',result)
    print(dict(result['counts']),f'{len(chosen)} drawn strokes')


def main():
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare','grade','render'])
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--settings', type=Path)
    for name in ('bounds','photo','camera','drone','aerial','merged','map','lot','objects','wires','hard','pictures','shared'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--sector')
    p.add_argument('--model')
    p.add_argument('--effort', default='xhigh', choices=['low','medium','high','xhigh'])
    a = p.parse_args()
    required = dict(prepare=('bounds','photo','camera','drone','aerial','map','lot','objects','wires'),grade=('model',),
                    render=('bounds','photo','camera','drone','merged','pictures','shared'))
    for name in required[a.action]:
        if getattr(a,name) is None:
            p.error(f'--{name} is required for {a.action}')
    cfg = Settings(**take(a.settings)) if a.settings else Settings()
    if a.action=='prepare':
        prepare(a,cfg)
    elif a.action=='grade':
        plan = take(a.work/'plan.json')
        grade(a.work,plan,Settings(**plan['settings']),a.model,a.effort)
    else:
        render(a,Settings(**take(a.work/'plan.json')['settings']) if not a.settings else cfg)


if __name__ == '__main__':
    main()
