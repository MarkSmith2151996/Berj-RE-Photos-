"""Publish the review bundle and an explicit no-pass or closest result per case type."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import statistics

import cv2

from .cases import CASES, REAL
from .external import calls, dump, sha
from .methods import METHODS
from .run import load, lock, render

JUDGES={'Y':'yardstick','C':'copy_move','D':'detector','V':'vision'}
GROUPS={'Plain pavement':['plain_v1'],
        'Regular stall rows':['site1','site1_2x','far_v1','near_v1','single','pair'],
        'Hatch / junction':['hatch_v1'],'Wire crossing':['wire_v1'],
        'Large truck-sized hole':['site1_3x','truck'],'Overall':list(CASES)}


def ordered(data, sites):
    rows=[]
    for method in METHODS:
        results=[data[s]['scores'].get(method,{}) for s in sites]
        judged=[r for r in results if 'yardstick' in r]
        if not judged:
            continue
        allpass=sum(all(r.get(j,{}).get('pass') is True for j in JUDGES.values()) for r in judged)
        flags=[r.get(j,{}).get('pass') for r in results for j in JUDGES.values()]
        # Failures and missing observations cannot count as passed. When ties
        # remain, decide by percentile rank then count of frozen-yardstick misses.
        ranks=[(q['rank']-1)/max(1,q['n_ranked']-1) for r in judged if 'rank' in (q:=r.get('vision',{}))]
        failures=sum(len(r['yardstick']['failed']) for r in judged)
        rows.append(((-allpass,-flags.count(True),len(sites)-len(judged),statistics.mean(ranks) if ranks else 1.,failures),method))
    return [(method,-key[0],-key[1]) for key,method in sorted(rows)]


def fmt(x):
    return '—' if x is None else f'{x:.2f}'


def events_info(p):
    import json
    session=next((a['thread_id'] for l in p.read_text().splitlines() if l.startswith('{')
                  and (a:=json.loads(l)).get('type')=='thread.started'),None)
    return session,calls(session)


def package(out,work,gpt,model,elapsed):
    lock(out); data=load(out/'scores.json'); keys=load(out/'blind_key.json')
    receipts=load(out/'vision_receipts.json')
    assert set(data)==set(CASES)==set(keys)==set(receipts)
    costs={}; audit=out/'receipts'; audit.mkdir(exist_ok=True)
    for n in CASES:
        p=gpt/n/'receipt.json'
        costs[n]=load(p) if p.exists() else {'accepted':False,'builtin_calls':None,'reason':'no receipt'}
        for k,r in data[n]['scores'].items():
            if 'yardstick' in r:
                assert r['outside_mask_changed']==r['kept_changed']==0
                assert k in keys[n].values()
        assert sha(out/f'blind_{n}.jpg')==receipts[n]['image_sha256']
    trials={}
    for name,expected,output in [('generation',[500,436],'site1.png'),('square',[1254,1254],'square-out.png')]:
        p=gpt/(name+'.events')
        if p.exists():
            sid,raw=events_info(p)
            image=cv2.imread(str(gpt/output)) if (gpt/output).exists() else None
            trials[name]={'session':sid,'builtin_calls':len(raw) if raw is not None else None,
                          'expected_wh':expected,'actual_wh':list(image.shape[1::-1]) if image is not None else None,
                          'role':'setup only'}
    total=sum((v.get('builtin_calls') or 0) for v in [*trials.values(),*costs.values()])
    unknown=sum(v.get('builtin_calls') is None for v in [*trials.values(),*costs.values()])
    assert total<=20
    dump(out/'gpt_receipts.json',{'confirmed_calls':total,'unaudited_cases':unknown,'setup':trials,'runs':costs})
    for n in CASES:
        for suffix in ('vision.message','vision.stderr.txt'):
            path=work/'vision'/n/suffix
            if path.exists():
                shutil.copyfile(path,audit/f'{n}_{suffix}')
    heading='| Candidate | '+' | '.join(CASES)+' | Mean blind rank | Median s / input MP | GPT generations |'
    table=[heading,'|'+'|'.join(['---']*(len(CASES)+4))+'|']
    worst=[]
    def flag(v):
        return '+' if v is True else '−' if v is False else '?'
    for k in METHODS:
        rr=[data[n]['scores'].get(k,{}) for n in CASES]
        ok=[v for v in rr if 'yardstick' in v]
        scores=['`'+''.join(flag(r.get(j,{}).get('pass')) for j in JUDGES.values())+'`' if 'yardstick' in r
                else 'blocked' for r in rr]
        ranks=[v['vision']['rank'] for v in ok if 'rank' in v.get('vision',{})]
        med=statistics.median([(v['seconds']+v['method_audit'].get('gpt_seconds',0))
              /(v['seconds']/v['per_input_mp']) for v in ok]) if ok else None
        table.append('| '+' | '.join([k,*scores,fmt(statistics.mean(ranks) if ranks else None),fmt(med),str(total if k=='gpt' else 0)])+' |')
        fails=Counter(f for r in ok for f in r['yardstick']['failed'])
        blockers=Counter(r.get('blocked') for r in rr if r.get('blocked'))
        vf=[(r['vision']['rank'],n,r['vision']['note']) for n,r in zip(CASES,rr,strict=True) if 'rank' in r.get('vision',{})]
        issue=sorted(vf,reverse=True)[0] if vf else None
        line=f'- **{k}**: '+(', '.join(f'{f} ({count}/{len(ok)})' for f,count in fails.most_common(3)) or 'no recurring measured miss')
        if issue:
            line+=f'; lowest blind placement `{issue[1]}`: {issue[2]}'
        if blockers:
            line+='; blocked: '+', '.join(f'{why} ({n})' for why,n in blockers.items())
        worst.append(line)
    intro=['# RE-027 leaderboard','',
           'Each site cell is **Y / C / D / V** in that order: frozen yardstick, copy-move, held-out detector, blind vision. '
           '`+` pass, `−` fail, `?` insufficient evidence or unavailable. Mean blind rank uses available ranks only. '
           'Runtime is median seconds per megapixel of the evaluated native work crop; GPT includes generation wait. '
           'Raw timings and per-site metrics are in [scores.json](scores.json).','']
    (out/'leaderboard.md').write_text('\n'.join([*intro,*table])+'\n')
    winners={}
    for name,sites in GROUPS.items():
        options=ordered(data,sites)
        k,y,n=options[0]
        winners[name]={'verdict':'winner' if y==len(sites) else 'none passes all cases',
                       'candidate':k,'all_judge_pass_sites':y,'total_sites':len(sites),'pass_cells':n,
                       'fallbacks':[a for a,*_ in options[1:3]]}
    for n in REAL:
        top=ordered(data,[n])[:2]
        imgs=[('Before',cv2.imread(str(work/n/'before.png'))),*[(k,cv2.imread(str(work/n/(k+'.png')))) for k,*_ in top]]
        render(imgs,out/f'real_{n}_top2.jpg')
    dump(out/'winners.json',winners)
    summary=['# RE-027 — Fraser fill-method bake-off','',
             f'**Overall: {winners["Overall"]["verdict"]}. Closest: `{winners["Overall"]["candidate"]}`.** '
             'These results are from elevated Fraser crops only. Do not use the review composites as listing deliverables.','',
             '## Winners by background','', '| Background | Closest or winner | Result | Four-judge passes | Next trials |',
             '|---|---|---|---:|---|']
    for k,v in winners.items():
        summary.append(f'| {k} | `{v["candidate"]}` | {v["verdict"]} | {v["all_judge_pass_sites"]}/{v["total_sites"]} | '
                       +', '.join(f'`{m}`' for m in v['fallbacks'])+' |')
    default=[winners['Overall']['candidate'],*winners['Overall']['fallbacks']]
    combo=load(out/'combo_selection.json')['components']
    scored=[r for v in data.values() for r in v['scores'].values() if 'yardstick' in r]
    insufficient={j:sum(r.get(j,{}).get('pass') is None for r in scored) for j in JUDGES.values()}
    summary += ['', '### Recommended default trial order', '',
                ' → '.join(f'`{k}`' for k in default)+'. Use the background-specific order above when the background is known. '
                'Require gate passes before accepting optional removals; otherwise leave the car. For the truck, send the '
                'best flagged crop to manual retouch, including its shadow, wire and hatch.','',
                f'Hybrid components: structure `{combo[0]}` and texture `{combo[1]}`, selected by the objective round-1 '
                'scores before running the combination. The benchmark reuses those holes; this is not an independent validation set.',
                '',*intro[2:],*table,'','## What each candidate does worst','',*worst,'','## Protocol and limitations','',
                '- All candidate results passed bit-exact containment over the complete native working crop; protected foreground pixels '
                'were also checked. Real removal masks use the RE-026 SAM-derived outlines and keep masks. Shadows were lifted '
                'using the measured lit/shadow gain where available; no shadow inpainting.',
                '- Existing fake sites reproduce the frozen baseline definitions. New sites have no historical baseline runs; '
                'the same baseline logic was adapted to their available donors/stubs. Tile references are view-only; the fake-hole '
                'pixels are erased from all contender inputs, including GPT crops.',
                '- The frozen fake scorer assumes paint and a connected trace; the wrapper marks paint inapplicable for the plain and '
                'wire-only site (raw values are still exported). Real truck and occluded rows remain uncertified for complete hidden '
                'structure; continuity can fail even with a good-looking crop. Negative-wire continuity is judged separately from bright-paint recall.',
                '- Classifier: per-photo, per-candidate spatial cross-validation, 16-pixel nonoverlapping tiles on a 20-pixel grid, '
                'guarded folds with no shared positions. Balanced accuracy from 40–60% with at least 8 observations per class is '
                'an operational pass; it is not proof of indistinguishability. The nested original-photo holes share underlying pavement '
                'and are grouped by absolute tile coordinates, not treated as independent photos.',
                '- Copy-move: two independently spaced high-pass queries with strong template correlation flag a clone. '
                'Fewer than three eligible queries is insufficient evidence; rotations and warped repeats can evade this narrow check.',
                '- Judging: winner requires all four passes on every case in its background group. Closest first maximizes complete '
                'four-judge passes, then individual passing cells and coverage, then mean normalized blind rank and fewer yardstick misses.',
                f'- Of {len(scored)} evaluated site/method pairs, {sum(r["yardstick"]["pass"] for r in scored)} cleared the yardstick. '
                f'Copy-move had insufficient query support in {insufficient["copy_move"]}; the held-out detector lacked enough '
                f'guarded patches for a verdict in {insufficient["detector"]}. These are reported as unknown rather than passed.',
                '- The 3× fake hole has roughly three times the native `site1` mask area; the actual truck is larger. '
                'The nearby examples are a stress test for this one elevated photo, not a generalized quality claim.',
                '', '## Runtime and receipts','',
                f'- Experiment wall time through scoring: {elapsed:.1f} s. Confirmed built-in GPT image generations: **{total}** '
                f'(including {len(trials)} setup attempts); unaudited runs: {unknown}. No API-key fallback. '
                'The first rectangular output was rejected; the square trial established the native-size path.',
                f'- Fresh Codex blind judgments: {sum("rank" in r for r in receipts.values())}/{len(receipts)}. '
                'Every call received only its own anonymous grid and the checklist.',
                f'- MI-GAN MIT CPU ONNX checkpoint: `migan_pipeline_v2.onnx`, SHA-256 `{sha(model) if model and model.exists() else "not fetched"}`. '
                'Upstream: [Picsart repository](https://github.com/Picsart-AI-Research/MI-GAN). PyPatchMatch 2.2.0 (MIT) uses a native CPU backend.',
                '- Web research: zero `search_brand` calls and zero browser sessions; broad SearXNG returned no results; '
                'the official README and weights license were verified directly.',
                '', '### Judge SHA-256 fingerprints','']
    summary.extend(f'- `{k}`: `{v}`' for k,v in load(out/'judge_sha256.json')['judges'].items())
    summary+=['','## Review files','',
              '- [All scores](scores.json) · [leaderboard](leaderboard.md) · [blind answer key](blind_key.json) · '
              '[vision receipts](vision_receipts.json) · [GPT receipts](gpt_receipts.json) · [hybrid selection](combo_selection.json)',
              '- Real before / top two: '+', '.join(f'[{n}](real_{n}_top2.jpg)' for n in REAL),
              '- Named / anonymous sheets: '+', '.join(f'[{n}](sheet_{n}.jpg) ([blind](blind_{n}.jpg))' for n in CASES)]
    (out/'report.md').write_text('\n'.join(summary)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('out','work','gpt','model'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--elapsed',type=float,required=True)
    a=p.parse_args(); package(a.out,a.work,a.gpt,a.model,a.elapsed)
