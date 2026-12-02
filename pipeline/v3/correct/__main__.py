"""Run a bounded, reversible native Fraser correction round."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import cv2 as cv
import numpy as np

from ..lane5.color import grade
from . import assist, checks as c, delivery as d, fraser as f, repairs as r

CHECK_HASH = '19e17a866b1f2bd01bb73ccefdbb8587293b106d7ab9420dd4cbd5444d59f742'


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def digest(p):
    with p.open('rb') as stream:
        from hashlib import file_digest
        return file_digest(stream, 'sha256').hexdigest()


def read_marks(path, round_no):
    raw = f.data(path) if path else f.starter_marks() if round_no == 1 else []
    if isinstance(raw, dict):
        raw = raw['marks']
    result = []
    for i, row in enumerate(raw, 1):
        ident = str(row.get('id', f'mark-{i:02}'))
        box = row['box']
        if (len(box) != 4 or not all(type(x) is int for x in box) or
                not (0 <= box[0] < box[2] <= f.FRAME[1] and 0 <= box[1] < box[3] <= f.FRAME[0])):
            raise ValueError(f'Invalid native box: {box}')
        if not isinstance(row['note'], str) or not row['note'].strip():
            raise ValueError(f'Missing note for {ident}')
        # IDs are metadata, not paths or PSD layer identifiers.
        result.append(dict(id=ident, box=box, note=row['note'], crop=f'mark-{i:02}'))
    return result


def regions(hole, base, clean, protected, lines):
    # Components are disjoint. 104px of grouping space ensures adjacent edits
    # do not share the 45px check ring or the boundary-normal samples.
    n, labels, stats, _ = cv.connectedComponentsWithStats(c.dilate(hole, 52).astype(np.uint8))
    for i in range(1, n):
        x,y,w,h,_ = map(int, stats[i])
        box = (x,y,x+w,y+h)
        s = c.sl(box)
        mask = (labels[s] == i) & hole[s]
        zone = mask.copy().astype(np.uint8)*0
        local = []
        for row in lines:
            points = np.asarray([row['a'],row['b']], np.int32)-[x,y]
            # Local profile sampling requires native evidence on either side.
            if (points.min(axis=0) < 11).any() or (points.max(axis=0) >= [w-11,h-11]).any():
                continue
            stripe = np.zeros_like(zone)
            cv.line(stripe, *points.astype(int), 255, 17)
            if (mask & (stripe != 0)).sum() < 45:
                continue
            score, detail = c.line_check(base[s], points, ~c.dilate(mask | protected[s], 2))
            if not score or score['line_missing'] > .25 or score['line_alignment'] > 3:
                continue
            zone |= stripe
            local.append((row, points))
        # Remainder of the existing patch, excluding known paint corridors.
        yield dict(id=f'patch-{i:02}', box=box, mask=mask, lines=local,
                   check=c.AsphaltCheck(base[s],mask,clean[s],(zone != 0) | protected[s]))


def measurements(region, crop):
    score, detail = region['check'].measure(crop)
    lines = []
    for item, points in region['lines']:
        values, support = c.line_check(crop, points, region['mask'])
        lines.append(dict(id=item['id'], scores=values, detail=support))
    return score, detail, lines


def defect_rows(region, crop):
    score, detail, lines = measurements(region, crop)
    common = dict(id=region['id'], box=region['box'])
    rows = [common | dict(type=k, value=score[k], limit=c.LIMITS[k], measured=detail) for k in c.failures(score)]
    if detail.get('unscored') or detail['edge_pixels'] < 20:
        rows.append(common | dict(type='insufficient_support', measured=detail))
    for line in lines:
        rows += [common | dict(type=k, line=line['id'], value=line['scores'][k], limit=c.LIMITS[k], measured=line['detail'])
                 for k in c.failures(line['scores'])]
    return rows


def scorecard(region, crop):
    score, _, lines = measurements(region,crop)
    return score | {f"{line['id']}:{k}": v for line in lines for k,v in line['scores'].items()}


def rank(before, after):
    if before.keys() != after.keys() or not before:
        return None
    excess = lambda k, v: max(0., v/c.LIMITS[k.split(':')[-1]]-1)
    ds = [excess(k,v)-excess(k,after[k]) for k,v in before.items()]
    if min(ds) < -1e-7 or max(ds) < .015:
        return None
    return sum(ds)


def overlaps(a,b):
    return a[0]<b[2] and b[0]<a[2] and a[1]<b[3] and b[1]<a[3]


def blind_jobs(out, tiles, base, image, enabled, workers):
    if not enabled or not tiles:
        return [dict(box=b, blocked='Codex vision disabled or ChatGPT login unavailable') for b in tiles]
    directory = out/'vision'
    directory.mkdir()
    def run(item):
        i,b = item
        s = c.sl(b)
        paths = [directory/f'{i:03}-{j}.png' for j in ('A','B')]
        ims = [('V1',base[s]), ('incoming',image[s])]
        random.Random(i+25).shuffle(ims)
        for path, (_, im) in zip(paths, ims):
            d.write(path, im)
        return dict(box=b, order=[k for k,_ in ims]) | assist.vision(*paths, directory/f'{i:03}.json')
    probe = run((0,tiles[0]))
    if 'blocked' in probe:
        return [probe] + [dict(box=b, blocked=f"Fresh vision circuit stopped after probe: {probe['blocked']}") for b in tiles[1:]]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [probe]+list(pool.map(run, enumerate(tiles[1:], 1)))


def try_patch(region, image, base, clean, blocked, history, rows, paint, gpt):
    box = region['box']; s = c.sl(box); mask = region['mask']; check = region['check']
    fix_layers = []

    def attempt(kind, candidates, required=()):
        original = image[s].copy()
        before = scorecard(region,original)
        best = None
        tested = 0
        for candidate, meta in candidates:
            if candidate is None:
                continue
            tested += 1
            after = scorecard(region,candidate)
            quality = rank(before, after)
            if quality is not None and any(k not in after or after[k] > c.LIMITS[k] for k in required):
                quality = None
            if quality is not None and (best is None or quality > best[0]):
                best = (quality, candidate, meta, after)
        log = dict(id=region['id'], box=box, method=kind, tested=tested, before=before)
        if best is None:
            history.append(log | dict(status='undone' if tested else 'blocked'))
            return False
        _, candidate, meta, after = best
        image[s] = candidate
        history.append(log | dict(status='fixed', rejected=tested-1, after=after, evidence=meta))
        fix_layers.append((f"{region['id']} {kind}", d.patch(box,original,candidate), True))
        return True

    scores, _, line_scores = measurements(region, image[s])
    if check.valid and c.failures(scores):
        # No floor or seam adjustment on known paint. Reapply those native
        # texels and let the dedicated stripe attempt own hidden paint changes.
        editable = mask & ~paint[s]
        def candidates(items):
            for pixels, meta in items:
                result = r.blend(image[s], pixels, editable, check)
                yield result, meta
        order = []
        if 'seam' in c.failures(scores):
            order.append(('edge-reblend', lambda: candidates([(image[s], {})])))
        order.extend([
            ('neighbor-stall',lambda: candidates(item for row in rows if overlaps(row['box'],box)
                                                 for item in r.row_donors(base,box,mask,blocked.astype(np.uint8),row))),
            ('nearby-asphalt',lambda: candidates(r.nearby(base,box,mask,clean,blocked,check))),
            ('native-gpt',lambda: gpt(region, image[s], editable)),
        ])
        tries = 0
        for kind, proposals in order:
            if tries == 3:
                break
            n = len(history)
            attempt(kind,proposals())
            tries += bool(history[n]['tested'])
            if not defect_rows(region,image[s]):
                break
    for line, points in region['lines']:
        prior = next(v['scores'] for v in line_scores if v['id']==line['id'])
        if c.failures(prior):
            repl = r.clone(image[s],base[s],mask & ~paint[s],points,line['donor'])
            attempt('stripe-clone',[(repl, dict(line=line['id'], points=points.tolist(), donor=line['donor']))])
    return fix_layers


def run(args):
    started = time.monotonic()
    cv.setNumThreads(2)
    check_path = Path(c.__file__)
    if digest(check_path) != CHECK_HASH:
        raise ValueError('Frozen checks source SHA-256 mismatch')
    previous_path = args.result.resolve()
    task = args.out.resolve()
    out = task/f'round-{args.round:02}'
    if task in (args.shared/'RE-023',args.shared/'RE-024') or any(x in ('RE-021','RE-022','RE-023','RE-024') for x in task.parts):
        raise ValueError('Refusing output inside an archived run')
    marks = read_marks(args.marks, args.round)
    sources = [f.V1,previous_path,args.shared/'RE-023/plan.json',args.shared/'RE-024/changes.json']
    if args.marks:
        sources.append(args.marks.resolve())
    hashes = {str(p):digest(p) for p in sources}
    v1, previous = f.read(f.V1), f.read(previous_path)
    if v1.shape != (*f.FRAME,3) or previous.shape != v1.shape or previous_path.suffix.lower() != '.png':
        raise ValueError('Expected frame-aligned 5280x3956 PNG')
    base = grade(v1, 6)
    scene = f.scene(args.shared,v1)
    keep,hole,wet,paint,rim = (scene[k] for k in ('keep','hole','wet','paint','rim'))
    mark_mask = np.zeros(f.FRAME,bool)
    for mark in marks:
        mark_mask[c.sl(mark['box'])] = True
    allowed = (rim | mark_mask | wet) & ~(keep | paint)
    clean = c.asphalt_support(base,scene['pavement'],rim|keep|wet|c.dilate(paint,3))
    parts = list(regions(hole,base,clean,keep,f.lines() + args.extra.get('lines',[])))
    difference = np.any(previous != base,axis=2)
    guard = difference & ~hole
    mandatory = []
    for i,box in enumerate(c.tiles(f.FRAME)):
        s = c.sl(box)
        for kind,m in [('outside', ~allowed[s]), ('kept', keep[s]), ('visible_paint',paint[s]),
                       ('wet_default',wet[s]), ('unneeded_patch', allowed[s] & ~hole[s] & ~wet[s])]:
            count = int(np.count_nonzero(difference[s] & m))
            if count:
                mandatory.append(dict(id=f'tile-{i:03}', box=box, type=kind, measured=dict(pixels=count)))
    before = mandatory + [row for part in parts for row in defect_rows(part,previous[c.sl(part['box'])])]
    out.mkdir(parents=True,exist_ok=False)
    (out/'crops').mkdir()
    frozen = out/'checks.py'
    frozen.write_bytes(check_path.read_bytes())
    frozen.chmod(0o444)
    dump(out/'marks.json', marks)
    dump(out/'defects_before.json',before)
    dump(out/'inputs.json',hashes)
    licensed = (args.gpt_budget > 0 or not args.no_vision) and assist.logged_in()
    flagged = [b for b in c.tiles(f.FRAME) if any(overlaps(b,row['box']) for row in before if not row['id'].startswith('tile'))
               or any(overlaps(b,mark['box']) for mark in marks)]
    # The mandatory byte guards are deterministic and do not need model calls
    # for sky-only tiles. Vision covers the flagged retouch tiles.
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(blind_jobs,out,flagged,base,previous,licensed and not args.no_vision,args.vision_workers)
        image = base.copy()
        image[hole] = previous[hole]
        layers = [('Incoming fills inside removal masks',d.boxed(hole,image),True)]
        history = []
        gen = []
        blocked = rim | keep | wet

        def gpt(part, current, editable):
            if not args.gpt_fills or not licensed or len(gen)>=args.gpt_budget:
                return
            box = part['box']
            if box[2]-box[0] > 1449 or box[3]-box[1] > 1085:
                return
            candidate = generation(out, image, box, gen,
                                   'Repair only the already edited patch near the crop center; restore native texture, remove seam residue and retain visible fixtures')
            if candidate is not None:
                pixels, target = candidate
                result = current.copy(); result[editable] = pixels[target][editable]
                yield result, dict(generation=gen[-1]['label'])

        for part in parts:
            layers += try_patch(part,image,base,clean,blocked,history,args.extra.get('rows',[]),paint,gpt)
        optional, alternatives, variant_blockers = variants(args, out, image, previous, base, scene, clean, gen, licensed)
        layers += optional
        image[keep] = base[keep]
        layers.append(('Kept cars, corrals, poles, lamp heads and wires (graded V1)',d.boxed(keep,image),True))
        vision = future.result()
    dump(out/'vision.json',vision)
    verdict = c.equality(image,base,allowed,keep)
    if any(verdict.values()) or np.any(image[~hole] != base[~hole]):
        raise AssertionError(f'Final pixel fence violated: {verdict}')
    after = [row for part in parts for row in defect_rows(part,image[c.sl(part['box'])])]
    needs = [row | dict(reason='No retained candidate cleared this frozen gate (or check support was unavailable)') for row in after]
    mark_review = {
        'center-row':'Visible paint restored outside holes; remaining hidden-line inventory and fully occluded positions are not independently verified.',
        'truck-hatch':'Visible hatch restored outside holes; source does not establish the hidden apex/wire path well enough for an exact repair.',
        'savvy-74':'V1 outside the removal and on the pole; curb/wire continuity and vehicle residue inside the footprint need visual review.',
        'white-70':variant_blockers.get('white-70','Default kept the exact visible body; alternatives are review-only.'),
        'blue-halo':'V1 reinstated around the blue pickup removal and across the pole. Halo within the removal still needs review.',
        'cart-corrals':'Retained fixtures restored from exact V1; removal-mask remnants need visual review.',
    }
    mark_results = []
    for mark in marks:
        box = mark['box']; s = c.sl(box); ident = mark['id']
        ids = sorted({x['id'] for x in after if overlaps(x['box'],box)})
        count = int(np.any(image[s]!=previous[s],axis=2).sum())
        reason = mark_review.get(ident)
        if ident == 'wet-pavement':
            reason = None
            outcome = 'V1 wet pavement reinstated; separate hidden refresh-only layer'
        elif ids or reason or ident not in {x['id'] for x in f.starter_marks()}:
            reason = reason or 'Residual gates or unverified human mark; inspect native crop.'
            outcome = 'partial / Berj review'
        elif count:
            outcome = 'V1 reinstated and no overlapping measured failures'
        else:
            reason = 'No exact, measurable correction identified in this box.'
            outcome = 'Berj review'
        if reason:
            needs.append(dict(id=ident,box=box,type='mark',reason=reason,related_patches=ids))
        mark_results.append(mark | dict(outcome=outcome,reason=reason,changed_pixels=count))
        for name, src in [('v1',base),('incoming',previous),('final',image)]:
            d.write(out/'crops'/f"{mark['crop']}-{name}.png",src[s])
    for name,(box,_,_),visible in layers:
        if name.startswith('patch-'):
            ident = name.replace(' ','-')
            s = c.sl(box)
            for suffix,src in [('before',previous),('after',image)]:
                d.write(out/'crops'/f'{ident}-{suffix}.png', src[s])
    d.write(out/'final_full.png',image)
    if not np.array_equal(f.read(out/'final_full.png'),image):
        raise ValueError('Decoded PNG differs')
    d.write(out/'allowed.png',allowed.astype(np.uint8)*255)
    d.write(out/'kept.png',keep.astype(np.uint8)*255)
    d.write(out/'final_2048.jpg',d.preview(image))
    for name,ref in [('input',previous),('V1',base)]:
        d.write(out/f'before_after_{name}_2048.jpg',np.hstack((d.preview(ref,1024),d.preview(image,1024))))
    overlay = d.preview(image)
    scale = overlay.shape[1]/image.shape[1]
    for j,row in enumerate(needs,1):
        coords = np.rint(np.asarray(row['box'])*scale).astype(int)
        cv.rectangle(overlay,tuple(coords[:2]),tuple(coords[2:]),(0,100,255),2)
        if row['type']=='mark':
            cv.putText(overlay,row['id'],tuple(coords[:2]+[2,14]),cv.FONT_HERSHEY_SIMPLEX,.45,(0,100,255),1,cv.LINE_AA)
    d.write(out/'needs_berj.jpg',overlay)
    dump(out/'needs_berj.json',needs)
    dump(out/'defects_after.json',after)
    dump(out/'defects.json',dict(before='defects_before.json',after='defects_after.json',attempts=history))
    layers_json = d.psd(out/'Fraser.psd',v1,base,image,layers)
    if any(digest(Path(p))!=v for p,v in hashes.items()) or digest(frozen)!=CHECK_HASH:
        raise ValueError('Input or check bytes changed during round')
    elapsed = time.monotonic()-started
    count = sum(len(row.get('tool_calls',[])) for row in gen)
    dump(out/'changes.json',dict(status='review_only',pixel_difference=verdict, checks_sha256=CHECK_HASH,
                  grade='existing medium recipe (6)', kept_inventory=scene['keep_inventory'], alternatives=alternatives,
                  marks=mark_results,gpt_generations=count,gpt_invocations=gen, psd_layers=layers_json,seconds=elapsed))
    report(task, out, args, before, after, verdict, history, mark_results, alternatives, gen, count, vision, elapsed)


def generation(out, source, box, gen, note):
    x,y,u,v = box
    ox = min(max(0,(x+u-1449)//2),f.FRAME[1]-1449)
    oy = min(max(0,(y+v-1085)//2),f.FRAME[0]-1085)
    region = (ox,oy,ox+1449,oy+1085)
    if not (ox<=x<u<=ox+1449 and oy<=y<v<=oy+1085):
        return None
    path = out/'gpt'; path.mkdir(exist_ok=True)
    label = f'crop-{len(gen)+1:02}'
    crop = path/f'{label}-input.png'
    d.write(crop,source[c.sl(region)])
    dest = path/f'{label}-result.png'
    receipt = assist.generate(crop,dest,note)
    row = dict(label=label,box=region) | receipt
    gen.append(row)
    if not receipt['accepted']:
        return None
    im = f.read(dest)
    if im.shape[:2] != (1085,1449):
        row['blocked'] = f'Strict 1:1 crop rejected: output dimensions {im.shape[1::-1]}'
        return None
    return im, c.sl((x-ox,y-oy,u-ox,v-oy))


def variants(args,out,image,previous,base,scene,clean,gen,licensed):
    mask = scene['wet'] & np.any(previous != base,axis=2)
    layers = []; options = []; holds = {}
    if mask.any():
        dry = d.boxed(mask,previous)
        layers.append(('Dry pavement — refresh-only (RE-024 donor)',dry,False))
        box,im,_ = dry
        alt = image[c.sl(box)].copy(); alt[mask[c.sl(box)]]=im[mask[c.sl(box)]]
        d.write(out/'crops'/'wet-refresh-only.png',alt)
    options.append(dict(id='wet-pavement',policy='refresh-only',default='V1 wet pavement',layer=bool(mask.any()), pixels=int(mask.sum())))
    if args.round != 1:
        return layers,options,holds
    white = dict(id='white-70',default='V1 visible body',removed='blocked: no unoccupied adjacent stall covering the silhouette and shadow at this same row/depth', rebuilt='not attempted')
    box = (5050,2630,5265,2770)
    if licensed and len(gen) < args.gpt_budget:
        proposal = generation(out,image,box,gen,'Keep the white sports car to the right of the dark pole. Reconstruct only the occluded lower-left corner and its contact shadow where the van used to be. Preserve the pole and rest of car exactly')
        if proposal is not None:
            patch,target = proposal
            # Only known removed-van support adjacent to the visible #70 body.
            native = c.sl(box)
            allowed = scene['hole'][native] & ~scene['keep'][native]
            trim = np.zeros(allowed.shape,np.uint8)
            f.polygon(trim,np.array([[5060,2693],[5156,2698],[5180,2732],[5148,2744],[5061,2727]])-[box[0],box[1]])
            allowed &= trim!=0
            if allowed.any():
                variant = image[native].copy(); variant[allowed] = patch[target][allowed]
                d.write(out/'crops'/'white-rebuild-unverified.png',variant)
                layers.append(('White #70 corner — unverified GPT option', (box,variant,allowed),False))
                white['rebuilt'] = 'hidden review layer; native pixel dimensions match; geometry and overlap unverified'
        else:
            white['rebuilt'] = gen[-1].get('blocked') or gen[-1].get('error') or f"verbatim native image not accepted (exit {gen[-1].get('exit_code')})"
    else:
        white['rebuilt'] = 'blocked by unavailable ChatGPT login or generation budget'
    options.append(white)
    holds['white-70'] = f"Full removal: {white['removed']}. Corner rebuild: {white['rebuilt']}. Kept the visible V1 body in the preview."
    return layers,options,holds


def report(task,out,args,before,after,verdict,history,marks,alternatives,gen,count,vision,elapsed):
    rel = out.name
    initial = Counter(row['type'] for row in before)
    remain = Counter(row['type'] for row in after)
    restored = Counter()
    undone = Counter()
    for row in history:
        for k,v in row['before'].items():
            t = k.split(':')[-1]; limit = c.LIMITS[t]
            if v > limit:
                if row['status']=='fixed' and row['after'][k] <= limit:
                    restored[t] += 1
                if row['status']=='undone':
                    undone[t] += 1
    for k in ('outside','kept','visible_paint','wet_default','unneeded_patch'):
        restored[k] = initial[k]
    successes = sum('observations' in v for v in vision)
    lines = [f'# RE-025 — Fraser correction round {args.round:02}', '',
             '**Review draft.** Native V1 paint and fixtures are back wherever they can be restored without reintroducing removed objects. Unverified details are listed for Berj.', '',
             f'[2048 preview]({rel}/final_2048.jpg) · [Master PNG]({rel}/final_full.png) · [Layered PSD]({rel}/Fraser.psd) · '
             f'[vs incoming]({rel}/before_after_input_2048.jpg) · [vs V1]({rel}/before_after_V1_2048.jpg) · '
             f'[Boxed review]({rel}/needs_berj.jpg) · [Review JSON]({rel}/needs_berj.json)', '',
             f"**Pixel proof:** {verdict['outside']} changed pixels outside the allowed map; {verdict['kept']} changed kept pixels against graded V1. "
             'The decoded lossless PNG and recomposed PSD visible layers were checked pixel-for-pixel. Wet pavement remains in the default.', '',
             f'**Checks:** [`checks.py`]({rel}/checks.py), SHA-256 `{CHECK_HASH}`. Overlap counts for guard tiles are not unique-pixel counts. '
             'Unscored/insufficient-reference checks are holds, not passes. Mandatory V1 restoration enforces the hard fence before ranking optional proposals.', '',
             '| Defect | Found | Cleared by accepted steps | Undone attempts affecting type | Left |','|---|---:|---:|---:|---:|']
    for key in sorted(initial.keys()|remain.keys()):
        lines.append(f'| {key} | {initial[key]} | {restored[key]} | {undone[key]} | {remain[key]} |')
    lines += ['', f"Accepted local patches: **{sum(x['status']=='fixed' for x in history)}**; rejected/undone local attempts: **{sum(x['status']=='undone' for x in history)}**. "
              f'[Attempt ledger]({rel}/defects.json) · [Before]({rel}/defects_before.json) · [After]({rel}/defects_after.json).', '',
              '## Berj’s starting marks', '', '| Area | Outcome | Native crops |', '|---|---|---|']
    for m in marks:
        crops = ' · '.join(f"[{label}]({rel}/crops/{m['crop']}-{label}.png)" for label in ('v1','incoming','final'))
        lines.append(f"| {m['id']} | {m['outcome']}; {m['changed_pixels']:,} pixels differed from incoming. {m['reason'] or ''} | {crops} |")
    lines += ['', '## Runtime and limitations', '',
              f'- {elapsed:.1f} s wall; {count} audited built-in image generations across {len(gen)} CLI generation requests; '
              f'{successes}/{len(vision)} flagged retouch tiles returned valid blind observations. [Vision receipts]({rel}/vision.json).',
              '- Known V1 visible paint is reinstated outside removal holes; hidden-stripe fitting only uses native evidence. A complete row spacing/length inventory, unsupported one-sided and fully hidden stripes, and the occluded hatch geometry require additional source anchors. No aerial projection was used.',
              '- Nearby donors are matched and scored at native scale. Automatic same-row quadrilateral discovery is not implemented; the runner accepts measured rows as input, and did not substitute guessed geometry for this round.',
              '- Rolled-back proposals never change the round master. No visible pixels came from a new unverified GPT layer. The run uses one bounded native master for exact write/recomposition; computations operate on local crops.',
              f'- [Changes, grade, and PSD variants]({rel}/changes.json) · [Marks for future rounds]({rel}/marks.json).', '']
    if gen:
        lines.insert(-1,'- Generation outcomes: '+ '; '.join(f"{g['label']}: {g.get('blocked') or g.get('error') or ('accepted' if g['accepted'] else 'unaccepted CLI receipt')}" for g in gen)+'.')
    if vision and successes != len(vision):
        failure = next(row['blocked'] for row in vision if 'blocked' in row)
        lines.insert(-1,f'- First vision blocker: {failure}. Failed or skipped calls are not treated as visual passes.')
    (task/'report.md' if args.round==1 else out/'report.md').write_text('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('result',type=Path); p.add_argument('--round',type=int,required=True)
    p.add_argument('--marks',type=Path); p.add_argument('--shared',type=Path,default=f.SHARED)
    p.add_argument('--out',type=Path); p.add_argument('--no-vision',action='store_true')
    p.add_argument('--vision-workers',type=int,choices=range(1,9),default=4)
    p.add_argument('--gpt-budget',type=int,choices=range(0,16),default=1)
    p.add_argument('--gpt-fills',action='store_true',help='Allow Codex as third fill option within the budget')
    args = p.parse_args()
    if args.round < 1:
        p.error('--round must be positive')
    args.out = args.out or args.shared/'RE-025'
    extra = f.data(args.marks) if args.marks else {}
    args.extra = extra if isinstance(extra, dict) else {}
    run(args)


if __name__=='__main__':
    main()
