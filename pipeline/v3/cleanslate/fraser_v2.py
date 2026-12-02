"""RE-023: native-scale, masked Fraser asphalt competition and review."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import random
import time

import cv2 as cv
import numpy as np

from pipeline.codex_images import call
from ..lane3.gpt_fill import dump, register
from ..lane5.color import grade
from .fraser import (BASE, SOURCE, CROPS, TARGETS, candidate_masks, coords, dilate,
                     imagery, ink_features, model, preview, project, read_json,
                     strip_inputs, stripe_patch, write)

BENCH = Path('input/fraser/berj_edit.jpg')
GATE_HASH = 'd9acb662d3b7b76bf8500f4499f677353686e7ed7f9daef9d954539d8e5650d7'
GROUPS = {
    'west': [21, 50], 'frontage': [26, 31], 'center': [32, 33, 52, 53, 54, 102, 104, 108],
    'truck': [62, 63, 64, 65, 71], 'corrals': [34, 35, 36, 40, 55, 56, 57, 58, 105],
    'connector': [45, 73], 'foreground': [74],
}
PROMPTS = (
    'Edit image 1 only: replace the magenta silhouettes (including vehicle and person shadows) with empty asphalt matching the adjacent grain, fine cracks, luminance and color. Image 2 is loosely registered aerial evidence for what surface lies underneath, not a texture or color source. Image 3 is the line map for orientation only. Leave the replaced areas free of paint, vehicles, shadows and new objects. Unmarked pixels, framing, scale, and perspective must not change.',
    'Restore only the magenta holes in image 1 with photorealistic unpainted parking-lot asphalt, copying the local appearance and fine pavement detail at the same image depth. Ignore the aerial vehicles in image 2; use it for pavement layout only. The colored skeleton in image 3 is a positional guide and must not appear in the output. No paint, objects, people, vehicles or cast shadows in the holes. Return exactly the crop in image 1 without moving or changing any unmarked pixels.',
)


def slice_box(box):
    x, y, u, v = box
    return np.s_[y:v, x:u]


def mask_box(mask, pad=0):
    x, y, w, h = cv.boundingRect(mask)
    return [max(0, x-pad), max(0, y-pad), min(mask.shape[1], x+w+pad), min(mask.shape[0], y+h+pad)]


def paint_layout(m, base, source, invalid):
    gray, white, yellow = ink_features(base)
    _, source_white, source_yellow = ink_features(source)
    H = np.asarray(m['photo_to_top'])
    inv = np.linalg.inv(H)
    observed, desired = [np.zeros(gray.shape, np.uint8) for _ in range(2)]
    lines = []
    for row in m['rows']:
        group = []
        for line in row['lines']:
            if line['state'] == 'gap':
                continue
            points = project(inv, line['ground'])
            middle = points.mean(axis=0)
            tangent = points[1]-points[0]
            normal = tangent[::-1]*[-1,1]/np.linalg.norm(tangent)
            scale = np.linalg.norm(np.diff(project(H, [middle,middle+normal]), axis=0))/6
            wide = stripe_patch(points, np.clip(1.3/scale, 10, 48), gray.shape)
            if wide is None:
                continue
            sl, a = wide
            evidence = line['evidence']
            warm = 'yellow' in evidence or line['role']=='divider' or row['name'] in ('center_W','center_E')
            ridge = (((white[sl]>=9)&(source_white[sl]>=7)) |
                     (warm & (yellow[sl]>=8)&(source_yellow[sl]>=5))) & (a>0) & (invalid[sl]==0)
            paint = dilate(cv.morphologyEx(ridge.astype(np.uint8)*255, cv.MORPH_CLOSE,
                                          np.ones((3,3), np.uint8)), 2)
            observed[sl] |= paint & (invalid[sl]==0).astype(np.uint8)*255
            color = None
            if ridge.sum()>=12 and line['state']=='visible':
                vals = gray[sl][ridge]
                color = np.median(base[sl][ridge][vals>=np.quantile(vals,.6)], axis=0)
            width = max(2.25, min(9., .32/scale))
            dsl, alpha = stripe_patch(points,width,gray.shape,4)
            desired[dsl] |= alpha
            group.append(dict(points=points, color=color, width=width, warm=warm,
                              row=row['name'], role=line['role'], state=line['state']))
        for i, line in enumerate(group):
            choices = [(abs(i-j), j) for j, k in enumerate(group) if k['color'] is not None]
            if line['color'] is None and choices:
                line['fallback_color'] = group[min(choices)[1]]['color']
        lines.extend(group)
    for line in lines:
        if line['color'] is None:
            choices = [k for k in lines if k['color'] is not None and k['warm']==line['warm']]
            nearest = min(choices, key=lambda k: np.linalg.norm(k['points'].mean(axis=0)-line['points'].mean(axis=0)))
            line['color'] = line.pop('fallback_color', nearest['color'])
    return lines, observed, desired


def prepare(out):
    start = time.monotonic()
    prior, exchange = out.parent/'RE-022', out.parent/'v3/fraser'
    pin = prior/'lot_model_sat.json'
    paths = (BASE, SOURCE, BENCH, pin, prior/'removed.json')
    hashes = {str(p):model.sha(p) for p in paths}
    m = read_json(pin)
    reviews = read_json(exchange/'round3/decisions.json')
    ledger = read_json(prior/'removed.json')['items']
    items = reviews['items']
    target = {i for group in GROUPS.values() for i in group}
    assert TARGETS | {r['id'] for r in ledger if r['status']=='removed'} <= target
    assert reviews['base_sha256']==hashes[str(BASE)] and m['source_sha256']==hashes[str(SOURCE)]
    base, source = model.image(BASE), model.image(SOURCE)
    traces = read_json(exchange/'lane2/paint_traces.json')['elements']
    lot, fixed, protect, occupied, bodies = strip_inputs(exchange,base,m,traces,items)
    hard = fixed | protect
    candidate_input = candidate_masks(base,exchange,items,bodies)
    kept = np.zeros_like(lot)
    active = np.zeros_like(lot)
    folders = out/'masks', out/'gpt', out/'candidates', out/'crops'
    for folder in folders:
        folder.mkdir(exist_ok=True)
    for i, (sl, mask) in candidate_input.items():
        if i not in target:
            kept[sl] |= mask
    masks, boxes = {}, {}
    for i in sorted(target):
        sl, mask = candidate_input[i]
        # Use reviewed object+shadow envelopes for the additional aisle/hatch IDs.
        envelope = exchange/f'round2/lane1/envelope/item_{i}.png'
        if i not in TARGETS and envelope.is_file():
            mask |= model.image(envelope, True)[sl]
        mask = dilate(mask, 5 if i != 65 else 9)
        raw = int(cv.countNonZero(mask))
        conflict = int(((mask>0)&(hard[sl]>0)).sum())
        blocked = hard[sl]|kept[sl]
        mask[blocked!=0] = 0
        b = mask_box(mask, 72)
        write(out/f'masks/{i}.png', mask[slice_box(b)])
        x, y = sl[1].start, sl[0].start
        boxes[str(i)] = dict(box=list(map(int,[b[0]+x,b[1]+y,b[2]+x,b[3]+y])),
                             raw_pixels=raw, protected_overlap=conflict, editable_pixels=int(cv.countNonZero(mask)))
        masks[i] = (sl, mask)
        active[sl] |= mask
    review = base.copy()
    review[active>0] = (0.4*base[active>0]+[125,0,125]).astype(np.uint8)
    for row in ledger:
        if row['id'] in target:
            x,y,_,_ = row['box']
            cv.putText(review,str(row['id']),(x,y),cv.FONT_HERSHEY_SIMPLEX,.85,(30,255,255),2,cv.LINE_AA)
    write(out/'mask_review.jpg', preview(review,2640))
    del review
    lines, observed, desired = paint_layout(m,base,source,hard|occupied|active)
    del source
    serial = [{**l, 'points':l['points'].tolist(),'color':l['color'].tolist()} for l in lines]
    dump(out/'lines.json', serial)
    for filename,img in [('hard',hard),('kept',kept),('lot',lot),('active',active),('observed',observed),('desired',desired)]:
        write(out/f'masks/{filename}.png', img)
    H = np.asarray(m['photo_to_top'])
    dims = base.shape[1::-1]
    satellite = None
    try:
        mosaic = out/'mosaic-working.jpg'
        sat = model.image(mosaic) if mosaic.is_file() else imagery()
        A = np.asarray(m['registration']['matrix_rotated_mosaic_to_model_top'])
        satellite = cv.warpPerspective(cv.rotate(sat,cv.ROTATE_90_COUNTERCLOCKWISE),
                                      np.linalg.inv(H)@np.vstack((A,[0,0,1])), dims)
    except (RuntimeError, OSError) as exc:
        sat_error = str(exc)
    guide = np.zeros_like(base)
    guide[desired!=0] = (40,225,255)
    if satellite is not None:
        sat_overlay = satellite.copy()
        sat_overlay[desired!=0] = (15,240,255)
        write(out/'satellite_lines_working.jpg',preview(sat_overlay,2640))
    plans = {}
    for name, ids in GROUPS.items():
        union = np.zeros_like(active)
        for i in ids:
            sl, mask = masks[i]
            union[sl] |= mask
        a,b,c,d = mask_box(union)
        w,h = 1449,1085
        # Give the sparse foreground enough unchanged background above for registration.
        x = int(np.clip((a+c-w)//2,0,dims[0]-w))
        y = int(np.clip((b+d-h)//2-(145 if name in {'foreground','truck'} else 0),0,dims[1]-h))
        assert x<=a and y<=b and x+w>=c and y+h>=d, (name,(a,b,c,d),(x,y))
        box = [x,y,x+w,y+h]
        sl = slice_box(box)
        folder = out/'gpt'/name
        folder.mkdir(exist_ok=True)
        marked = base[sl].copy()
        marked[union[sl]!=0] = (255,0,255)
        for fname,img in [('marked',marked),('before',base[sl]),('mask',union[sl]),('guide',guide[sl])]:
            write(folder/f'{fname}.png',img)
        if satellite is not None:
            write(folder/'satellite.png',satellite[sl])
        plans[name] = dict(ids=ids,box=box)
    dump(out/'plan.json', dict(groups=plans, targets=boxes, hashes=hashes, satellite=satellite is not None,
                              satellite_error=None if satellite is not None else sat_error,
                              prepare_seconds=time.monotonic()-start))


def generate(out, workers):
    start = time.monotonic()
    plan = read_json(out/'plan.json')
    jobs = list(product(plan['groups'], range(len(PROMPTS))))
    assert len(jobs) <= 28
    if not plan['satellite']:
        dump(out/'gpt_results.json', dict(results=[], seconds=0, calls=0, blocked=plan['satellite_error']))
        return

    def run(job):
        name, variant = job
        folder = out/'gpt'/name
        refs = [folder/f'{f}.png' for f in ('marked','satellite','guide')]
        dest = folder/f'b{variant+1}.png'
        receipt_path = dest.with_suffix('.receipt.json')
        receipt = read_json(receipt_path) if receipt_path.is_file() else call(refs, PROMPTS[variant], dest, timeout=250)
        row = dict(group=name, variant=variant+1, calls=len(receipt['tool_calls']))
        try:
            if not receipt['accepted'] or len(receipt['tool_calls'])!=1 or not receipt['tool_calls'][0]['verbatim']:
                raise ValueError(f'No accepted verbatim output (exit {receipt["exit_code"]}; {receipt["error"]})')
            raw = model.image(dest)
            before = model.image(folder/'before.png')
            # Crop surplus generator pixels, never scale up a smaller plate.
            if any(a<b or a>b+2 for a,b in zip(raw.shape[:2],before.shape[:2])):
                raise ValueError(f'Expected native {before.shape[:2]}; generator returned {raw.shape[:2]}')
            plate, stats = register(before,raw[:before.shape[0],:before.shape[1]],model.image(folder/'mask.png',True))
            path = folder/f'b{variant+1}_registered.png'
            write(path,plate)
            row.update(registered=str(path), registration=stats)
        except (ValueError, OSError, cv.error) as exc:
            row.update(blocked=str(exc))
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run,jobs))
    dump(out/'gpt_results.json',dict(results=rows,seconds=time.monotonic()-start,calls=sum(r['calls'] for r in rows)))


def lab(im):
    return cv.cvtColor(im.astype(np.float32)/255.,cv.COLOR_BGR2Lab)


def as_bgr(im):
    return np.rint(np.clip(cv.cvtColor(im.astype(np.float32),cv.COLOR_Lab2BGR)*255,0,255)).astype(np.uint8)


def hf(l):
    return cv.Laplacian(l.astype(np.float32),cv.CV_32F,ksize=1)


def clean_ground(base, lot, exclusion):
    gray, white, yellow = ink_features(base)
    spread = cv.morphologyEx(gray,cv.MORPH_GRADIENT,np.ones((5,5),np.uint8))
    hsv = cv.cvtColor(base,cv.COLOR_BGR2HSV)
    dark = cv.morphologyEx(gray,cv.MORPH_BLACKHAT,np.ones((17,17),np.uint8))
    # Local variation rejects paint ridges, recent shadows, joints and reflections.
    valid = (lot!=0)&(exclusion==0)&(white<12)&(yellow<12)&(dark<15)&(spread<23)
    valid &= (hsv[...,1]<75)&(gray>87)&(gray<211)
    return valid.astype(np.uint8)


def match_donor(pred, reference, region, ring):
    """Match real asphalt using ring mean, low-band variation and native texture."""
    dst = lab(reference)
    val = lab(pred)
    use = region > 0
    for k in range(3):
        a,b = val[...,k],dst[...,k]
        lo = cv.GaussianBlur(a,(0,0),2.0)
        noise = a-lo
        if k==0:
            blo = cv.GaussianBlur(b,(0,0),2.0)
            detail = np.sqrt(hf(b)[ring].var()/max(.02,hf(a)[use].var()))
            spread = np.clip(blo[ring].std()/max(.1,lo[use].std()),.15,4)
            val[...,k] = (lo-lo[use].mean())*spread+noise*np.clip(detail,.4,3.5)+b[ring].mean()
        else:
            val[...,k] = (a-a[use].mean())*np.clip(b[ring].std()/max(.1,a[use].std()),.3,2.5)+b[ring].mean()
    return as_bgr(val)


def measure(result, base_lab, region, ring, ref_seam, gates):
    res = lab(result)
    depth = cv.distanceTransform(region,cv.DIST_L2,5)
    core = depth>=6
    if core.sum()<40:
        core = depth>=2
    rim = (depth>0)&(depth<=6)
    l = res[...,0]
    ref = base_lab[...,0]
    r_hf, c_hf = (float(hf(a)[s].var()) for a,s in [(ref,ring),(l,core)])
    r_std, c_std = (float(a[s].std()) for a,s in [(ref,ring),(l,core)])
    dark = np.percentile(ref[ring],gates['dark_threshold_reference_percentile'])
    dx = cv.Sobel(depth,cv.CV_32F,1,0,ksize=3)
    dy = cv.Sobel(depth,cv.CV_32F,0,1,ksize=3)
    mag = np.hypot(dx,dy)+1e-6
    xx,yy = np.meshgrid(np.arange(l.shape[1],dtype=np.float32),np.arange(l.shape[0],dtype=np.float32))
    edge = (depth>0)&(depth<=2)&(mag>1)
    outward = cv.remap(res, xx-3*dx/mag, yy-3*dy/mag, cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
    inward = cv.remap(res, xx+3*dx/mag, yy+3*dy/mag, cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
    seam = float(np.percentile(np.linalg.norm(outward[edge]-inward[edge],axis=1),90))
    de = float(np.linalg.norm(res[core].mean(axis=0)-base_lab[ring].mean(axis=0)))
    rim_extra = float(max(0,(l[rim]<dark).mean()-(ref[ring]<dark).mean()))
    core_extra = float(max(0,(l[core]<dark).mean()-(ref[ring]<dark).mean()))
    metrics = dict(laplacian_variance=c_hf,ring_laplacian_variance=r_hf,
                   laplacian_error=abs(c_hf/max(.001,r_hf)-1),delta_e=de,
                   luminance_std=c_std,ring_luminance_std=r_std,
                   luminance_std_error=abs(c_std/max(.001,r_std)-1), boundary_p90_lab_step=seam,
                   boundary_limit=max(gates['boundary_normal_lab_step_min_limit'],ref_seam*gates['boundary_normal_lab_step_p90_max_ratio']),
                   dark_rim_excess=rim_extra,dark_core_excess=core_extra,
                   ring_pixels=int(ring.sum()),core_pixels=int(core.sum()))
    limits = dict(laplacian_error=gates['laplacian_variance_relative_error_max'],delta_e=gates['delta_e_76_max'],
                  luminance_std_error=gates['luminance_std_relative_error_max'],boundary_p90_lab_step=metrics['boundary_limit'],
                  dark_rim_excess=gates['dark_rim_excess_fraction_max'],dark_core_excess=gates['dark_interior_excess_fraction_max'])
    ratios = {k:metrics[k]/v for k,v in limits.items()}
    fail = [k for k,v in ratios.items() if v>1.]
    if ring.sum()<gates['minimum_ring_samples']:
        fail.append('insufficient_lit_asphalt')
    return dict(**metrics, passes=not fail, failures=fail, normalized_score=sum(ratios.values()),
                exceedance=sum(max(0,r-1) for r in ratios.values()))


def donor_options(base, valid, H, box, region):
    """Search same-depth shifts in metric ground space; sample composed warp once."""
    x,y,u,v = box
    h,w = region.shape
    local = H @ np.array([[1,0,x],[0,1,y],[0,0,1.]])
    inv = np.linalg.inv(H)
    ys,xs = np.where(cv.dilate(region,np.ones((7,7),np.uint8))>0)
    points = np.column_stack((xs[::17],ys[::17]))
    tg = project(local,points)
    shifts = [(dx,dy) for dy in [0,-24,24,-50,50,-90,90,-150,150,-245,245,-355,355,-500,500]
              for dx in list(range(-1600,0,42))+list(range(42,1600,42))]
    choices = []
    for dx,dy in shifts:
        trial = coords(project(inv,tg+[dx,dy]))
        sx,sy = trial.T
        inside = (sx>=2)&(sx<base.shape[1]-2)&(sy>=2)&(sy<base.shape[0]-2)
        coverage = (valid[sy[inside],sx[inside]]!=0).sum()/len(points)
        choices.append((coverage-.000065*abs(dy)-.000013*abs(dx), coverage, dx,dy))
    shortlist = []
    for _,cov,dx,dy in sorted(choices,reverse=True):
        if any((dx-a)**2+(dy-b)**2<105**2 for a,b in shortlist):
            continue
        shortlist.append((dx,dy))
        matrix = inv @ np.array([[1,0,dx],[0,1,dy],[0,0,1.]]) @ local
        flags = cv.WARP_INVERSE_MAP
        pred = cv.warpPerspective(base,matrix,(w,h),flags=flags|cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT)
        donor_good = cv.warpPerspective(valid,matrix,(w,h),flags=flags|cv.INTER_NEAREST)
        yield pred, donor_good, dict(ground_shift_px=[dx,dy],sampled_clean_fraction=cov)
        if len(shortlist)==8:
            break


def quilt_asphalt(options, region, seed):
    """Blend overlapping clean donor tiles where no contiguous translation fits."""
    rng = np.random.default_rng(seed)
    texture = []
    for size in (30,18,10):
        step = round(size*.70)
        for im,valid,_ in options:
            sums = cv.boxFilter(valid.astype(np.float32),-1,(size,size),anchor=(0,0),borderType=cv.BORDER_CONSTANT)
            ys,xs = np.where(sums[:im.shape[0]-size+1:5,:im.shape[1]-size+1:5]>.98)
            for y,x in zip(ys[:1600]*5,xs[:1600]*5):
                texture.append(im[y:y+size,x:x+size].astype(np.float32))
        if texture:
            break
    else:
        return None
    h,w = region.shape
    canvas = np.zeros((h+size,w+size,3),np.float32)
    weights = np.zeros_like(canvas[...,:1])
    ramp = np.minimum(np.minimum(np.arange(size)+1, size-np.arange(size))/(size-step+1),1)
    alpha = (ramp[:,None]*ramp[None,:])[...,None].astype(np.float32)
    for y in range(0,h,step):
        for x in range(0,w,step):
            tile = texture[rng.integers(len(texture))]
            tile = tile-tile.mean(axis=(0,1))+128.
            canvas[y:y+size,x:x+size] += tile*alpha
            weights[y:y+size,x:x+size] += alpha
    return np.rint(np.clip(canvas[:h,:w]/weights[:h,:w],0,255)).astype(np.uint8)


def directional_strip(base, canvas, lines, observed, desired, blocked, active):
    gray = cv.cvtColor(base,cv.COLOR_BGR2GRAY)
    cracks = cv.morphologyEx(gray,cv.MORPH_BLACKHAT,np.ones((9,9),np.uint8))>=14
    strip = (observed>0)&(desired<200)&(blocked==0)&(active==0)&~cracks
    changed = np.zeros_like(observed)
    for line in lines:
        sl,a = stripe_patch(line['points'],52,gray.shape)
        yy,xx = np.where(strip[sl] & (a>0) & (changed[sl]==0))
        if not len(xx):
            continue
        x,y = xx+sl[1].start, yy+sl[0].start
        d = np.diff(np.asarray(line['points']),axis=0)[0]
        n = d[::-1]*[-1,1]/np.linalg.norm(d)
        assigned = np.zeros(len(x),bool)
        for offset in (5,-5,8,-8,12,-12,17,-17,23,-23,31,-31):
            xs = np.clip(x+round(offset*n[0]),0,gray.shape[1]-1)
            ys = np.clip(y+round(offset*n[1]),0,gray.shape[0]-1)
            ok = (~assigned)&(observed[ys,xs]==0)&(desired[ys,xs]==0)&(blocked[ys,xs]==0)&(active[ys,xs]==0)
            canvas[y[ok],x[ok]] = base[ys[ok],xs[ok]]
            assigned |= ok
        changed[y[assigned],x[assigned]] = 255
    return changed, int((strip & (changed==0)).sum())


def restripe(base, canvas, lines, observed, desired, blocked, active):
    stripped, strip_hold = directional_strip(base,canvas,lines,observed,desired,blocked,active)
    draw_mask = np.zeros_like(observed)
    for line in lines:
        sl,a = stripe_patch(line['points'],line['width'],observed.shape,4)
        a[blocked[sl]!=0] = 0
        surface = canvas[sl].astype(np.float32)
        grain = surface-cv.GaussianBlur(surface,(0,0),1.3)
        alpha = a[...,None]*(.91/255.)
        color = np.asarray(line['color']) + np.clip(grain,-15,10)*.82
        canvas[sl] = np.rint(np.clip(surface*(1-alpha)+color*alpha,0,255)).astype(np.uint8)
        draw_mask[sl] |= a
    return stripped, draw_mask, strip_hold


def fixture_pass(base, canvas, hard, active, plan):
    """Keep native pole pixels; continue measured wire spans over the fills."""
    out_mask = np.zeros_like(active)
    for name, wires in (
        ('truck',
         [([(210,431),(1448,672)],1.8,-23), ([(210,451),(1448,727)],1.8,-29),
          ([(3,581),(1447,967)],1.8,-28), ([(1,646),(355,803),(1448,1080)],2.5,-36),
          ([(0,707),(1045,1084)],2.8,-42)]),
        ('foreground',
         [([(0,957),(1447,350)],2.0,65), ([(5,1084),(1448,478)],2.0,56),
          ([(2,529),(1448,849)],1.5,-32), ([(2,555),(1448,876)],1.6,-44),
          ([(3,582),(1448,903)],2.2,-46), ([(3,664),(1448,998)],2.6,-53),
          ([(805,587),(1391,838)],1.3,-40)]),
    ):
        gx,gy,_,_ = plan['groups'][name]['box']
        if name=='foreground':
            # The car spans the edge of a sidewalk. The asphalt score is not
            # a pavement classifier; carry the native curb through this hole
            # using the continuous sidewalk segment to its right.
            patch = np.s_[gy:gy+1085,gx:gx+1449]
            yy,xx = np.indices((1085,1449),dtype=np.float32)
            edge = .237*xx+483
            weight = np.clip((edge+14-yy)/10,0,1)
            weight *= (active[patch]>0)&(hard[patch]==0)
            dx = 223.
            replacement = cv.remap(base[patch],xx+dx,yy+dx*.237,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT)
            canvas[patch] = np.rint(canvas[patch]*(1-weight[...,None])+replacement*weight[...,None]).astype(np.uint8)
        for points,w,level in wires:
            for p,q in zip(points,points[1:]):
                sl,alpha = stripe_patch(np.asarray([p,q])+[gx,gy],w,active.shape,4)
                alpha[(active[sl]==0)|(hard[sl]!=0)] = 0
                pix = canvas[sl].astype(np.float32) + alpha[...,None]*(level/255.)
                canvas[sl] = np.rint(np.clip(pix,0,255)).astype(np.uint8)
                out_mask[sl] |= alpha
    return out_mask


def pole_keep_and_track_override(hard, plan):
    # In RE-022 the hand-projected wire mask runs through truck body/shadow;
    # remove those *predicted* tracks inside this footprint and redraw them.
    # Keep traced pole and lamp pixels in their native frame.
    x,y,_,_ = plan['groups']['truck']['box']
    wire_margin = np.zeros_like(hard)
    for pts in [[(1460,2650),(2298,2901),(2960,3095),(4150,3570),(5279,3857)],
                [(1460,2672),(2323,2936),(2990,3133),(4150,3628),(5279,3904)]]:
        cv.polylines(wire_margin,[coords(pts)],False,255,3)
    s = np.s_[2785:3025,2210:2775]
    hard[s][wire_margin[s]!=0] = 0
    # The coarse center-pole hold included pieces of the blue pickup and SUV.
    # Tighten it only where the truck crop shows an unambiguous shaft.
    hard[y+220:y+609,x+728:x+820] = 0
    for name, polys in [('truck',[[(758,219),(768,218),(778,589),(773,595)],
                                    [(724,208),(742,202),(764,201),(771,207),(770,216),(760,219),(749,212),(723,217)]]),
                        ('foreground',[[(696,444),(716,442),(676,1084),(651,1084)]])]:
        a,b,_,_ = plan['groups'][name]['box']
        cv.fillPoly(hard,[coords(np.asarray(p)+[a,b]) for p in polys],255)


def assemble(out):
    start = time.monotonic()
    prior = out.parent/'RE-022'
    gates = read_json(out/'gates.json')
    plan = read_json(out/'plan.json')
    m = read_json(prior/'lot_model_sat.json')
    H = np.asarray(m['photo_to_top'])
    base = model.image(BASE)
    hard, kept, lot, active, observed, desired = [model.image(out/f'masks/{f}.png',True)
        for f in ('hard','kept','lot','active','observed','desired')]
    old_hard = hard.copy()
    pole_keep_and_track_override(hard,plan)
    # Recover only explicitly cleared legacy track pixels surrounded by a fill.
    recovered = ((old_hard!=0)&(hard==0)&(dilate(active,20)!=0)).astype(np.uint8)*255
    active |= recovered
    active[(hard|kept)!=0] = 0
    blocked = hard|kept|cv.bitwise_not(lot)
    reference = clean_ground(base,lot,hard|kept|dilate(active,5)|dilate(observed,4)|dilate(desired,4))
    # The foreground travel lane is outside the parking polygon but is pavement.
    street = np.zeros_like(lot)
    cv.fillPoly(street,[np.array([[3150,3035],[4890,3350],[4860,3550],[3030,3200]])],255)
    street_ref = clean_ground(base,street,hard|kept|dilate(active,5))
    gpt = read_json(out/'gpt_results.json') if (out/'gpt_results.json').exists() else dict(results=[],calls=0,seconds=0)
    canvas = base.copy()
    scores, winners = [], {}
    for name, group in plan['groups'].items():
        folder = out/'candidates'/name
        folder.mkdir(exist_ok=True)
        ids = group['ids']
        gx,gy,gu,gv = group['box']
        grouped = model.image(out/f'gpt/{name}/mask.png',True).copy()
        if name in ('truck','center'):
            support = dilate(grouped,20)
            grouped |= recovered[gy:gv,gx:gu] & support
        grouped &= active[gy:gv,gx:gu]
        plates = [(f'B{r["variant"]}',model.image(Path(r['registered']))) for r in gpt['results']
                  if r['group']==name and 'registered' in r]
        # Merge mask fragments separated by small hard-keep islands. The bridge
        # only groups candidates; it does not authorize additional edit pixels.
        n, labels, stats, _ = cv.connectedComponentsWithStats(dilate(grouped,10))
        for j in range(1,n):
            a,b,w,h,_ = stats[j]
            comp = ((labels==j)&(grouped!=0)).astype(np.uint8)*255
            slg = np.s_[max(0,b-72):min(gv-gy,b+h+72),max(0,a-72):min(gu-gx,a+w+72)]
            x,y = gx+slg[1].start,gy+slg[0].start
            u,v = gx+slg[1].stop,gy+slg[0].stop
            box = list(map(int,[x,y,u,v]))
            sl = slice_box(box)
            region = comp[slg]
            dist = cv.distanceTransform((region==0).astype(np.uint8),cv.DIST_L2,5)
            lower,upper = gates['ring_distance_px']
            src = base[sl]
            valid = street_ref if name=='foreground' else reference
            ring = (valid[sl]!=0)&(dist>=lower)&(dist<=upper)
            if ring.sum()<gates['minimum_ring_samples']:
                ring = (valid[sl]!=0)&(dist>=lower)
            if not ring.any():
                raise ValueError(f'No suitable asphalt samples for {name}/{j}')
            L = lab(src)
            ref_step = np.linalg.norm(L[:,6:]-L[:,:-6],axis=2)
            pair = ring[:,6:] & ring[:,:-6]
            ref_seam = float(np.percentile(ref_step[pair],90)) if pair.any() else 2.
            # Smoothstep feather, contained within the generous external mask.
            alpha = np.minimum(cv.distanceTransform(region,cv.DIST_L2,5)/4.,1)[...,None]
            alpha = alpha**2*(3-2*alpha)
            entries = []
            component_ids = []
            global_component = np.s_[y:v,x:u]
            for i in ids:
                ib = plan['targets'][str(i)]['box']
                ix,iy,iu,iv = ib
                x0,y0,u0,v0 = max(x,ix),max(y,iy),min(u,iu),min(v,iv)
                if x0<u0 and y0<v0:
                    im = model.image(out/f'masks/{i}.png',True)
                    if np.any(im[y0-iy:v0-iy,x0-ix:u0-ix]&region[y0-y:v0-y,x0-x:u0-x]):
                        component_ids.append(i)
            slug = f'{j:02}-'+'-'.join(map(str,component_ids))
            def evaluate(label, pred, meta):
                img = np.rint(src*(1-alpha)+pred*alpha).astype(np.uint8)
                stat = measure(img,L,region,ring,ref_seam,gates)
                path = folder/f'{slug}_{label}.png'
                write(path,img)
                entries.append(dict(label=label,path=str(path.relative_to(out)),**meta,**stat))
            options = list(donor_options(base,valid,H,box,region))
            options_for_quilt = options+[(src,valid[sl],{})]
            for k,(pred,coverage,receipt) in enumerate(options,1):
                bad = (coverage==0)&(region>0)
                if bad.any():
                    # Reject contaminated asphalt features by quilting those parts,
                    # rather than importing an object, marking, or shadow.
                    fallback = quilt_asphalt(options_for_quilt,region,47*j+k)
                    if fallback is None:
                        continue
                    weight = cv.GaussianBlur(dilate(bad.astype(np.uint8),3).astype(np.float32),(0,0),1.3)[...,None]
                    matched = match_donor(fallback,src,region,ring)
                    good = (coverage!=0)&(region>0)
                    if good.sum()<40:
                        continue
                    pred = match_donor(pred,src,good.astype(np.uint8),ring)
                    pred = np.rint(pred*(1-weight)+matched*weight).astype(np.uint8)
                    receipt['quilt_fraction'] = float(bad.sum()/cv.countNonZero(region))
                else:
                    pred = match_donor(pred,src,region,ring)
                evaluate(f'A{k}',pred,receipt)
            for k in range(2):
                quilt = quilt_asphalt(options_for_quilt,region,738+k+137*j)
                if quilt is not None:
                    evaluate(f'C{k+1}',match_donor(quilt,src,region,ring),dict(method='overlapping clean asphalt tiles'))
            for label,plate in plates:
                evaluate(label,plate[slg],dict(method='registered native GPT'))
                evaluate(label+'-match',match_donor(plate[slg],src,region,ring),dict(method='registered native GPT, ring matched'))
            if not entries:
                raise ValueError(f'No usable donor or GPT candidates: {name}/{slug}, {box}')
            winner = min(entries,key=lambda r:(not r['passes'],r['exceedance'],r['normalized_score']))
            pred = model.image(out/winner['path'])
            changed = region>0
            canvas[global_component][changed] = pred[changed]
            row = dict(group=name,component=slug,ids=component_ids,box=box,winner=winner,candidates=entries)
            scores.append(row)
            for i in component_ids:
                winners.setdefault(i,[]).append(row)
            prefix = out/'crops'/f'{name}_{slug}'
            write(prefix.with_name(prefix.name+'_before.png'),src)
            write(prefix.with_name(prefix.name+'_filled.png'),pred)
    assert set(winners)=={int(i) for i in plan['targets']}
    lines = read_json(out/'lines.json')
    stripped, draw, strip_hold = restripe(base,canvas,lines,observed,desired,blocked,active)
    fixture_draw = fixture_pass(base,canvas,hard,active,plan)
    canvas[hard!=0] = base[hard!=0]
    diff = np.any(canvas!=base,axis=2)
    assert not np.any(diff & ((hard!=0)|((active|draw|stripped)==0)))
    im = grade(canvas,6)
    im[(hard|kept)!=0] = base[(hard|kept)!=0]
    assert np.array_equal(im[hard!=0],base[hard!=0])
    overlay = im.copy()
    overlay[draw!=0] = (40,235,255)
    sat = out/'satellite_lines_working.jpg'
    views = [preview(overlay,2640)]
    if sat.exists():
        views.append(model.image(sat))
    montage = np.vstack(views)
    cv.putText(montage,'Native result + line geometry',(30,50),0,1,(255,255,255),2,cv.LINE_AA)
    if len(views)==2:
        cv.putText(montage,'Warped imagery: Esri, Maxar, Earthstar Geographics, GIS User Community',
                   (30,views[0].shape[0]+50),0,1,(255,255,255),2,cv.LINE_AA)
    write(out/'lines_overlay.jpg',montage)
    write(out/'final_full.png',im)
    write(out/'final_2048.jpg',preview(im))
    write(out/'before_after_2048.jpg',np.hstack((preview(base,1024),preview(im,1024))))
    for row in scores:
        write(out/'crops'/f'{row["group"]}_{row["component"]}_final.png',im[slice_box(row['box'])])
    ledger = read_json(prior/'removed.json')['items']
    for r in ledger:
        i = r['id']
        if i in winners:
            r.update(status='fill_applied',reason='aggressive best candidate; review protected overlaps and semantic residues',
                     components=[v['component'] for v in winners[i]], mask=plan['targets'][str(i)],
                     touch_up=any(not v['winner']['passes'] for v in winners[i]))
        else:
            r.update(reason='Not in removal group; '+r['reason'])
    dump(out/'removed.json',dict(items=ledger, changed_pregrade_px=int(diff.sum()),
                                 protected_px=int(cv.countNonZero(hard)),fill_px=int(cv.countNonZero(active)),
                                 stripped_px=int(cv.countNonZero(stripped)),strip_hold_px=strip_hold,
                                 line_count=len(lines), paint_px=int(cv.countNonZero(draw)),
                                 reconstructed_wire_px=int(cv.countNonZero(fixture_draw))))
    dump(out/'scores.json',dict(gate_sha256=GATE_HASH,clusters=scores,gpt=gpt,
                                prepare_seconds=plan['prepare_seconds'],assemble_seconds=time.monotonic()-start))
    assert all(model.sha(Path(p))==s for p,s in plan['hashes'].items())


def benchmark(out):
    prior = out.parent/'RE-022'
    selected = model.image(prior/'clean_slate_full.png')
    raw = model.image(SOURCE)
    hand = model.image(BENCH)
    final = model.image(out/'final_full.png')
    if any(v.shape!=raw.shape for v in (selected,hand,final)):
        raise ValueError('Benchmark inputs have differing native frames')
    rng = random.Random(2304)
    rows, key, metrics = [], [], []
    for name in ('garbage_truck','center_rows','corral','savvy_end','hungry_howies'):
        x,y,u,v = CROPS[name]
        p = prior/f'attempt_{name}.png'
        if name=='center_rows':
            y = 2140  # exact rollback boundary; evaluate only pre-rollback pixels in this panel
        sl = slice_box([x,y,u,v])
        earlier = model.image(p) if p.exists() else selected[sl]
        if name=='center_rows':
            earlier = earlier[y-CROPS[name][1]:]
        # Howie's intersects rollback in a narrow east strip. Trim that strip so
        # retained RE-022 pixels are exactly its pre-rollback version here.
        if name=='hungry_howies':
            u = 2120
            sl = slice_box([x,y,u,v])
            earlier = selected[sl]
        assert earlier.shape==raw[sl].shape
        cells = [('Original',raw[sl]),('Berj',hand[sl]),('RE-022 attempt',earlier),('RE-023',final[sl])]
        rng.shuffle(cells)
        anchor = lab(raw[sl]); lap0 = float(hf(anchor[...,0]).var()); mu = anchor.mean(axis=(0,1))
        tiles = []
        for col,(label,img) in enumerate(cells,1):
            l = lab(img); lap = float(hf(l[...,0]).var())
            metrics.append(dict(region=name,source=label,box=[x,y,u,v],laplacian_variance=lap,
                                sharpness_ratio=lap/lap0,mean_lab=l.mean(axis=(0,1)).tolist(),
                                delta_e_vs_original=float(np.linalg.norm(l.mean(axis=(0,1))-mu))))
            tile = np.full((365,500,3),26,np.uint8)
            w = min(490,round(img.shape[1]*330/img.shape[0]))
            sm = preview(img,w)
            tile[27:27+sm.shape[0],(500-w)//2:(500-w)//2+w] = sm
            cv.putText(tile,f'{len(rows)+1}{chr(64+col)}',(10,21),0,.56,(215,215,215),1,cv.LINE_AA)
            tiles.append(tile)
        key.append(f'{len(rows)+1} {name}: '+', '.join(f'{chr(65+i)} = {label}' for i,(label,_) in enumerate(cells)))
        rows.append(np.hstack(tiles))
    write(out/'vs_berj_sheet.jpg',np.vstack(rows))
    (out/'vs_berj_key.txt').write_text('\n'.join(key)+'\n')
    dump(out/'benchmark_scores.json',metrics)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('stage', choices=['prepare','generate','assemble','benchmark'])
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    cv.setNumThreads(2)
    if model.sha(a.out/'gates.json')!=GATE_HASH:
        raise ValueError('RE-023 gate bytes changed')
    if a.stage=='generate':
        generate(a.out.resolve(), a.workers)
    else:
        {'prepare':prepare,'assemble':assemble,'benchmark':benchmark}[a.stage](a.out.resolve())


if __name__=='__main__':
    main()
