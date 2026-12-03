"""One-photo, CPU-only RE-026 center-row treatment and per-object audit."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ..yardstick.fakehole import dil, lab_l, paint, tone_from_surroundings
from ..yardstick.metrics import real_score
from .rowfit import fit_row, warp_stalls

ROI = (1700, 2100, 3500, 3200)
X, Y, XE, YE = ROI
IDS = (65, 108, 32, 33, 102, 104, 53, 52, 54, 63, 64, 62, 71)
MUST = {65, 108}
POLE = [(2537, 2320), (2548, 2321), (2551, 2678), (2545, 2694), (2543, 2664)]
HATCH = [(2406, 2965), (2787, 2880), (2800, 3072)]
# Start/end leads come from a native V1 grid (no inferred aerial positions).
STUBS = [
    ('stall-rear1', (2415, 2273), (2750, 2248), 1, 'two'),
    ('stall-rear2', (2417, 2304), (2754, 2271), 1, 'two'),
    ('stall-rear3', (2418, 2332), (2758, 2300), 1, 'two'),
    ('stall-under-blue', (2354, 2486), (2768, 2429), 1, 'two'),
    ('row-spine', (2573, 2254), (2548, 2644), 1, 'two'),
    ('stall-truck-north', (2316, 2759), (2780, 2662), 1, 'one-right'),
    ('stall-truck-mid', (2297, 2815), (2780, 2711), 1, 'one-right'),
    ('stall-truck-south', (2270, 2871), (2784, 2765), 1, 'two'),
    ('stall-truck-last', (2281, 2932), (2786, 2819), 1, 'two'),
    ('hatch-upper-edge', (2406, 2965), (2786, 2883), 1, 'one-right'),
    ('hatch-lower-edge', (2280, 2931), (2794, 3067), 1, 'two'),
    ('hatch-diagonal-1', (2720, 2897), (2788, 2921), 1, 'one-right'),
    ('hatch-diagonal-2', (2620, 2914), (2791, 2987), 1, 'one-right'),
    ('hatch-diagonal-3', (2510, 2927), (2794, 3045), 1, 'one-right'),
    ('wire-upper-a', (2110, 2531), (3050, 2737), -1, 'two'),
    ('wire-upper-b', (2110, 2550), (3050, 2757), -1, 'two'),
    ('wire-lower-a', (2190, 2869), (3140, 3117), -1, 'two'),
    ('wire-lower-b', (2190, 2888), (3110, 3147), -1, 'two'),
    ('wire-lower-c', (2190, 2913), (3070, 3155), -1, 'two'),
]


def poly(shape, points):
    a = np.zeros(shape, np.uint8)
    cv2.fillPoly(a, [np.asarray(points, np.int32) - (X, Y)], 1)
    return a.astype(bool)


def smooth(a, sigma):
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), sigma)


def load_objects(root, image, pole):
    data = json.loads((root / 'items.json').read_text())
    objects = {}
    original = lab_l(image)
    for row in data:
        id_ = row['id']
        if id_ not in IDS:
            continue
        def load(key):
            a = cv2.imread(str(root / row[key]), cv2.IMREAD_GRAYSCALE)
            if a is None or a.shape != (3956, 5280):
                raise ValueError(f'bad mask {id_} {key}')
            return a[Y:YE, X:XE] > 0
        raw = load('body')
        envelope = load('envelope')
        body = dil(raw, 1)
        shadow = envelope & ~dil(raw, row['grow_px'])
        if id_ == 65:
            # Trim narrow body/tire residues using near-outline native color.
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            near = dil(raw, 5)
            green = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 93) & (hsv[..., 1] >= 63)
            body |= near & (green | (original < 25)) & (np.arange(raw.shape[0])[:, None]+Y < 2965)
            apron = poly(body.shape, [(2396, 2910), (2370, 2932), (2367, 2974), (2420, 2986),
                                      (2481, 3002), (2528, 2978), (2555, 2942), (2511, 2930)])
            shadow |= apron & (original < 49)
            shadow |= dil(raw, 9) & ~body & (original < 30) & (np.arange(raw.shape[0])[:, None]+Y >= 2790)
        if id_ == 108:
            body |= poly(body.shape, [(2686, 2395), (2695, 2393), (2698, 2405), (2695, 2407), (2685, 2406)])
            shadow |= poly(body.shape, [(2671, 2399), (2687, 2398), (2695, 2407), (2669, 2408)]) & (original < 53)
        if id_ == 63:
            # The original SAM outline is split by the foreground pole.
            body |= poly(body.shape, [(2549, 2590), (2566, 2606), (2574, 2620), (2576, 2641), (2572, 2656),
                                      (2555, 2662), (2548, 2652)])
        objects[id_] = {'label': row['class'], 'body': body & ~pole, 'shadow': shadow & ~body & ~pole}
    if set(objects) != set(IDS):
        raise ValueError('incomplete center-row inventory')
    all_bodies = np.logical_or.reduce([o['body'] for o in objects.values()])
    for o in objects.values():
        o['shadow'] &= ~all_bodies
    return objects


def line_profiles(image, blocked):
    """Re-fit seeded stubs and estimate their own normal BGR residual profiles."""
    l = lab_l(image)
    ridge = l - smooth(l, 3.0)
    safe = ~dil(blocked, 5)
    profiles = []
    for label, start, end, polarity, kind in STUBS:
        start, end = np.asarray([start, end], np.float64) - (X, Y)
        vec = end-start
        normal = np.array([-vec[1], vec[0]]) / np.linalg.norm(vec)
        t = np.linspace(0, 1, int(np.linalg.norm(vec))+1)
        xy = start+vec*t[:, None]
        # Keep fits local to each visible end. Never vote on blocked pixels.
        obs = []
        radius = 7 if polarity < 0 else 8
        offsets = np.arange(-radius, radius+1)
        c = np.rint(xy[None, :, :] + offsets[:, None, None]*normal).astype(int)
        v = c[..., 0].clip(0, image.shape[1]-1)
        w = c[..., 1].clip(0, image.shape[0]-1)
        votes = np.where(safe[w, v], np.clip(polarity*ridge[w, v], 0, 12), 0)
        for start_t in np.linspace(0, .90, 10):
            if kind == 'one-right' and start_t < .6:
                continue
            ix = (t >= start_t) & (t < start_t+.1)
            proj = votes[:, ix].mean(axis=1)
            best = int(proj.argmax())
            if proj[best] > (1.5 if polarity > 0 else 1.15):
                obs.append((t[ix].mean(), offsets[best], proj[best]))
        if len(obs) < 2:
            continue
        tt, shift, weight = np.array(obs).T
        left, right = bool(tt.min()<.4), bool(tt.max()>.6)
        if kind == 'two' and not (left and right):
            continue
        # Use weighted consensus: resist a strong crossing crack pulling a fit.
        best_mask, best_weight = None, -1.
        for i in range(len(tt)):
            for j in range(i+1, len(tt)):
                if abs(tt[i]-tt[j]) < .09:
                    continue
                m = (shift[j]-shift[i])/(tt[j]-tt[i]); b = shift[i]-m*tt[i]
                if max(abs(b), abs(m+b)) > radius+5:
                    continue
                use = np.abs(shift-(m*tt+b)) <= 2.5
                if kind == 'two' and not (np.any(tt[use]<.4) and np.any(tt[use]>.6)):
                    continue
                if weight[use].sum() > best_weight:
                    best_mask, best_weight = use, weight[use].sum()
        if best_mask is None:
            continue
        coeff = np.polyfit(tt[best_mask], shift[best_mask], 1, w=weight[best_mask])
        xy += np.polyval(coeff, t)[:, None]*normal
        center = np.rint(xy).astype(int)
        q = np.rint(xy[None] + np.arange(-6, 7)[:, None, None]*normal).astype(int)
        qx = q[..., 0].clip(0, image.shape[1]-1); qy = q[..., 1].clip(0, image.shape[0]-1)
        contrast = ridge[center[:, 1].clip(0, image.shape[0]-1), center[:, 0].clip(0, image.shape[1]-1)]*polarity
        ok = safe[qy, qx].all(axis=0) & (contrast > (1.3 if polarity > 0 else 1.1))
        if ok.sum() < 12:
            continue
        # Actual observed line pixels relative to the two nearby shoulders.
        if polarity < 0:
            # Rectify the wire's high-frequency minimum before cloning it.
            # Subpixel drift of an unrectified strip is enough to erase it.
            core = ridge[qy[4:9, ok], qx[4:9, ok]]
            align = core.argmin(axis=0)-2
            q = np.rint(xy[ok][None] + (np.arange(-6, 7)[:, None]+align[None])[:, :, None]*normal).astype(int)
            sx = q[..., 0].clip(0, image.shape[1]-1)
            sy = q[..., 1].clip(0, image.shape[0]-1)
            valid = safe[sy, sx].all(axis=0)
            if valid.sum() < 12:
                continue
            samples = image[sy[:, valid], sx[:, valid]].astype(np.float32)
        else:
            samples = image[qy[:, ok], qx[:, ok]].astype(np.float32)
        shoulders = np.median(samples[[0,1,-2,-1]], axis=0)
        residual = samples-shoulders[None]
        # Preserve the source-observed cross-section and subtle along-wire variation.
        residual = np.clip(residual, 0, 45) if polarity > 0 else np.clip(residual, -55, 0)
        residual[[0,-1]] = 0
        profiles.append((label, xy, normal, residual, polarity, tt[best_mask].round(2).tolist()))
    return profiles


def texture(image, exclude, holes):
    """Pick same-row asphalt samples, rejecting paint, fixtures and blotch outliers."""
    ys, xs = np.where(holes)
    l = lab_l(image)
    high = image.astype(np.float32) - smooth(image, 5)
    low_bad = np.abs(smooth(l, 2) - smooth(l, 12)) > 3.0
    bad = dil(exclude | paint(l) | low_bad, 6)
    edt = cv2.distanceTransform((~bad).astype(np.uint8), cv2.DIST_L2, 5)
    detail = np.zeros((len(xs), 3), np.float32)
    todo = np.ones(len(xs), bool)
    # Worn but unpainted asphalt strips on each side of the targeted row.
    for left, right in [(2850, 2980), (2150, 2265), (2940, 3140), (2050, 2250)]:
        for offset in (0, 47, 23, 79, 13):
            phase = (xs+X+offset) % (2*(right-left))
            sx = left-X + np.minimum(phase, 2*(right-left)-phase)
            use = todo & (edt[ys, sx] >= 4)
            detail[use] = np.clip(high[ys[use], sx[use]] * 1.25, -14, 12)
            todo[use] = False
    # If the translated strips run out, use the same-depth clean pixel
    # nearest the trial donor; changes in depth would alter grain size.
    for y in np.unique(ys[todo]):
        use = np.flatnonzero(todo & (ys == y))
        clean = np.flatnonzero((edt[y] >= 2) & (np.arange(image.shape[1])+X >= 2840)
                               & (np.arange(image.shape[1])+X <= 3140))
        if len(clean):
            sx = clean[(xs[use]*43+y*11) % len(clean)]
            detail[use] = np.clip(high[y, sx] * 1.25, -14, 12)
            todo[use] = False
    return detail, int(todo.sum())


def brighten(image, shadow, all_bad, trace):
    if not shadow.any():
        return image.copy(), None
    # Separate inner and outer edge samples; exclude paint, wires and the body.
    safe = ~(dil(all_bad, 3) | dil(trace, 3) | dil(paint(lab_l(image)), 3))
    inside = shadow & safe & ~dil(~shadow, 1)
    outside = dil(shadow, 11) & ~dil(shadow, 3) & safe
    if min(inside.sum(), outside.sum()) < 12:
        return image.copy(), None
    l = lab_l(image)
    a, b = np.median(l[inside]), np.median(l[outside])
    if b-a < 1:
        return image.copy(), None
    gain = float(np.clip(b/max(a, 10), 1, 3.5))
    s = shadow.astype(np.uint8)
    ramp = np.maximum(smooth(s, 1.1), np.minimum(cv2.distanceTransform(s, cv2.DIST_L2, 5)/2.1, 1))
    weights = smooth(shadow, 2.5)
    low = smooth(l*shadow, 2.5) / np.maximum(weights, 1e-5)
    # Lift the illumination layer, leaving original wire/paint detail in place.
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    # Lift local shadows to the sampled pavement ceiling. Avoid amplifying
    # high-frequency donor detail, and avoid bright halos on already-lit rim pixels.
    correction = np.minimum(low*(gain-1), np.maximum(0, b-low))
    lab[..., 0] = np.clip(lab[..., 0] + correction*ramp*2.55, 0, 255).astype(np.uint8)
    out = image.copy()
    out[shadow] = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[shadow]
    return out, {'gain_L': gain, 'inside_n': int(inside.sum()), 'outside_n': int(outside.sum()),
                 'inside_L': float(a), 'outside_L': float(b)}


def clone_profile(result, body, profile, hatch):
    label, xy, normal, samples, _, _ = profile
    ys, xs = np.where(body)
    pts = np.column_stack((xs, ys))
    vec = xy[-1]-xy[0]; direction = vec/np.linalg.norm(vec)
    along = (pts-xy[0])@direction
    across = (pts-xy[0])@normal
    window = (along >= 0) & (along <= np.linalg.norm(vec)) & (np.abs(across) < 5)
    if label.startswith('hatch'):
        window &= hatch[ys, xs]
    u = across[window]+6
    y, x = ys[window], xs[window]
    s = np.floor(u).astype(int)
    phase = np.arange(len(y)) % samples.shape[1]
    # Donor residuals retain the color and width of the source ridge; the
    # upper quartile of its contrast avoids averaging a narrow wire away.
    envelope = np.percentile(samples, 25 if profile[4] < 0 else 75, axis=1)
    profile_pixels = .8*envelope[:, None] + .2*samples
    delta = profile_pixels[s, phase]*(s+1-u)[:, None]+profile_pixels[s+1, phase]*(u-s)[:, None]
    result[y, x] += delta


def build(original, frame, o, forbidden, all_shadow, traces, profiles, row, hatch, red):
    body = o['body'] & ~forbidden
    shadow = o['shadow'] & ~forbidden & ~body
    lit, gain = brighten(frame, shadow, forbidden | body | (all_shadow & ~shadow), traces)
    # Shadow-only support stays excluded from all texture/tone estimates even if lifted.
    exclude = forbidden | body | all_shadow | traces
    estimate = tone_from_surroundings(lit, exclude | dil(paint(lab_l(lit)), 3), sigma=14)
    ys, xs = np.where(body)
    detail, fallback = texture(frame, exclude, body)
    fill = estimate.astype(np.float32)
    fill[ys, xs] += detail
    regular = body & ~hatch & (np.arange(body.shape[0])[:, None]+Y < 2686)
    donor, mapped = warp_stalls(lit, regular, forbidden | body | all_shadow, row,
                               y_range=(2408-Y, 2676-Y))
    if mapped.any():
        guide = np.zeros(body.shape, np.uint8)
        for _, xy, _ in row.tracks():
            cv2.polylines(guide, [np.rint(xy).astype(np.int32)], False, 1, 6)
        use = mapped & guide.astype(bool)
        donor_ridge = donor.astype(np.float32) - smooth(donor, 5)
        fill[use] = estimate[use] + np.clip(donor_ridge[use], -9, 32)
    for profile in profiles:
        label = profile[0]
        if label.startswith('wire'):
            continue
        clone_profile(fill, body & (~mapped | hatch), profile, hatch)
    for profile in profiles:
        if profile[0].startswith('wire'):
            clone_profile(fill, body, profile, hatch)
    # If the red truck stays, its body (not asphalt) is behind the upper
    # part of the person. Continue the neighboring door band in the hole.
    backdrop = np.zeros(body.shape, bool)
    if o['id'] == 108 and red:
        yy, xx = np.indices(body.shape)
        backdrop = body & (yy+Y < (2398 - .19*(xx+X-2692)))
        by, bx = np.where(backdrop)
        sy = by+5; sx = bx-32
        valid = ~body[sy, sx]
        fill[by[valid], bx[valid]] = original[sy[valid], sx[valid]]
    dist = cv2.distanceTransform(body.astype(np.uint8), cv2.DIST_L2, 5)
    # Outward pixels stay exact; boundary mix samples only clean exterior.
    a = np.clip((dist+.4)/1.8, .75, 1.)[..., None]
    edge_tone = smooth(estimate, 2)
    fill = fill*a + edge_tone*(1-a)
    result = lit.copy()
    result[body] = np.clip(np.rint(fill[body]), 0, 255).astype(np.uint8)
    return result, (body, shadow, backdrop, gain, int(mapped.sum()), fallback)


def package(out, before, after):
    def write(name, a):
        if not cv2.imwrite(str(out / name), a, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(name)
    a, b = [cv2.resize(img, (1024, 626), interpolation=cv2.INTER_AREA) for img in (before, after)]
    head = np.full((30, 2048, 3), 35, np.uint8)
    for i, name in enumerate(('V1 / before', 'RE-026 / after')):
        cv2.putText(head, name, (i*1024+14, 21), 0, .62, (255,255,255), 1, cv2.LINE_AA)
    write('before_after_center.jpg', np.vstack((head, np.hstack((a, b)))))
    for name, (x, y, z, w) in {'truck': (2225, 2535, 2885, 3095), 'pole': (2445, 2290, 2615, 2708)}.items():
        cut = np.s_[y-Y:w-Y, x-X:z-X]
        write(f'{name}_native.jpg', np.hstack((before[cut], after[cut])))
    if not cv2.imwrite(str(out / 'center_native_after.png'), after):
        raise OSError('center_native_after.png')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('masks', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    t0 = time.perf_counter()
    cv2.setNumThreads(2)
    original = cv2.imread(str(args.base))
    if original is None or original.shape != (3956, 5280, 3):
        raise ValueError('expected native frozen V1 frame')
    original = original[Y:YE, X:XE].copy()
    pole = poly(original.shape[:2], POLE)
    hatch = poly(pole.shape, HATCH)
    objects = load_objects(args.masks, original, pole)
    for id_, o in objects.items():
        o['id'] = id_
    all_body = np.logical_or.reduce([o['body'] for o in objects.values()])
    all_shadow = np.logical_or.reduce([o['shadow'] for o in objects.values()])
    erased = original.copy()
    erased[all_body | all_shadow | pole] = 0
    row = fit_row(erased, all_body | all_shadow | pole, 2700-X,
                  np.array([2431,2465,2504,2543,2585,2628,2675])-Y, -.18, (2400-X,2779-X))
    profiles = line_profiles(original, all_body | all_shadow | pole)
    tracks = [(i, xy, p) for i, xy, _, _, p, _ in profiles] + row.tracks()
    traces = np.zeros(pole.shape, np.uint8)
    for _, xy, _ in tracks:
        cv2.polylines(traces, [np.rint(xy).astype(np.int32)], False, 1, 4)
    traces = traces.astype(bool)
    selected = original.copy()
    edit_union = np.zeros_like(pole)
    scores = {}
    keep = {}
    adopted = []
    for n in IDS:
        o = objects[n]
        related = {108} if n == 54 else {54} if n == 108 else set()
        other = [v for i,v in objects.items() if i != n and i not in adopted and i not in related]
        excluded = np.logical_or.reduce([v['body'] | v['shadow'] for v in other], axis=0) | pole
        candidate, (body, shadow, backdrop, gain, mapped, fallback) = build(
            original, selected, o, excluded, all_shadow, traces, profiles, row, hatch, red=54 not in adopted)
        edit = body | shadow
        ground = body & ~backdrop
        # Untraced junctions and deep occultation cannot pass certified continuity.
        uncertain = n in {32, 33, 102, 104, 53, 62, 63, 64, 65, 71, 108}
        s = real_score(candidate, edit, ground, excluded | backdrop, traces, tracks,
                       structure_known=not uncertain) if ground.any() else {'pass': False, 'failed': ['no usable ground'], 'continuity': []}
        if fallback:
            s['failed'].append('clean_donor_support')
            s['pass'] = False
        if shadow.any() and gain is None:
            s['failed'].append('unverified_shadow_edge_gain')
            s['pass'] = False
        accept = n in MUST or s['pass']
        scores[str(n)] = {**s, 'label': o['label'], 'body_px': int(body.sum()), 'shadow_px': int(shadow.sum()),
                          'shadow_edge_gain': gain, 'row_mapped_px': mapped, 'unmatched_texture_px': fallback,
                          'truck_backdrop_px': int(backdrop.sum()), 'outcome':
                          ('removed' if s['pass'] else 'removed_flagged') if accept else 'kept'}
        if accept:
            selected = candidate
            edit_union |= edit
            adopted.append(n)
        else:
            keep[str(n)] = {'label': o['label'], 'reason': s['failed']}
    changed = (selected != original).any(axis=2)
    assert not (changed & (~edit_union | pole)).any()
    for n in keep:
        protected = objects[int(n)]['body'] | objects[int(n)]['shadow']
        if int(n) == 54:
            protected &= ~(objects[108]['body'] | objects[108]['shadow'])
        assert not (changed & protected).any(), f'kept object {n} changed'
    package(args.out, original, selected)
    docs = {'roi': ROI, 'items': scores, 'locked_pole_px': int(pole.sum()),
            'changed_px': int(changed.sum()), 'unchanged_outside_adopted_masks': True,
            'row_lines': [[float(b+Y),float(m)] for b,m in row.lines],
            'structure': {name: {'first': (xy[0]+(X,Y)).round(1).tolist(),
                                 'last': (xy[-1]+(X,Y)).round(1).tolist(), 'fit_windows': votes}
                          for name, xy, _, _, _, votes in profiles},
            'unresolved_tracks': sorted(set(s[0] for s in STUBS)-{p[0] for p in profiles}),
            'seconds': round(time.perf_counter()-t0, 2)}
    for name, obj in [('removal_scores.json', docs), ('kept.json', keep)]:
        (args.out / name).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
