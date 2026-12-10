"""The tracer session's tool belt, run inside the session folder (cwd) by the model.

    tools.py crop    x0 y0 x1 y1 [scale] [--view raw|sat|blue|resid|white|yellow]
    tools.py overlay x0 y0 x1 y1 [scale] [--view ...]      current layout + groups drawn by code
    tools.py rowframe ROW_ID [x0 y0 x1 y1] [--view sat|resid|blue]   row straightened (stall lines vertical)
    tools.py photo   x0 y0 x1 y1 [scale]                    drone photo card (photo pixels)
    tools.py topdown x0 y0 x1 y1 [scale] [--view ...]      drone photo laid onto the overhead grid (overhead px ticks;
                                                            needs 8+ matches in layout.json)
    tools.py plan                                           inventory.json -> plan.json (cards every item needs)
    tools.py fitgrid ZONE_ID|all                            measured stripe grid for a wedge / sign zone
    tools.py handicap GROUP_ID|all                          handicap subroutine from handicap_inputs.json (hatch
                                                            evidence rated per source: overhead, Google, drone photo)
    tools.py check                                          built-in checks + paint self-score -> checks.json
    tools.py snapshot NAME                                  keep this state as rounds/NAME

Coordinates are overhead pixels (x right, y down) everywhere except `photo`.
"""
import json
import shutil
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from . import geom
from .views import view, px

HERE = Path.cwd()


def meta():
    return json.loads((HERE / 'overhead.json').read_text())


def overhead():
    return np.load(HERE / 'overhead.npy', mmap_mode='r')


def load(name, default):
    p = HERE / name
    return json.loads(p.read_text()) if p.exists() else default


def groups():
    out = []
    for p in sorted((HERE / 'groups').glob('*.json')):
        g = json.loads(p.read_text())
        if g.get('ok'):
            out.append(g)
    return out


def log_card(entry):
    with (HERE / 'cards_log.jsonl').open('a') as f:
        f.write(json.dumps(entry) + '\n')


def ticked(img, box, scale):
    """Crop resized by `scale` with coordinate ticks (overhead px) every 10-500 px."""
    x0, y0, x1, y1 = box
    im = cv.resize(img, (round((x1 - x0) * scale), round((y1 - y0) * scale)), interpolation=cv.INTER_NEAREST if scale >= 1 else cv.INTER_AREA)
    span = max(x1 - x0, y1 - y0)
    step = next(s for s in (10, 20, 50, 100, 200, 500, 1000) if span / s <= 14)
    for x in range((x0 // step + 1) * step, x1, step):
        u = int((x - x0) * scale)
        cv.line(im, (u, 0), (u, 12), (255, 0, 255), 1)
        cv.putText(im, str(x), (u + 2, 24), cv.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 3)
        cv.putText(im, str(x), (u + 2, 24), cv.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1)
    for y in range((y0 // step + 1) * step, y1, step):
        v = int((y - y0) * scale)
        cv.line(im, (0, v), (12, v), (255, 255, 0), 1)
        cv.putText(im, str(y), (14, v + 4), cv.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 3)
        cv.putText(im, str(y), (14, v + 4), cv.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1)
    return im


def draw_layout(im, box, scale, layout, grps, thin=1):
    """Draw the current trace on a card (code draws; the model only reads points)."""
    x0, y0 = box[0], box[1]
    P = lambda p: (int(round((p[0] - x0) * scale)), int(round((p[1] - y0) * scale)))
    for r in layout.get('rows', []):
        if r.get('divider'):
            cv.line(im, P(r['divider'][0]), P(r['divider'][1]), (255, 0, 255), thin)
        for i, s in enumerate(r.get('stall_lines', [])):
            if np.asarray(s).shape == (2, 2):
                cv.line(im, P(s[0]), P(s[1]), (40, 40, 255), thin)
        if r.get('stall_lines'):
            cv.putText(im, r['id'], P(r['stall_lines'][0][0]), cv.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2)
    for z in layout.get('zones', []):
        ring = z.get('outline') or []
        edges = z.get('edges') or []
        col = (255, 200, 0) if z.get('color') == 'blue' else (0, 200, 255)
        for k in range(len(ring)):
            e = edges[k] if k < len(edges) and isinstance(edges[k], dict) else {}
            cv.line(im, P(ring[k]), P(ring[(k + 1) % len(ring)]), (128, 128, 128) if e.get('painted') is False else col, thin)
        for s in z.get('stripes', []):
            cv.line(im, P(s[0]), P(s[1]), col, thin)
        if ring:
            cv.putText(im, f"{z['id']}:{z.get('type')}", P(ring[0]), cv.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
        if z.get('points') and not ring:
            pts = np.array([P(p) for p in z['points']], np.int32)
            cv.polylines(im, [pts], False, (0, 255, 0), thin)
    for g in grps:
        for part in g.get('parts', []):
            col = (0, 255, 0) if part['kind'] == 'stall' else (255, 255, 0)
            cv.polylines(im, [np.array([P(p) for p in part['polygon']], np.int32)], True, col, thin)
        for s in g.get('stripes', []):
            cv.line(im, P(s[0]), P(s[1]), (255, 160, 0), thin)
        if g.get('parts'):
            cv.putText(im, g['id'], P(g['parts'][0]['polygon'][0]), cv.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 0), 2)
    for b in layout.get('buildings', []):
        cv.polylines(im, [np.array([P(p) for p in b], np.int32)], True, (90, 90, 90), thin)
    for m in layout.get('matches', []):
        if len(m.get('aerial_px', [])) == 2:
            c = P(m['aerial_px']); cv.circle(im, c, 5, (0, 255, 0), 1)
    return im


def card(args, mode):
    box = [int(float(v)) for v in args[:4]]
    scale = float(args[4]) if len(args) > 4 and not args[4].startswith('--') else 3.
    vw = args[args.index('--view') + 1] if '--view' in args else 'raw'
    m = meta(); img = overhead()
    x0, y0, x1, y1 = box
    crop = np.ascontiguousarray(img[max(0, y0):y1, max(0, x0):x1])
    im = view(crop, vw, m['pixel_ft'])
    im = ticked(im, box, scale)
    if mode == 'overlay':
        draw_layout(im, box, scale, load('layout.json', {}), groups(), thin=max(1, int(scale // 2)))
    out = HERE / 'cards' / f'{mode}_{vw}_{x0}_{y0}_{x1}_{y1}_{scale:g}.png'
    out.parent.mkdir(exist_ok=True)
    cv.imwrite(str(out), im)
    log_card(dict(mode=mode, view=vw, box=box, scale=scale))
    print(out.relative_to(HERE), im.shape[1::-1])


def photo(args):
    box = [int(float(v)) for v in args[:4]]
    scale = float(args[4]) if len(args) > 4 else 1.
    img = cv.imread(str(HERE / 'photo.jpg'))
    x0, y0, x1, y1 = box
    im = ticked(np.ascontiguousarray(img[y0:y1, x0:x1]), box, scale)
    out = HERE / 'cards' / f'photo_{x0}_{y0}_{x1}_{y1}_{scale:g}.png'
    out.parent.mkdir(exist_ok=True); cv.imwrite(str(out), im); print(out.relative_to(HERE), im.shape[1::-1])


def rowframe(args):
    rid = args[0]
    vw = args[args.index('--view') + 1] if '--view' in args else 'sat'
    rows = {r['id']: r for r in load('layout.json', {}).get('rows', [])}
    if rid not in rows:
        sys.exit(f'row {rid} is not in layout.json yet')
    lines = rows[rid]['stall_lines']
    q = np.asarray(lines, float).reshape(-1, 2)
    nums = [a for a in args[1:] if not a.startswith('--') and a != vw]
    box = [float(v) for v in nums[:4]] if len(nums) >= 4 else [q[:, 0].min() - 60, q[:, 1].min() - 60, q[:, 0].max() + 60, q[:, 1].max() + 60]
    m = meta(); img = overhead()
    from .handicap import Group
    g = Group(img, m['pixel_ft'], lines, box, [], (), rid)
    rect, s_ax, t_ax = g.rectify(view(g.crop, vw, m['pixel_ft']))
    k = 1000. / max(1, rect.shape[1])
    big = cv.resize(rect, (1000, max(1, int(rect.shape[0] * k))), interpolation=cv.INTER_NEAREST)
    st = g.frame.to_frame(np.asarray(lines, float).reshape(-1, 2)).reshape(-1, 2, 2)
    for i, l in enumerate(st):
        u = ((l[:, 0] - s_ax[0]) / (s_ax[1] - s_ax[0]) * k).astype(int); v = ((l[:, 1] - t_ax[0]) / (t_ax[1] - t_ax[0]) * k).astype(int)
        cv.line(big, (u[0], v[0]), (u[1], v[1]), (40, 40, 255), 1)
        cv.putText(big, str(i), (u[0], max(12, v[0] - 4)), cv.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 2)
    out = HERE / 'cards' / f'rowframe_{rid}_{vw}.png'
    out.parent.mkdir(exist_ok=True); cv.imwrite(str(out), big)
    log_card(dict(mode='rowframe', view=vw, row=rid, box=[int(v) for v in box], scale=k))
    print(out.relative_to(HERE), big.shape[1::-1], 'stall lines labelled by their index in the row; frame', json.dumps(g.frame.as_dict()))


def plan(args):
    """Every inventory item gets cards: rows in overlapping 2-4x windows, both row ends, building
    sides, every zone and handicap group with boosted views."""
    inv = load('inventory.json', None)
    if inv is None:
        sys.exit('write inventory.json first')
    m = meta(); win = int(px(70., m['pixel_ft'])); end = int(px(45., m['pixel_ft']))
    todo = []
    def add(item, kind, box, views):
        x0, y0, x1, y1 = [int(v) for v in box]
        for vw in views:
            todo.append(dict(item=item, kind=kind, box=[x0, y0, x1, y1], view=vw, scale=3 if max(x1 - x0, y1 - y0) < 450 else 2))
    for r in inv.get('rows', []):
        a, b = np.asarray(r['ends'], float) if r.get('ends') else (None, None)
        if a is None:
            continue
        L = np.linalg.norm(b - a); n = max(1, int(np.ceil(L / (win * .8))))
        for i in range(n):
            c = a + (b - a) * (i + .5) / n
            add(r['id'], 'row', [c[0] - win / 2, c[1] - win / 2, c[0] + win / 2, c[1] + win / 2], ['raw', 'white'])
        for tag, e in (('start', a), ('end', b)):
            add(r['id'], f'row_{tag}', [e[0] - end / 2, e[1] - end / 2, e[0] + end / 2, e[1] + end / 2], ['raw', 'sat'])
    for key, kind, views in (('zones', 'zone', ['raw', 'sat']), ('handicap', 'handicap', ['raw', 'sat', 'blue', 'resid']),
                             ('building_sides', 'building_side', ['raw', 'sat'])):
        for z in inv.get(key, []):
            if z.get('box'):
                add(z['id'], kind, z['box'], views)
    (HERE / 'plan.json').write_text(json.dumps(todo, indent=1))
    print(f'{len(todo)} cards planned in plan.json; make each with tools.py crop ... --view V and view it')


def coverage():
    plan_items = load('plan.json', [])
    seen = [json.loads(l) for l in (HERE / 'cards_log.jsonl').read_text().splitlines()] if (HERE / 'cards_log.jsonl').exists() else []
    missing = []
    for t in plan_items:
        x0, y0, x1, y1 = t['box']; area = max(1, (x1 - x0) * (y1 - y0))
        ok = False
        for c in seen:
            if c.get('mode') not in ('crop', 'overlay') or c.get('view') != t['view'] or c.get('scale', 1) < 2:
                continue
            a0, b0, a1, b1 = c['box']
            inter = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
            if inter / area >= .7:
                ok = True; break
        if not ok:
            missing.append(t)
    return missing


def fitgrid(args):
    """Measured stripe grid for a wedge or sign zone: angle near the read one (+-15 deg), pitch
    1.5-6 ft, one phase; stripes clipped to the outline."""
    lay = load('layout.json', {}); m = meta(); img = overhead()
    from .handicap import exposure_mask
    from .views import white_tophat, yellow_excess
    ids = [z['id'] for z in lay.get('zones', []) if z.get('type') in ('band', 'end_triangle', 'small_v', 'curb_zone')] if args[0] == 'all' else args[:1]
    for z in lay.get('zones', []):
        if z['id'] not in ids or not z.get('outline') or len(z['outline']) < 3:
            continue
        p = geom.poly(z['outline'])
        if p is None:
            continue
        x0, y0, x1, y1 = [int(v) for v in p.buffer(px(4., m['pixel_ft'])).bounds]
        crop = np.ascontiguousarray(img[max(0, y0):y1, max(0, x0):x1])
        w = white_tophat(crop, m['pixel_ft'])
        if z.get('color') == 'yellow':
            w = w + np.maximum(0, yellow_excess(crop) - np.median(yellow_excess(crop)))
        ex = exposure_mask(crop, m['pixel_ft'], z.get('occluders', []), (x0, y0))
        inner = p.buffer(-px(.6, m['pixel_ft']))
        P = geom.region_pixels(inner, img.shape[:2]) if not inner.is_empty else np.zeros((0, 2))
        if len(P) < 30:
            print(z['id'], 'too small to fit'); continue
        ix, iy = (P[:, 0] - x0).astype(int), (P[:, 1] - y0).astype(int)
        keep = ex[iy, ix]
        a0 = z.get('stripe_angle_deg')
        angles = np.arange(0., 180., 1.) if a0 is None else np.array([(a0 + d) % 180 for d in np.arange(-15., 15.5, 1.)])
        pitches = np.geomspace(px(1.5, m['pixel_ft']), px(6., m['pixel_ft']), 40)
        g = geom.periodic_fit(P[keep], w[iy, ix][keep], angles, pitches)
        if g is None:
            print(z['id'], 'no fit'); continue
        z['stripe_fit'] = {k: round(v, 3) for k, v in g.items()}
        z['support'] = round(g['coherence'], 4)
        if g['coherence'] >= .05:
            z['stripe_angle_deg'] = round(g['angle_deg'], 2); z['stripe_spacing_px'] = round(g['pitch_px'], 2)
            z['stripes'] = geom.stripe_segments(g, p, min_len=px(.5, m['pixel_ft']))
        print(z['id'], json.dumps(z['stripe_fit']), 'kept' if g['coherence'] >= .05 else 'too weak: read angle/spacing kept, no stripes drawn')
    (HERE / 'layout.json').write_text(json.dumps(lay, indent=1))


def topdown(args):
    """The drone photo laid onto the overhead grid through the layout's photo matches (a ground-plane
    homography), ticked in OVERHEAD px: for reading paint the overhead does not resolve, such as the
    stripes of a blue access aisle. Needs at least 8 matches in layout.json."""
    from .photoview import evidence
    lay = load('layout.json', {}); m = meta()
    ev = evidence(lay, cv.imread(str(HERE / 'photo.jpg')))
    if ev is None:
        sys.exit('topdown needs at least 8 photo matches (aerial_px + photo_px) in layout.json: add them first (method step F)')
    box = [int(float(v)) for v in args[:4]]
    scale = float(args[4]) if len(args) > 4 else 3.
    vw = args[args.index('--view') + 1] if '--view' in args else 'sat'
    x0, y0, x1, y1 = box
    bgr, valid, sc = ev.patch(x0, y0, x1, y1)
    if not valid.any():
        sys.exit('that box is outside the drone photo')
    im = view(bgr, vw, m['pixel_ft']) if vw != 'raw' else bgr
    im = ticked(np.ascontiguousarray(im), box, scale)
    out = HERE / 'cards' / f'topdown_{x0}_{y0}_{x1}_{y1}_{scale:g}_{vw}.png'
    out.parent.mkdir(exist_ok=True); cv.imwrite(str(out), im)
    log_card(dict(mode='topdown', view=vw, box=box, scale=scale))
    print(out.relative_to(HERE), im.shape[1::-1], json.dumps(dict(ev.info(), photo_px_per_overhead_px=round(sc, 2))),
          'drone photo resampled onto overhead px: ground paint lines up with the overhead (to a foot or two), anything standing (cars, poles) leans away from the drone')


def handicap(args):
    from .handicap import run_group
    from .sources import provider
    lay = load('layout.json', {}); m = meta(); img = overhead()
    specs = load('handicap_inputs.json', {})
    ids = list(specs) if args[0] == 'all' else args[:1]
    (HERE / 'groups').mkdir(exist_ok=True)
    srcs = provider(HERE, img, m, lay)
    for gid in ids:
        if gid not in specs:
            print(gid, 'not in handicap_inputs.json'); continue
        res = run_group(img, m['pixel_ft'], lay, specs[gid], gid, HERE / 'groups', sources=srcs)
        (HERE / 'groups' / f'{gid}.json').write_text(json.dumps(res, indent=1))
        ev = res.get('evidence') or {}
        print(gid, 'hatch evidence:', f"{ev.get('chosen')}/{ev.get('channel')} (passes the checks: {ev.get('passes')})",
              json.dumps([(r['source'], r['channel'], r['heldout_contrast'], r.get('angle_deg'), r.get('pitch_ft'), r['why'][:1]) for r in ev.get('table', [])]),
              json.dumps(ev.get('notes', {})))
        if res.get('ok'):
            pg = geom.union([geom.poly(p['polygon']) for p in res['parts']])
            x0, y0, x1, y1 = [int(v) for v in pg.buffer(px(10., m['pixel_ft'])).bounds]
            card([str(x0), str(y0), str(x1), str(y1), '3', '--view', 'sat'], 'overlay')
        print(gid, json.dumps({k: res.get(k) for k in ('chosen', 'grid', 'flags', 'stripe_read')}), '\n   hypotheses:',
              json.dumps([(h['name'], h['score']) for h in res.get('hypotheses', [])]),
              f'\n   view groups/{gid}_frame.png (row frame: top boosted, bottom B-R residual) and the overlay card')


def check(args):
    from .checks import run_checks, self_score
    lay = load('layout.json', {}); m = meta(); img = overhead()
    prev = None
    rounds = sorted((HERE / 'rounds').glob('*/layout.json')) if (HERE / 'rounds').exists() else []
    if rounds:
        d = rounds[-1].parent
        prev = dict(layout=json.loads((d / 'layout.json').read_text()),
                    groups=[json.loads(p.read_text()) for p in sorted((d / 'groups').glob('*.json'))] if (d / 'groups').exists() else [])
        prev['groups'] = [g for g in prev['groups'] if g.get('ok')]
    gs = groups()
    findings = run_checks(img, m['pixel_ft'], lay, gs, prev)
    box = lay.get('lot_box')
    score = self_score(img, m['pixel_ft'], lay, gs, box) if box else {}
    missing = coverage()
    res = dict(score=score, findings=findings, cards_missing=len(missing), cards_missing_sample=missing[:15])
    (HERE / 'checks.json').write_text(json.dumps(res, indent=1))
    for f in findings[:40]:
        if f.get('where'):
            x0, y0, x1, y1 = f['where']
            card([str(x0), str(y0), str(x1), str(y1), '3', '--view', 'sat'], 'overlay')
    print(json.dumps(dict(score=score, high=sum(f['severity'] == 'high' for f in findings),
                          medium=sum(f['severity'] == 'medium' for f in findings), cards_missing=len(missing)), indent=1))
    for f in findings:
        print(f"  [{f['severity']}] check {f['check']} {f['target']}: {f['text']}" + (f" (overlay card of {f['where']})" if f.get('where') else ''))


def snapshot(args):
    d = HERE / 'rounds' / args[0]
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for name in ('layout.json', 'handicap_inputs.json', 'checks.json', 'inventory.json'):
        if (HERE / name).exists():
            shutil.copyfile(HERE / name, d / name)
    if (HERE / 'groups').exists():
        shutil.copytree(HERE / 'groups', d / 'groups', ignore=shutil.ignore_patterns('*.png'))
    print('saved', d.relative_to(HERE))


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if not a:
        sys.exit(__doc__)
    cmd, rest = a[0], a[1:]
    if cmd in ('crop', 'overlay'):
        card(rest, cmd)
    elif cmd == 'photo':
        photo(rest)
    elif cmd == 'topdown':
        topdown(rest)
    elif cmd == 'rowframe':
        rowframe(rest)
    elif cmd == 'plan':
        plan(rest)
    elif cmd == 'fitgrid':
        fitgrid(rest or ['all'])
    elif cmd == 'handicap':
        handicap(rest or ['all'])
    elif cmd == 'check':
        check(rest)
    elif cmd == 'snapshot':
        snapshot(rest)
    else:
        sys.exit(__doc__)
