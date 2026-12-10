"""Built-in checks that stand in for Berj's corrections, plus the tracer's own paint score.

Run after every round on (layout, groups):
1. a supported striped zone is never erased, only tightened (needs the previous round);
2. one stripe grid per group (different angle, pitch or phase inside a group is flagged);
3. accessible stalls stay unstriped;
4. stripe direction is across the aisle;
5. wedge corners sit on paint;
6. no shape crosses a stall opening, roof or building.
The self-score (share of drawn marks on paint, share of paint explained) needs no reference.
"""
import numpy as np
import cv2 as cv
from shapely.geometry import LineString, Point

from . import geom
from .views import paint_masks, px

STRIPED = ('band', 'end_triangle', 'small_v', 'access_aisle', 'curb_zone')


def zone_polys(layout, groups):
    """(id, kind, polygon, record) for every striped zone and handicap part."""
    out = []
    for z in layout.get('zones', []):
        if z.get('type') in STRIPED and z.get('outline') and len(z['outline']) >= 3 and not z.get('group'):
            p = geom.poly(z['outline'])
            if p is not None:
                out.append((z['id'], z['type'], p, z))
    for g in groups:
        for i, part in enumerate(g.get('parts', [])):
            p = geom.poly(part['polygon'])
            if p is not None:
                out.append((f"{g['id']}.{part['kind']}{i}", 'handicap_' + part['kind'], p, part))
    return out


def stall_slots(row):
    """Quads between consecutive stall lines of a row (the stalls and their openings)."""
    lines = [np.asarray(l, float) for l in row.get('stall_lines', []) if np.asarray(l).shape == (2, 2)]
    if len(lines) < 2:
        return []
    try:
        f = geom.row_frame(lines)
    except ValueError:
        return []
    st = [f.to_frame(l) for l in lines]
    rng = [(float(q[:, 1].min()), float(q[:, 1].max())) for q in st]
    depth = np.median([hi - lo for lo, hi in rng])
    # short stubs (a wedge edge, a worn end) do not bound a stall
    order = sorted((i for i in range(len(lines)) if rng[i][1] - rng[i][0] >= .6 * depth),
                   key=lambda i: float(st[i][:, 0].mean()))
    pitch = f.pitch or 1.
    out = []
    # a stall is bounded by the next line along the row that spans the same depth (a double row
    # given as half-lines has two sides; a full line crossing the divider bounds both)
    for k, i in enumerate(order):
        for j in order[k + 1:]:
            if float(st[j][:, 0].mean() - st[i][:, 0].mean()) > 1.8 * pitch:
                break
            ov = min(rng[i][1], rng[j][1]) - max(rng[i][0], rng[j][0])
            if ov > .5 * min(rng[i][1] - rng[i][0], rng[j][1] - rng[j][0]):
                a, b = lines[i], lines[j]
                if np.dot(b[1] - b[0], a[1] - a[0]) < 0:
                    b = b[::-1]
                q = geom.poly([a[0], a[1], b[1], b[0]])
                if q is not None and q.area > 0:
                    out.append(q)
                break
    return out


def marks(layout, groups, step_px):
    """Sample points of every drawn mark: (points, colour) lists."""
    segs = []
    for r in layout.get('rows', []):
        col = r.get('color', 'white')
        for s in r.get('stall_lines', []):
            segs.append((s, col))
        if r.get('divider') and r.get('kind') == 'double':
            segs.append((r['divider'], col))
    for z in layout.get('zones', []):
        if z.get('type') not in STRIPED or z.get('group'):
            continue
        ring = z.get('outline') or []
        edges = z.get('edges') or []
        for k in range(len(ring)):
            e = edges[k] if k < len(edges) and isinstance(edges[k], dict) else {}
            if e.get('painted') is False:
                continue
            segs.append(([ring[k], ring[(k + 1) % len(ring)]], z.get('color', 'yellow')))
        for s in z.get('stripes', []):
            segs.append((s, z.get('color', 'yellow')))
    for g in groups:
        for part in g.get('parts', []):
            ring = part['polygon']
            for k in range(len(ring)):
                segs.append(([ring[k], ring[(k + 1) % len(ring)]], 'blue'))
        for s in g.get('stripes', []):
            segs.append((s, 'blue'))
    pts, cols = [], []
    for s, col in segs:
        a, b = np.asarray(s, float)
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / step_px)) + 1)
        t = np.linspace(0, 1, n)[:, None]
        pts.append(a + t * (b - a)); cols += [col] * n
    return (np.concatenate(pts) if pts else np.zeros((0, 2))), np.asarray(cols)


def self_score(image, pixel_ft, layout, groups, box):
    """Share of mark samples on paint and share of paint explained, inside the lot box."""
    x0, y0, x1, y1 = [int(v) for v in box]
    crop = np.ascontiguousarray(image[y0:y1, x0:x1])
    masks = paint_masks(crop, pixel_ft)
    pts, cols = marks(layout, groups, px(.25, pixel_ft))
    if not len(pts):
        return dict(on_paint=0., explained=0., f=0., samples=0)
    near = int(round(px(.5, pixel_ft)))
    anyp = cv.dilate(masks['any'].astype(np.uint8), np.ones((2 * near + 1, 2 * near + 1), np.uint8)) > 0
    q = np.rint(pts - [x0, y0]).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < crop.shape[1]) & (q[:, 1] < crop.shape[0])
    on = anyp[q[ok, 1], q[ok, 0]].mean() if ok.any() else 0.
    drawn = np.zeros(crop.shape[:2], np.uint8)
    for p in q[ok]:
        drawn[p[1], p[0]] = 1
    r = int(round(px(.75, pixel_ft)))
    drawn = cv.dilate(drawn, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    lot = np.zeros(crop.shape[:2], bool)
    region = geom.union([geom.poly(z) for z in layout.get('lot_polygons', [])]) if layout.get('lot_polygons') else None
    if region is not None and not region.is_empty:
        P = geom.region_pixels(region.buffer(0), image.shape[:2], step=1.)
        P = P[(P[:, 0] >= x0) & (P[:, 0] < x1) & (P[:, 1] >= y0) & (P[:, 1] < y1)].astype(int)
        lot[P[:, 1] - y0, P[:, 0] - x0] = True
    else:
        lot[:] = True
    paint = masks['any'] & lot
    ex = (paint & drawn).sum() / max(1, paint.sum())
    on = float(on); ex = float(ex)
    return dict(on_paint=round(on, 4), explained=round(ex, 4), f=round(2 * on * ex / max(on + ex, 1e-9), 4), samples=int(ok.sum()))


def _flag(out, check, severity, target, text, where=None):
    out.append(dict(check=check, severity=severity, target=target, text=text, where=where))


def run_checks(image, pixel_ft, layout, groups, previous=None):
    """All six checks; returns a list of findings (check, severity, target, text, where=box)."""
    out = []
    zones = zone_polys(layout, groups)
    def box_of(p, pad=px(8., pixel_ft)):
        x0, y0, x1, y1 = p.bounds
        return [int(x0 - pad), int(y0 - pad), int(x1 + pad), int(y1 + pad)]

    # 1. a supported striped zone is never erased, only tightened
    if previous is not None:
        prev = zone_polys(previous['layout'], previous['groups'])
        now = geom.union([p for _, k, p, _ in zones])
        for zid, kind, p, rec in prev:
            if kind.endswith('stall'):
                continue
            sup = rec.get('support', rec.get('stripe_fit', {}).get('coherence') if isinstance(rec.get('stripe_fit'), dict) else None)
            if sup is None or sup < .06:
                continue
            kept = p.intersection(now).area / max(p.area, 1e-9)
            if kept < .5:
                _flag(out, 1, 'high', zid, f'striped zone with stripe support {sup:.2f} was erased or cut to {kept:.0%} of its area: restore it and only tighten it', box_of(p))

    # 2. one stripe grid per group; 3. stalls unstriped; 4. stripes across the aisle
    from .handicap import Group, MIN_ACROSS_DEG
    rows = {r['id']: r for r in layout.get('rows', [])}
    for g in groups:
        grid = g.get('grid')
        stalls = geom.union([geom.poly(p['polygon']) for p in g.get('parts', []) if p['kind'] == 'stall'])
        striped_parts = [p for p in g.get('parts', []) if p['kind'] in ('aisle', 'triangle')]
        gbox = box_of(geom.union([geom.poly(p['polygon']) for p in g.get('parts', [])]))
        if grid and g.get('frame'):
            b = np.asarray(g['frame']['b'], float)
            if geom.angle_diff(grid['angle_deg'], geom.angle_of(b)) < MIN_ACROSS_DEG:
                _flag(out, 4, 'high', g['id'], 'stripes run along the aisle edges, not across the aisle', gbox)
        for s in g.get('stripes', []):
            if not stalls.is_empty and LineString(s).intersection(stalls).length > px(.5, pixel_ft):
                _flag(out, 3, 'high', g['id'], 'a stripe enters the accessible stall', gbox); break
        for sp in striped_parts:
            pp = geom.poly(sp['polygon'])
            if pp is None or stalls.is_empty:
                continue
            ov = pp.intersection(stalls).area
            if ov > .15 * min(pp.area, stalls.area):
                _flag(out, 3, 'high', g['id'], f"a striped {sp['kind']} overlaps an accessible stall by {ov * pixel_ft ** 2:.0f} sq ft: the parts claim the same paint, redraw them so they only share an edge", gbox)
                break
        aisle_sup = max([p.get('support', 0.) for p in striped_parts] or [0.])
        for p in g.get('parts', []):
            if p['kind'] == 'stall' and p.get('support', 0.) > max(.08, .6 * aisle_sup):
                _flag(out, 3, 'high', g['id'], f"the part read as the accessible stall shows stripes (support {p['support']:.2f} vs aisle {aisle_sup:.2f}): the aisle and stall may be swapped", gbox)
        row = rows.get(g.get('row'))
        if grid and str(grid.get('source', '')).startswith('read stripe'):
            g.setdefault('check_notes', []).append('one grid by construction from the read stripe: the aerial repeat is too weak to compare parts')
        elif grid and grid.get('evidence', 'overhead') != 'overhead':
            g.setdefault('check_notes', []).append(f"one grid by construction, measured on the {grid['evidence']} evidence: the overhead's parts are not compared against it")
        elif grid and row and len(striped_parts) >= 2 and len(row.get('stall_lines', [])) >= 2:
            try:
                sub = Group(image, pixel_ft, row['stall_lines'], gbox, [], (), g['id'])
                fits = []
                for part in striped_parts:
                    f = sub.fit_grid([dict(kind=part['kind'], st=sub.frame.to_frame(part['polygon']).tolist())] if part['kind'] == 'triangle'
                                     else [dict(kind='aisle', s=_srange(sub, part), t=_trange(sub, part))])
                    if f and f['coherence'] >= .15:
                        P, w = sub.pixels(geom.poly(part['polygon']))
                        f['group_support'] = geom.grid_support(P, w, grid) if len(P) >= 10 else 0.
                        fits.append(f)
                for f in fits:
                    # a second system: this part repeats clearly on its own grid, the group grid does
                    # not explain it, and the two grids really differ
                    da = geom.angle_diff(f['angle_deg'], grid['angle_deg'])
                    dp = max(f['pitch_px'], grid['pitch_px']) / min(f['pitch_px'], grid['pitch_px'])
                    if (da > 8 or dp > 1.2) and f['group_support'] < .4 * f['coherence']:
                        _flag(out, 2, 'high', g['id'], f"two stripe systems in one group: a part fits {f['angle_deg']:.0f} deg / {f['pitch_px'] * pixel_ft:.2f} ft against the group grid {grid['angle_deg']:.0f} deg / {grid['pitch_px'] * pixel_ft:.2f} ft", gbox)
                        break
            except Exception as exc:       # a part too small to fit is not a second system
                g.setdefault('check_notes', []).append(f'grid check skipped: {exc}')
    for g in groups:
        U = geom.union([geom.poly(p['polygon']) for p in g.get('parts', []) if p['kind'] != 'stall'])
        if U.is_empty:
            continue
        for z in layout.get('zones', []):
            if z.get('group') or z.get('type') not in STRIPED:
                continue
            zp = geom.poly(z.get('outline'))
            if zp is None or zp.is_empty:
                continue
            ov = zp.intersection(U).area
            if ov > .2 * min(zp.area, U.area):
                _flag(out, 2, 'high', z['id'], f"zone {z['id']} lies on handicap group {g['id']} ({ov * pixel_ft ** 2:.0f} sq ft): two stripe systems on one paint; keep the paint in one of them", box_of(zp.union(U)))
    groups_in_layout = {}
    for z in layout.get('zones', []):
        if z.get('group'):
            groups_in_layout.setdefault(z['group'], []).append(z)
    for key, zs in groups_in_layout.items():
        a = {round(float(z.get('stripe_angle_deg') or 0), 0) for z in zs}; s = {round(float(z.get('stripe_spacing_px') or 0), 1) for z in zs}
        if len(a) > 1 or len(s) > 1:
            _flag(out, 2, 'high', key, f'zones of group {key} carry different stripe angles {sorted(a)} or spacings {sorted(s)}')
    for z in layout.get('zones', []):
        if z.get('type') == 'access_aisle' and z.get('stripe_angle_deg') is not None and rows.get(z.get('row')):
            try:
                f = geom.row_frame(rows[z['row']]['stall_lines'])
                if geom.angle_diff(float(z['stripe_angle_deg']), geom.angle_of(f.b)) < MIN_ACROSS_DEG:
                    _flag(out, 4, 'high', z['id'], 'access-aisle stripes run along its edges', box_of(geom.poly(z['outline'])) if geom.poly(z['outline']) else None)
            except (ValueError, KeyError):
                pass

    # 5. wedge corners sit on paint
    box = layout.get('lot_box')
    if box:
        x0, y0, x1, y1 = [int(v) for v in box]
        crop = np.ascontiguousarray(image[y0:y1, x0:x1])
        masks = paint_masks(crop, pixel_ft)
        r = int(round(px(.75, pixel_ft)))
        near = cv.dilate(masks['any'].astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        for zid, kind, p, rec in zones:
            ring = np.asarray(rec.get('outline') or rec.get('polygon'), float).reshape(-1, 2)
            edges = rec.get('edges') or []
            bad = []
            for k, c in enumerate(ring):
                e_in = edges[k - 1] if edges and k - 1 < len(edges) and isinstance(edges[k - 1], dict) else {}
                e_out = edges[k] if edges and k < len(edges) and isinstance(edges[k], dict) else {}
                if e_in.get('painted') is False and e_out.get('painted') is False:
                    continue
                q = np.rint(c - [x0, y0]).astype(int)
                if 0 <= q[0] < near.shape[1] and 0 <= q[1] < near.shape[0] and not near[q[1], q[0]]:
                    bad.append([round(float(c[0]), 1), round(float(c[1]), 1)])
            if bad and len(bad) / len(ring) > .4:
                _flag(out, 5, 'medium', zid, f'{len(bad)} of {len(ring)} corners are not on paint: {bad}', box_of(p))

    # 6. no shape crosses a stall opening, roof or building
    slots = [(r['id'], q) for r in layout.get('rows', []) for q in stall_slots(r)]
    buildings = [geom.poly(b) for b in layout.get('buildings', [])]
    buildings = [b for b in buildings if b is not None]
    for zid, kind, p, rec in zones:
        for rid, q in slots:
            if not p.intersects(q):
                continue
            f = p.intersection(q).area / max(q.area, 1e-9)
            if .12 < f < .75 and not kind.startswith('handicap'):
                _flag(out, 6, 'medium', zid, f'cuts {f:.0%} into a stall of row {rid}', box_of(p)); break
        for b in buildings:
            if p.intersection(b).area * pixel_ft ** 2 > 2.:
                _flag(out, 6, 'high', zid, 'crosses a roof or building', box_of(p)); break
    for r in layout.get('rows', []):
        for i, s in enumerate(r.get('stall_lines', [])):
            for b in buildings:
                if np.asarray(s).shape == (2, 2) and LineString(s).intersection(b).length * pixel_ft > 1.:
                    _flag(out, 6, 'high', f"{r['id']}.L{i}", 'stall line runs onto a roof or building', None); break
    return out


def _srange(sub, part):
    st = sub.frame.to_frame(part['polygon'])
    return [float(st[:, 0].min()), float(st[:, 0].max())]


def _trange(sub, part):
    st = sub.frame.to_frame(part['polygon'])
    return [float(st[:, 1].min()), float(st[:, 1].max())]


def verdict(findings, score):
    """Round ranking key: fewer high findings, fewer medium, then the paint F-score."""
    high = sum(f['severity'] == 'high' for f in findings)
    med = sum(f['severity'] == 'medium' for f in findings)
    return (-high, -med, score.get('f', 0.))
