"""Regression score: a saved trace against a reference geometry export of the same property.

    python -m pipeline.v3.lines.loop.regress --reference export.zip --trace trace.json [--out score.json]

The reference (a `parking_v22` geometry export: strokes and areas in its own screenshot pixels) is a test
expectation, never an input to the tool. Nothing here is told where the reference sits: the script registers
it to the trace's ground feet by itself (scale from stall spacing, rotation from stall direction, translation
by voting, then least squares over matched stall lines, both mirror states) and reports how much of the
reference the trace reproduces. Vectors only: no image is read or written.
"""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, MultiPoint, Point, Polygon

from . import rules

NEAR_FT = 3.          # a third of a stall: further than this is a different line
ANGLE_DEG = 12.
WEDGES = ('band', 'end_triangle', 'small_v', 'curb_zone', 'island')


def load_reference(path):
    path = Path(path)
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as z:
            g = json.loads(z.read('geometry.json'))
    else:
        g = json.loads(path.read_text())
    ends = lambda s: np.array([s['geometry']['coordinates'][0], s['geometry']['coordinates'][-1]], float)
    stalls = [s for s in g['strokes'] if s['class'] == 'stall_separator']
    return dict(stalls=np.array([ends(s) for s in stalls]), rows=[s.get('row_id') for s in stalls], ids=[s['id'] for s in stalls],
                dividers=[np.array(s['geometry']['coordinates'], float) for s in g['strokes'] if s['class'] == 'row_divider'],
                areas=[dict(id=a['id'], cls=a['class'], ring=np.array(a['geometry']['coordinates'][0], float)) for a in g.get('areas', [])
                       if a['geometry']['type'] == 'Polygon' and a.get('rendered_in_preview', True)],      # superseded drafts are left out
                superseded=sum(not a.get('rendered_in_preview', True) for a in g.get('areas', [])))


def load_trace(path):
    t = json.loads(Path(path).read_text()); tf = t['overhead']['to_feet']
    stalls = [rules._ft(tf, s) for r in t.get('rows', []) for s in r.get('stall_lines', []) if len(s) == 2]
    return dict(stalls=np.array(stalls), rows=[r['id'] for r in t.get('rows', []) for s in r.get('stall_lines', []) if len(s) == 2],
                dividers=[rules._ft(tf, r['divider']) for r in t.get('rows', []) if r.get('divider') and len(r['divider']) >= 2],
                zones=[dict(id=z['id'], type=z.get('type', 'unrecognised'), ring=rules._ft(tf, z['outline'])) for z in t.get('zones', [])
                       if z.get('outline') and len(z['outline']) >= 3])


def _angles(segs):
    d = segs[:, 1] - segs[:, 0]
    return np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180.


def _spacing(segs):
    """Median distance from a line's midpoint to the nearest midpoint of a line running the same way."""
    mid = segs.mean(axis=1); ang = _angles(segs); out = []
    for i in range(len(segs)):
        da = np.abs((ang - ang[i] + 90) % 180 - 90); d = np.linalg.norm(mid - mid[i], axis=1)
        d = d[(da < ANGLE_DEG) & (d > 1e-6)]
        if len(d): out.append(d.min())
    return float(np.median(out))


def _peaks(segs, n=3):
    """The n commonest line directions (degrees, mod 180), weighted by length."""
    ang = _angles(segs); w = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
    hist, _ = np.histogram(ang, bins=36, range=(0, 180), weights=w); out = []
    for k in np.argsort(hist)[::-1][:n]:
        if hist[k] <= 0: continue
        near = np.abs((ang - (k * 5 + 2.5) + 90) % 180 - 90) < 7.5
        z = (w[near] * np.exp(2j * np.radians(ang[near]))).sum(); out.append(float(np.degrees(np.angle(z)) / 2 % 180))
    return out


def _apply(a, pts):
    pts = np.asarray(pts, float)
    return pts @ a[:, :2].T + a[:, 2]


def _pairs(a, ref, mine, reach):
    """For every reference line the nearest trace line that runs the same way, within reach: (i, j, distance)."""
    moved = _apply(a, ref.reshape(-1, 2)).reshape(-1, 2, 2); mid = moved.mean(axis=1); ang = _angles(moved)
    mm = mine.mean(axis=1); am = _angles(mine); out = []
    for i in range(len(ref)):
        d = np.linalg.norm(mm - mid[i], axis=1); d[np.abs((am - ang[i] + 90) % 180 - 90) > ANGLE_DEG] = np.inf
        j = int(d.argmin())
        if d[j] <= reach: out.append((i, j, float(d[j])))
    return out


def _fit(src, dst, affine):
    """Least squares map src -> dst: a similarity (reflection allowed, as found) or a full affine."""
    if affine:
        x, *_ = np.linalg.lstsq(np.c_[src, np.ones(len(src))], dst, rcond=None); return x.T
    cs, cd = src.mean(axis=0), dst.mean(axis=0); h = (src - cs).T @ (dst - cd)
    u, s, vt = np.linalg.svd(h); r = (u @ vt).T
    scale = s.sum() / ((src - cs) ** 2).sum()
    return np.c_[scale * r, cd - scale * r @ cs]


def _areas(a, reference, zones):
    """Every reference area with the traced zone it overlaps most."""
    out = []
    for x in reference['areas']:
        p = Polygon(_apply(a, x['ring'])).buffer(0); top = (0., None)
        for z, q in zones:
            u = p.union(q).area; v = p.intersection(q).area / u if u > 0 else 0.
            if v > top[0]: top = (v, z)
        want = ('access_aisle',) if 'access_aisle' in x['cls'] else WEDGES
        out.append(dict(id=x['id'], cls=x['cls'], iou=round(top[0], 3), zone=top[1]['id'] if top[1] else None,
                        zone_type=top[1]['type'] if top[1] else None, type_agrees=bool(top[1]) and top[1]['type'] in want))
    return out


def _ends(a, reference, trace):
    """How many reference divider ends have a traced divider end within two reaches."""
    ours = np.array([e for d in trace['dividers'] for e in (d[0], d[-1])]).reshape(-1, 2)
    if not len(ours): return 0
    theirs = _apply(a, np.array([e for d in reference['dividers'] for e in (d[0], d[-1])]).reshape(-1, 2)) if reference['dividers'] else np.zeros((0, 2))
    return int(sum(np.linalg.norm(ours - e, axis=1).min() <= 2 * NEAR_FT for e in theirs))


def register(reference, trace, zones):
    """Reference pixels -> trace feet. Tries both mirror states and the commonest stall directions of each.

    Evenly spaced stall lines match just as well one stall along, so line matches alone cannot place the
    reference. Among the placements that match nearly as many lines as the best one, the one where the
    divider ends and the striped areas also agree is kept.
    """
    ref, mine = reference['stalls'], trace['stalls']
    scale = _spacing(mine) / _spacing(ref); found = []
    for mirror in (False, True):
        flip = np.diag([1., -1.]) if mirror else np.eye(2)
        flipped = ref @ flip
        for ar in _peaks(flipped):
            for am in _peaks(mine):
                for half in (0., 180.):
                    t = np.radians(am - ar + half); rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
                    lin = scale * rot @ flip
                    p = ref.mean(axis=1) @ lin.T; q = mine.mean(axis=1)
                    diff = (q[None] - p[:, None]).reshape(-1, 2)                       # translation by voting
                    cell = np.round(diff / NEAR_FT).astype(int); keys, votes = np.unique(cell, axis=0, return_counts=True)
                    for k in np.argsort(votes)[::-1][:8]:                              # the stall-along aliases are among the top votes
                        a = np.c_[lin, diff[(np.abs(cell - keys[k]) <= 1).all(axis=1)].mean(axis=0)]
                        for reach in (NEAR_FT, NEAR_FT, NEAR_FT):
                            pr = _pairs(a, ref, mine, reach)
                            if len(pr) < 6: break
                            i, j = np.array([x[:2] for x in pr]).T
                            a = _fit(ref[i].mean(axis=1), mine[j].mean(axis=1), affine=False)
                        pr = _pairs(a, ref, mine, NEAR_FT)
                        if len(pr) >= 6: found.append((len(pr), float(np.median([x[2] for x in pr])), a, mirror))
    if not found:
        raise ValueError('the reference and the trace have no placement in common')
    most = max(f[0] for f in found); best = None
    for n, med, a, mirror in found:
        if n < .9 * most: continue
        key = (_ends(a, reference, trace) + sum(x['iou'] for x in _areas(a, reference, zones)), n, -med)
        if best is None or key > best[0]: best = (key, a, mirror)
    _, a, mirror = best; model = 'similarity'
    pr = _pairs(a, ref, mine, NEAR_FT)
    if len(pr) >= 12:      # a screenshot is rarely a perfect top-down similarity: let a full affine take up the slack
        i, j = np.array([x[:2] for x in pr]).T
        b = _fit(ref[i].mean(axis=1), mine[j].mean(axis=1), affine=True); pb = _pairs(b, ref, mine, NEAR_FT)
        if (len(pb), -float(np.median([x[2] for x in pb]))) > (len(pr), -float(np.median([x[2] for x in pr]))): a, model = b, 'affine'
    return a, mirror, model


def score(reference, trace):
    ref, mine = reference['stalls'], trace['stalls']
    zones = [(z, Polygon(z['ring']).buffer(0)) for z in trace['zones']]
    a, mirror, model = register(reference, trace, zones)
    pr = _pairs(a, ref, mine, NEAR_FT); dist = np.array([x[2] for x in pr]); found = {x[0] for x in pr}
    by_row = {}
    for i, row in enumerate(reference['rows']):
        r = by_row.setdefault(row or '?', dict(reference=0, found=0)); r['reference'] += 1; r['found'] += i in found
    lin = np.linalg.svd(a[:, :2], compute_uv=False)
    # the reference's footprint in feet, with a margin: trace lines beyond it are outside what the reference covers
    everything = np.vstack([ref.reshape(-1, 2)] + [x['ring'] for x in reference['areas']] + list(reference['dividers']))
    hull = MultiPoint(_apply(a, everything)).convex_hull.buffer(10.)
    inside = np.array([hull.contains(Point(p)) for p in mine.mean(axis=1)])
    used = {x[1] for x in pr}
    # dividers: share of each reference divider's length that has a trace divider within reach
    theirs = [LineString(_apply(a, d)) for d in reference['dividers']]; ours = [LineString(d) for d in trace['dividers']]
    cover = []
    for line in theirs:
        pts = [line.interpolate(s) for s in np.arange(0, line.length + 1e-6, 2.)]
        cover.append(float(np.mean([min((o.distance(p) for o in ours), default=np.inf) <= NEAR_FT for p in pts])))
    areas = _areas(a, reference, zones)       # best overlap with any traced zone, and whether the two agree on what it is
    hit = [x for x in areas if x['iou'] >= .3]
    return dict(
        registration=dict(model=model, mirrored=bool(mirror), ft_per_px=[round(float(v), 4) for v in lin], pairs=len(pr),
                          median_ft=round(float(np.median(dist)), 2) if len(dist) else None),
        stall_lines=dict(reference=len(ref), found=len(found), found_within_half=int((dist <= NEAR_FT / 2).sum()), near_ft=NEAR_FT,
                         median_ft=round(float(np.median(dist)), 2) if len(dist) else None, by_row=by_row,
                         missed=[reference['ids'][i] for i in range(len(ref)) if i not in found]),
        trace=dict(stall_lines=len(mine), inside_reference_area=int(inside.sum()), with_a_reference_line=len(used),
                   extra_inside_reference_area=int(inside.sum()) - len({j for j in used if inside[j]}),
                   outside_reference_area=int((~inside).sum())),
        dividers=dict(reference=len(theirs), found=int(sum(c >= .7 for c in cover)), covered_share=[round(c, 2) for c in cover],
                      ends=2 * len(theirs), ends_found=_ends(a, reference, trace)),
        areas=dict(reference=len(areas), found=len(hit), type_agrees=int(sum(x['type_agrees'] for x in hit)),
                   median_iou=round(float(np.median([x['iou'] for x in areas])), 3) if areas else None,
                   trace_zones=len(zones), superseded_left_out=reference.get('superseded', 0), each=areas))


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m pipeline.v3.lines.loop.regress', description=__doc__.split('\n\n')[0])
    p.add_argument('--reference', type=Path, required=True, help='geometry export (.zip holding geometry.json, or the .json)')
    p.add_argument('--trace', type=Path, required=True, help='trace.json saved by the loop')
    p.add_argument('--out', type=Path, help='where to save the score as JSON')
    a = p.parse_args(argv)
    s = score(load_reference(a.reference), load_trace(a.trace))
    if a.out:
        a.out.write_text(json.dumps(s, indent=1))
    r, st, tr, dv, ar = s['registration'], s['stall_lines'], s['trace'], s['dividers'], s['areas']
    print(f"registration: {r['model']}, mirrored {r['mirrored']}, {r['ft_per_px']} ft per reference pixel, {r['pairs']} line pairs, median {r['median_ft']} ft")
    print(f"stall lines: {st['found']} of {st['reference']} reference lines have a traced line within {st['near_ft']} ft "
          f"({st['found_within_half']} within {st['near_ft'] / 2} ft); median {st['median_ft']} ft")
    for row, v in st['by_row'].items(): print(f"  {row}: {v['found']} of {v['reference']}")
    print(f"trace: {tr['stall_lines']} stall lines; {tr['inside_reference_area']} inside the reference's area, of which "
          f"{tr['extra_inside_reference_area']} have no reference line; {tr['outside_reference_area']} outside it")
    print(f"dividers: {dv['found']} of {dv['reference']} run where a traced divider runs; {dv['ends_found']} of {dv['ends']} ends have a traced divider end within {2 * NEAR_FT} ft")
    print(f"areas: {ar['found']} of {ar['reference']} reference areas overlap a traced zone (IoU 0.3 or more), "
          f"{ar['type_agrees']} of those agree on the type; median IoU {ar['median_iou']} ({ar['superseded_left_out']} superseded reference areas left out)")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
