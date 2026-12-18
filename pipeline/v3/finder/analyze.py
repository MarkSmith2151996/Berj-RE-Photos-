"""Run every check on one original/compared pair and turn the measurements into findings.

A finding: class (lost, invented, smeared, halo, left behind), kind, box in the original's
pixels, the measured values, a visibility score and a severity. Wanted changes (removed
vehicles and people with their shadows, paint the pipeline wipes) are listed separately as
intended changes, never as findings.
"""
from __future__ import annotations

import numpy as np

from . import detail, halo, leftover, structure, text, wanted
from .common import box_gap, box_iou, box_overlap, box_area, clip_box, dilate, grow_box, union_box, upx
from .scene import Pair

CLASS_WEIGHT = dict(lost=1.3, invented=1.2, left_behind=1.3, halo=1.0, smeared=1.0)


def severity(v: float, s: dict) -> str:
    return 'high' if v >= s['severity_high'] else ('medium' if v >= s['severity_medium'] else 'low')


def cluster(items: list[dict], gap: float) -> list[list[dict]]:
    """Single-link clusters of boxes closer than ``gap``."""
    n = len(items)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    boxes = [it['box'] for it in items]
    order = np.argsort([b[0] for b in boxes])
    for ii, i in enumerate(order):
        for j in order[ii + 1:]:
            if boxes[j][0] - boxes[i][2] > gap:
                break
            if box_gap(boxes[i], boxes[j]) <= gap:
                parent[find(i)] = find(j)
    groups: dict = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(items[i])
    return list(groups.values())


def gap_box(g: dict, pad: float) -> list[float]:
    return [min(g['x0'], g['x1']) - pad, min(g['y0'], g['y1']) - pad, max(g['x0'], g['x1']) + pad, max(g['y0'], g['y1']) + pad]


def edge_findings(pair: Pair, res: dict, cls: str, zone: np.ndarray) -> list[dict]:
    u, s = pair.u, pair.s
    gaps = res['gaps']
    if cls == 'invented':
        keep = []
        for g in gaps:
            if g['in_zone'] >= 0.5 and structure.continues(g, pair.cache.get('O_lines', np.zeros((0, 4))),
                                                           None, u):
                continue
            keep.append(g)
        gaps = keep
    items = [dict(box=gap_box(g, 2 * u), g=g) for g in gaps]
    out = []
    for grp in cluster(items, s['edge_cluster'] * u):
        gs = [it['g'] for it in grp]
        box = clip_box([int(v) for v in union_box(it['box'] for it in grp)], pair.LO.shape)
        total = sum(g['length'] for g in gs) / u
        mass = sum(g['length'] / u * g['contrast'] for g in gs)
        vert = [g for g in gs if g['from_vertical'] < 25 and g['seg_length'] >= 25 * u]
        ends = any(g['at_end'] for g in gs)
        smooth_sides = None
        if cls == 'lost':
            kind = 'pole or post' if vert else 'edge'
            if ends and vert:
                kind = 'pole or post (end)'
            elif ends:
                kind = 'structure end'
        else:
            kind = 'edge'
            if all(g['contrast'] <= s['seam_max_contrast'] for g in gs) and max(g['length'] for g in gs) >= s['seam_min_len'] * u:
                kind = 'seam'
                angles = [np.degrees(np.arctan2(g['y1'] - g['y0'], g['x1'] - g['x0'])) % 180 for g in gs if g['length'] >= 8 * u]
                if any(70 <= abs(a - b) <= 110 for i, a in enumerate(angles) for b in angles[i + 1:]):
                    kind = 'square patch seam'
        v = mass / (20 * 0.2)
        fcls = cls
        if cls == 'invented' and 'seam' in kind:
            x0, y0, x1, y1 = grow_box(box, 10 * u, zone.shape)
            if zone[y0:y1, x0:x1].any():
                fcls, kind = 'left_behind', 'patch seam' if kind == 'seam' else kind
            v *= 1.5
        out.append(dict(cls=fcls, kind=kind, box=box, check='edges', score=v,
                        measured=dict(gaps=len(gs), gap_units=round(total, 1), contrast=round(float(np.median([g['contrast'] for g in gs])), 3),
                                      matched=round(float(np.median([g['matched'] for g in gs])), 3),
                                      longest_segment_units=round(max(g['seg_length'] for g in gs) / u, 1),
                                      in_zone=round(float(np.mean([g['in_zone'] for g in gs])), 2)),
                        _gaps=gs))
    return out


def blob_findings(pair: Pair, res: dict, cls: str) -> list[dict]:
    u = pair.u
    lights = pair.lights()
    out = []
    for b in res['changes']:
        r = 1.6 * b['sigma']
        box = clip_box([int(b['x'] - r), int(b['y'] - r), int(b['x'] + r) + 1, int(b['y'] + r) + 1], pair.LO.shape)
        lit = 'texture_ratio' in b
        kind = 'lamp head' if lit else 'compact object'
        v = (b['sigma'] / u) * (b['contrast'] / 0.15) / 3.0
        out.append(dict(cls=cls, kind=kind, box=box, check='blobs', score=v,
                        measured=dict(sigma_units=round(b['sigma'] / u, 2), contrast=round(b['contrast'], 3),
                                      salience=round(b['salience'], 2), sharp=round(b['sharp'], 3),
                                      matched=round(b['matched'], 3)), _blob=b))
    return out


def tile_findings(pair: Pair, res: dict) -> list[dict]:
    out = []
    for name, comps in (('smeared', res['smeared']), ('invented', res['invented']), ('replaced', res['replaced'])):
        for c in comps:
            r = c['ratio']
            v = np.sqrt(c['tiles']) * abs(np.log(max(r, 1e-3))) / 1.2
            kind = 'detail' if name == 'smeared' else 'texture'
            if name == 'replaced':
                v = np.sqrt(c['tiles']) * (1 - c['corr']) * 1.5
                kind = 'content replaced'
            cls = 'invented' if name == 'replaced' else name
            if name == 'smeared' and c.get('redrawn', 0) >= 0.5:
                kind = 'detail redrawn'
                v = max(v, np.sqrt(c['tiles']) * (1 - c['detail_corr']) / 0.15)
            if name == 'smeared' and c['lit'] >= 0.5:
                kind += ' (lit area)'
            if name == 'invented' and c['lit'] >= 0.5:
                # the original's lit glass redrawn with new marks (a blotchy darkening): the glass is
                # smeared rather than something new invented
                cls, kind = 'smeared', 'lit glass redrawn'
            out.append(dict(cls=cls, kind=kind, box=c['box'], check='detail', score=float(v),
                            measured=dict(tiles=c['tiles'], ratio=round(r, 3), extreme=round(c['extreme'], 3), corr=round(c['corr'], 3),
                                          detail_corr=round(c.get('detail_corr', 1.0), 3),
                                          lines=round(c['lines'], 3), energy_o=c['energy_o'], energy_f=c['energy_f'])))
    return out


def fill_findings(pair: Pair, recs: list[dict]) -> list[dict]:
    out = []
    for r in recs:
        for k in r['kinds']:
            if k == 'busy':
                f = dict(cls='invented', kind='drawn into removal', score=np.log(r['busy']) * 1.2)
            elif k == 'green':
                f = dict(cls='invented', kind='grass in removal', score=r['green_gain'] * 10)
            elif k == 'flat':
                f = dict(cls='left_behind', kind='flat patch', score=-np.log(max(r['flat'], 1e-3)) * 0.8)
            else:
                f = dict(cls='left_behind', kind='ghost shadow', score=r['darker'] / 0.12)
            f.update(box=r['box'], check='fills', measured=dict(object=r['object'], busy=round(r['busy'], 3), flat=round(r['flat'], 3),
                                                                 green_gain=round(r['green_gain'], 3), darker=round(r['darker'], 3)))
            out.append(f)
    return out


def text_findings(recs: list[dict]) -> list[dict]:
    out = []
    for r in recs:
        if r['kind'] == 'letter changed':
            cls, box, v = 'invented', r['worst_box'], 2.0 * (1 - r['worst'])
        elif r['kind'] == 'text invented':
            cls, box, v = 'invented', r['box'], 2.0
        else:
            cls, box, v = 'smeared', r['box'], 2.0 * (1 - r['word'])
        out.append(dict(cls=cls, kind=r['kind'], box=list(box), check='text', score=float(v),
                        measured={k: r.get(k) for k in ('text_o', 'text_f', 'conf', 'word', 'worst', 'corr', 'glyphs', 'source')}))
    return out


def halo_findings(recs: list[dict]) -> list[dict]:
    out = []
    for r in recs:
        g = r.get('glow_f', 0.0)
        v = max(g / 0.1, r.get('lamp_excess', 0.0) / 0.45)
        out.append(dict(cls='halo', kind=r['halo'], box=r['box'], check='halo', score=float(v),
                        measured={k: r[k] for k in ('glow_f', 'glow_added', 'falls', 'lamp_excess', 'lamp_core') if k in r}))
    return out


def drawn_over(pair: Pair, lost: list[dict]) -> list[dict]:
    """A lost compact object whose place the final fills with its own texture (brick, siding,
    a wall carried over it) rather than a smooth fill: something was drawn over it."""
    s, u = pair.s, pair.u
    out = []
    g = max(1, int(round(u)))
    for f in lost:
        if f['kind'] != 'compact object':
            continue
        x0, y0, x1, y1 = f['box']
        sl = (slice(max(0, y0 - g), y1 + g), slice(max(0, x0 - g), x1 + g))
        fo, ff = pair.band('O', 'fine')[sl], pair.band('F', 'fine')[sl]
        mo, mf = pair.band('O', 'medium')[sl], pair.band('F', 'medium')[sl]
        do, df = pair.band('O', 'micro')[sl] + fo, pair.band('F', 'micro')[sl] + ff
        eo = float((fo ** 2 + mo ** 2).mean())
        ef = float((ff ** 2 + mf ** 2).mean())
        cd = float((do * df).sum() / np.sqrt((do ** 2).sum() * (df ** 2).sum() + 1e-12))
        if eo <= 0 or ef / eo < s['drawn_energy'] or cd >= s['drawn_corr']:
            continue
        out.append(dict(cls='invented', kind='drawn over a lost object', box=list(f['box']), check='blobs+detail',
                        score=float(f['score']) * (ef / eo) / s['drawn_energy'],
                        measured=dict(energy_ratio=round(ef / eo, 3), detail_corr=round(cd, 3), lost=f['measured'])))
    return out


def merge(findings: list[dict], u: float) -> list[dict]:
    """One finding per place and class: overlapping same-class findings are combined."""
    out = []
    for cls in sorted({f['cls'] for f in findings}):
        group = [f for f in findings if f['cls'] == cls]
        for grp in cluster(group, 8 * u):
            if len(grp) == 1:
                out.append(grp[0])
                continue
            grp.sort(key=lambda f: -f['score'])
            head = dict(grp[0])
            head['box'] = union_box(f['box'] for f in grp)
            checks = sorted({f['check'] for f in grp})
            head['check'] = '+'.join(checks)
            head['score'] = float(grp[0]['score'] + 0.5 * sum(f['score'] for f in grp[1:]))
            head['also'] = [dict(kind=f['kind'], check=f['check'], box=f['box'], score=round(f['score'], 3), measured=f['measured'])
                            for f in grp[1:]]
            out.append(head)
    return out


def analyze(pair: Pair, det_o: list[dict], det_f: list[dict], words_o: list[dict], words_f: list[dict]) -> dict:
    """All checks on one pair; returns findings, intended changes and the raw measurements."""
    s, u = pair.s, pair.u
    model = wanted.model(pair, det_o, det_f)
    zone = model['zone']
    sky = pair.sky()
    blind = pair.blind()
    lit = pair.lit_areas()
    # lost structure: the original's edges and blobs the final does not show
    lamp_zone = pair.lamp_zone()
    lost_e = structure.edge_gaps(pair, 'O', zone, blind | (lit & ~lamp_zone) | pair.border(), soft=lit & lamp_zone)
    pair.cache['O_lines'] = lost_e.get('seg_lines', np.zeros((0, 4)))
    # thin lines of the original outside the removal zones (poles, posts): a blob on one of them
    # inside a zone or against the sky still counts (a lamp head on a pole in front of a car)
    import cv2 as cv
    near = np.zeros(zone.shape, np.uint8)
    strong_lines = np.zeros(zone.shape, np.uint8)
    for (x0, y0, x1, y1), ok, paint, thn, con in zip(lost_e['seg_lines'], lost_e['seg_usable'], lost_e['seg_paint'],
                                                      lost_e['seg_thin'], lost_e['seg_contrast']):
        if paint or con < s['edge_min_contrast']:
            continue
        cv.line(strong_lines, (int(x0), int(y0)), (int(x1), int(y1)), 1, 1)
        if ok and thn:
            cv.line(near, (int(x0), int(y0)), (int(x1), int(y1)), 1, max(1, int(4 * u)))
    near = near > 0
    pair.cache['strong_lines'] = strong_lines > 0
    lost_b = structure.blob_changes(pair, 'O', zone, blind | (sky & ~near) | lit, near)
    lost_b['changes'] += structure.lamp_changes(pair, zone)
    # invented structure: the final's edges and blobs the original does not show
    # the original's lit glass turns dark on purpose and shows frames it hid: not an invention
    # (and what the final drew where the original shows nothing - black or glare - is not compared)
    no_view = dilate(blind, upx(4, u)) | dilate(sky, upx(3, u)) | lit | pair.border()
    inv_e = structure.edge_gaps(pair, 'F', zone, no_view)
    inv_b = structure.blob_changes(pair, 'F', np.zeros_like(zone), no_view)
    tiles = detail.tiles(pair, zone)
    fills = detail.fills(pair, model['objects'], zone)
    txt = text.changes(pair, words_o, words_f)
    halos = halo.glows(pair, words_o, zone)
    objs = leftover.objects(pair, model)
    findings = (edge_findings(pair, lost_e, 'lost', zone) + edge_findings(pair, inv_e, 'invented', zone)
                + blob_findings(pair, lost_b, 'lost') + blob_findings(pair, inv_b, 'invented')
                + drawn_over(pair, blob_findings(pair, lost_b, 'lost'))
                + tile_findings(pair, tiles) + fill_findings(pair, fills) + text_findings(txt)
                + halo_findings(halos) + objs)
    findings = merge(findings, u)
    for f in findings:
        f['box'] = [int(v) for v in clip_box(f['box'], pair.LO.shape)]
        f['rank_score'] = float(f['score'] * CLASS_WEIGHT.get(f['cls'], 1.0) * f.pop('weight', 1.0))
        f['severity'] = f.get('severity') or severity(f['rank_score'], s)
    findings.sort(key=lambda f: -f['rank_score'])
    for i, f in enumerate(findings, 1):
        f['id'] = f'F{i:03d}'
    for o in model['objects']:
        for k in [k for k in o if k.startswith('_')]:
            o.pop(k)
    intended = dict(
        removed=[o for o in model['objects'] if o['status'] == 'removed'],
        paint_segments_original=lost_e.get('paint_segments', 0),
        paint_segments_final=inv_e.get('paint_segments', 0),
    )
    stats = dict(edges_lost=dict(samples=lost_e['samples'], segments=lost_e['segments'], median_ratio=lost_e.get('median_ratio')),
                 edges_invented=dict(samples=inv_e['samples'], segments=inv_e['segments'], median_ratio=inv_e.get('median_ratio')),
                 blobs_original=lost_b['blobs'], blobs_final=inv_b['blobs'], tile_px=tiles['tile_px'],
                 usable_tiles=tiles['usable_tiles'], tile_median_ratio=tiles['median_ratio'],
                 sky_fraction=float(sky.mean()), zone_fraction=float(zone.mean()),
                 words_original=len(words_o), words_final=len(words_f), objects=model['objects'])
    return dict(findings=findings, intended=intended, stats=stats, zone=zone)
