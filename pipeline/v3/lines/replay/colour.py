"""Measure paint colour in the trace's own image frame without moving geometry."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union

from .audit import loop_to_replay
from .render import clip, stripes


def loop_geometry(data: dict) -> dict:
    replay = loop_to_replay(data)
    for z, raw in zip(replay['zones'], data.get('zones', [])):
        z['color'] = raw.get('color')
        ring = raw['outline']
        for kind in ('edges', 'stripes'):
            for i, seg in enumerate(raw.get(kind, [])):
                if isinstance(seg, dict):
                    if not seg.get('painted', True):
                        continue
                    seg = (seg.get('points') or seg.get('segment') or
                           ([ring[i], ring[(i+1) % len(ring)]] if kind == 'edges' and i < len(ring) else None))
                if seg is not None and np.asarray(seg).ndim == 2:
                    replay['lines'].append(dict(id=f"{z['id']}/{kind}/{i+1}",
                                                kind='stripe' if kind == 'stripes' else 'zone_edge',
                                                zone=z['id'], points=seg, color=z['color']))
    return replay


def samples(lab: np.ndarray, points, offset: np.ndarray, pitch: float) -> tuple:
    """Compare centerline paint to flanks; keep only locally supported bright/chromatic ridges."""
    center, flank, delta = [], [], []
    h, w = lab.shape[:2]
    gap = float(np.clip(pitch*.13, 2.5, 14))
    for a, b in zip(np.asarray(points, float) - offset, np.asarray(points, float)[1:] - offset):
        length = np.linalg.norm(b-a)
        if length < 1:
            continue
        normal = (b-a)[::-1]*[-1, 1]/length
        loc = a + np.linspace(.06, .94, min(200, max(3, int(length))))[:, None]*(b-a)
        xyz = loc[:, None, :] + np.array([0, -gap, gap])[None, :, None]*normal
        valid = ((xyz >= 0) & (xyz <= [w-1, h-1])).all(axis=(1, 2))
        xyz = xyz[valid].astype(np.float32).reshape(-1, 3, 2)
        if not len(xyz):
            continue
        z = cv.remap(lab, xyz[..., 0], xyz[..., 1], cv.INTER_LINEAR)
        c, x, y = z.transpose(1, 0, 2)
        bg = (x+y)/2
        d = c-bg
        noise = np.linalg.norm(x-y, axis=1)
        # Reject single edges: the center must be distinct from both pavement flanks.
        support = ((d[:, 0] > np.maximum(3, .7*abs(x[:, 0]-y[:, 0]))) |
                   (abs(d[:, 2]) > np.maximum(3, .75*abs(x[:, 2]-y[:, 2]))))
        support &= np.minimum(np.linalg.norm(c-x, axis=1), np.linalg.norm(c-y, axis=1)) > np.maximum(3, .6*noise)
        center.extend(c[support]); flank.extend(bg[support]); delta.extend(d[support])
    return np.asarray(center).reshape(-1, 3), np.asarray(flank).reshape(-1, 3), np.asarray(delta).reshape(-1, 3)


def label(image: np.ndarray, data: dict, *, offset=(0, 0)) -> tuple[dict, dict]:
    """Fit each available semantic family from this image; abstain on weak/mixed support."""
    result = deepcopy(data)
    lab = cv.cvtColor(image.astype(np.float32)/255, cv.COLOR_BGR2LAB)
    sizes = [np.linalg.norm(np.diff(s['points'], axis=0), axis=1).sum() for s in data['lines']
             if s['kind'] == 'stall_line']
    pitch = np.median(sizes)*.52 if sizes else min(image.shape[:2])*.02
    offset = np.asarray(offset)
    by_zone = defaultdict(list)
    zones = {z['id']: z for z in result['zones']}
    measurements, grid_segments = {}, {}
    for line in result['lines']:
        m = samples(lab, line['points'], offset, pitch)
        measurements[line['id']] = m
        by_zone[line.get('zone')].append(m)
    for grid in result['grids']:
        segments = list(stripes(unary_union([clip(zones[i]) for i in grid['zones']]), grid))
        ids = []
        for j, segment in enumerate(segments):
            ident = f"{grid['id']}/stripe/{j+1}"
            m = samples(lab, segment, offset, pitch)
            measurements[ident] = m
            ids.append(ident)
            for zi in grid['zones']:
                hit = clip(zones[zi]).intersection(LineString(segment))
                for part in getattr(hit, 'geoms', (hit,)):
                    if part.geom_type == 'LineString' and part.length > 1:
                        by_zone[zi].append(samples(lab, list(part.coords), offset, pitch))
        grid_segments[grid['id']] = ids

    def combine(parts):
        return tuple(np.concatenate(x) for x in zip(*parts)) if parts else tuple(np.empty((0, 3)) for _ in range(3))

    # A high-confidence stroke contributes one vote. Learn the blue/yellow poles
    # from signed b* displacement, with an achromatic band from local background.
    eligible = [np.median(d[:, 1:], axis=0) for _, _, d in measurements.values() if len(d) >= 5]
    ab = np.asarray(eligible).reshape(-1, 2)
    neutral = ab[abs(ab[:, 1]) < 3]
    origin = np.median(neutral, axis=0) if len(neutral) else np.zeros(2)
    noise = max(2.5, float(np.percentile(abs(neutral[:, 1]-origin[1]), 90)*2)) if len(neutral) else 2.5
    clusters = {'white': origin}
    for name, sign in [('yellow', 1), ('blue', -1)]:
        tail = ab[sign*(ab[:, 1]-origin[1]) > noise]
        if len(tail) >= 2:
            clusters[name] = np.median(tail, axis=0)

    def decision(m, old):
        c, bg, d = m
        color = 'unclear'
        med = np.median(d, axis=0) if len(d) else None
        if len(d) >= 5:
            # Require both the measured sign and separation from the learned neutral pole.
            b = d[:, 2]-origin[1]
            votes = {'yellow': b > noise, 'blue': b < -noise,
                     'white': (abs(b) <= noise) & (d[:, 0] > 3)}
            name = max(votes, key=lambda n: votes[n].mean())
            if name in clusters and votes[name].mean() >= .55:
                if name == 'white' or abs(med[2]-clusters[name][1]) < abs(med[2]-origin[1]):
                    color = name
        return dict(previous=old, measured_color=color, color=old if color == 'unclear' else color,
                    samples=len(d), lab=np.median(c, axis=0).astype(float).round(3).tolist() if len(c) else None,
                    pavement_lab=np.median(bg, axis=0).astype(float).round(3).tolist() if len(bg) else None,
                    delta_lab=med.astype(float).round(3).tolist() if med is not None else None)

    ledger = {}
    for key in ('lines', 'zones', 'grids'):
        ledger[key] = {}
        for rec in result[key]:
            ident = rec['id']
            if key == 'zones':
                m = combine(by_zone[ident])
            elif key == 'grids':
                m = combine([measurements[i] for i in grid_segments[ident]])
            else:
                m = measurements[ident]
            row = decision(m, rec.get('color'))
            ledger[key][ident] = row
            if row['measured_color'] != 'unclear':
                rec['color'] = row['color']
    ledger['grid_stripes'] = {grid: {i: decision(measurements[i], None) for i in ids}
                              for grid, ids in grid_segments.items()}
    ledger['clusters_delta_ab'] = {k: v.round(3).tolist() for k, v in clusters.items()}
    ledger['neutral_band_b'] = noise
    ledger['summary'] = {k: dict(changed=sum(r['previous'] != r['color'] for r in ledger[k].values()),
                                measured=dict(Counter(r['measured_color'] for r in ledger[k].values())),
                                retained_white=sum(r['color'] == 'white' for r in ledger[k].values()))
                         for k in ('lines', 'zones', 'grids')}
    return result, ledger


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'trace', 'out', 'measurements'):
        p.add_argument(name, type=Path)
    p.add_argument('--loop', action='store_true')
    p.add_argument('--crop-to-lot', action='store_true', help='source is a raw crop at the loop lot_box origin')
    a = p.parse_args()
    data = json.loads(a.trace.read_text())
    image = cv.imread(str(a.source))
    if image is None:
        raise SystemExit(f'Source image not readable: {a.source}')
    offset = data['lot_box'][:2] if a.crop_to_lot else (0, 0)
    if a.crop_to_lot and tuple(np.subtract(data['lot_box'][2:], offset)) != image.shape[1::-1]:
        raise SystemExit('Source dimensions do not match the declared lot crop')
    output, log = label(image, loop_geometry(data) if a.loop else data, offset=offset)
    a.out.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    a.measurements.write_text(json.dumps(log, indent=2, allow_nan=False)+'\n')
