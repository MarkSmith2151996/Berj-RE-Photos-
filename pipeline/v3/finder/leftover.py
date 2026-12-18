"""Leftovers: vehicles and people still in the final, fragments and invented objects.

Uses the object inventory of ``wanted.model`` (the detector on both images plus the structure
correlation inside each outline). A person still standing anywhere is left behind. A vehicle the
final still shows is left behind when it stands among vehicles that were removed (it belongs to
the cleared ground); elsewhere (a neighbouring lot, the far road) it is listed at low severity
for the reviewer to judge. A partly removed object is a fragment. An object only the final has
is invented.
"""
from __future__ import annotations

import numpy as np

from .common import box_gap, dilate, erode, upx
from .scene import Pair

VEHICLES = {'car', 'truck', 'bus', 'motorcycle', 'bicycle'}


def interior(pair: Pair, o: dict) -> dict | None:
    """What of a partly removed object's body the final still shows: the detail energy inside
    its outline (final over original) and its tone against the ground ring in both images."""
    sh = o.get('_shape')
    if sh is None:
        return None
    u = pair.u
    ys, xs = sh.sl()
    inner = erode(sh.mask, upx(1.5, u))
    ring = dilate(sh.mask, upx(6, u)) & ~dilate(sh.mask, upx(2, u))
    if inner.sum() < 12 or ring.sum() < 12:
        return None
    eo = pair.band('O', 'fine')[ys, xs] ** 2 + pair.band('O', 'medium')[ys, xs] ** 2
    ef = pair.band('F', 'fine')[ys, xs] ** 2 + pair.band('F', 'medium')[ys, xs] ** 2
    LO, LF = pair.LO[ys, xs], pair.LF[ys, xs]
    return dict(energy_kept=float(ef[inner].mean() / max(float(eo[inner].mean()), 1e-9)),
                tone_o=float(np.median(LO[inner]) - np.median(LO[ring])),
                tone_f=float(np.median(LF[inner]) - np.median(LF[ring])))


def objects(pair: Pair, model: dict) -> list[dict]:
    u, s = pair.u, pair.s
    objs = model['objects']
    removed = [o for o in objs if o['source'] == 'original' and o['status'] in ('removed', 'partial')]
    out = []
    for o in objs:
        size = float(np.sqrt(o['area']))
        if size < 6 * u:
            continue
        what = 'person' if o['cls'] == 'person' else 'vehicle'
        meas = dict(object=o['id'], detector_class=o['cls'], conf=o['conf'], structure_corr=o['structure_corr'],
                    final_iou=o['final_iou'], size_units=round(size / u, 1))
        if o['status'] == 'kept':
            if what == 'person':
                if o['conf'] >= s['person_conf']:
                    out.append(dict(cls='left_behind', kind='person', box=o['box'], check='objects', score=2.5, measured=meas))
                continue
            near = [r for r in removed if r['id'] != o['id'] and box_gap(o['box'], r['box']) < 1.0 * size]
            # (a weak detection among removed cars is often a roof unit, a corral or a wall:
            # it is listed as kept, at low severity, for the reviewer)
            if near and o['conf'] >= s['vehicle_conf']:
                out.append(dict(cls='left_behind', kind='vehicle among removed ones', box=o['box'], check='objects',
                                score=2.0 + 0.1 * min(len(near), 5), measured=dict(meas, removed_nearby=len(near))))
            else:
                out.append(dict(cls='left_behind', kind='vehicle kept', box=o['box'], check='objects',
                                score=0.5 * min(1.0, size / (40 * u)), measured=meas, weight=0.6))
        elif o['status'] == 'partial':
            # a fragment keeps part of the body: its detail and its tone against the ground (a car
            # removed cleanly leaves only the curbs and lines its outline crossed)
            body = interior(pair, o)
            if body is None:
                continue
            meas.update({k: round(v, 3) for k, v in body.items()})
            same_tone = body['tone_o'] * body['tone_f'] > 0 and abs(body['tone_f']) >= s['ghost_tone'] * abs(body['tone_o'])
            if body['energy_kept'] < s['ghost_energy'] or not same_tone:
                continue
            out.append(dict(cls='left_behind', kind=f'{what} fragment or ghost', box=o['box'], check='objects',
                            score=1.5 + 2 * o['structure_corr'] + min(2.0, body['energy_kept']), measured=meas))
        elif o['status'] == 'new':
            out.append(dict(cls='invented', kind=f'{what} appeared', box=o['box'], check='objects', score=2.0, measured=meas))
    return out
