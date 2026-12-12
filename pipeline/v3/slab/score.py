"""Score two registered slabs with one frozen inventory and independent references."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from . import common as c, condition, sweep
from .__main__ import load_items


def scores(daylight, im, cm, lot, rows, ground, units, paint, objects, keep, features):
    kinds, _, tally = sweep.screen(im, daylight, cm, units)
    condition_scores, _ = condition.count_present(daylight, im, cm, rows, ground, units)
    delta = np.max(np.abs(daylight.astype(np.int16) - im), axis=2)
    fixture_classes = np.isin(cm, c.KEPT) & lot
    rows_kept = condition_scores['crack']
    verified = [r for r in features if r.get('verified') is True or r.get('confidence') == 'verified']
    return dict(paint=tally['by_kind']['paint'], ghost=tally['by_kind']['vehicle_ghost'],
                cracks_kept=rows_kept['present'], cracks_total=rows_kept['found'],
                fixture_damage=int(((delta > 12) & fixture_classes).sum()),
                reference_paint_screen_px=int((kinds['paint'] & c.dilate(paint, units.pm(1))).sum()),
                reference_ghost_screen_px=int((kinds['vehicle_ghost'] & c.dilate(objects, units.pm(1))).sum()),
                source_like_vehicle_px=int(((delta <= 12) & objects & lot & ~keep).sum()),
                source_like_paint_px=int(((delta <= 12) & paint & lot & ~objects & ~keep).sum()),
                reference_fixture_damage_px=int(((delta > 12) & keep & lot & ~objects & ~paint).sum()),
                verified_features=[dict(id=f['id'], type=f['type'],
                    source_like_share=round(float((delta[c.sl(f['box'])] <= 12).mean()), 4)) for f in verified])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('daylight', 'lot', 'baseline', 'candidate', 'objects', 'keep', 'ref-paint', 'ref-features', 'out'):
        p.add_argument('--' + field, type=Path, required=True)
    a = p.parse_args()
    cv.setNumThreads(6)
    daylight = c.read(a.daylight)
    shape = daylight.shape[:2]
    lot, objects, keep, paint = [c.read_mask(path, shape) for path in (a.lot, a.objects, a.keep, a.ref_paint)]
    cm = c.read_class_map(a.baseline / 'map.png')
    rows, ground = [load_items(a.baseline / 'work', k) for k in ('conditions', 'ground')]
    units = c.Units(shape[1])
    raw_features = c.load(a.ref_features)
    feats = raw_features if isinstance(raw_features, list) else raw_features['features']
    result = {}
    for key, directory in [('baseline', a.baseline), ('candidate', a.candidate)]:
        im = c.read(directory / 'slab.png')
        if im.shape != daylight.shape or cm.shape != shape:
            p.error('all scoring inputs must share the daylight frame')
        result[key] = scores(daylight, im, cm, lot, rows, ground, units, paint, objects, keep, feats)
    before, after = result['baseline'], result['candidate']
    metrics = ('paint', 'ghost', 'cracks_kept', 'fixture_damage')
    result['delta'] = {k: after[k] - before[k] for k in metrics}
    result['non_regression'] = all(after[k] >= before[k] if k == 'cracks_kept' else after[k] <= before[k] for k in metrics)
    c.dump(a.out, result)
    print({k: result[k] for k in ('delta', 'non_regression')}, flush=True)


if __name__ == '__main__':
    main()
