"""Stage 6b: self-inspection with the existing inspector v3 and the independent pair review."""
from __future__ import annotations

import time
from pathlib import Path

from pipeline.v3.inspect import v3
from pipeline.v3.inspect.run import detect

from .common import Run, StageError, dump, image, load, mask, px, sha
from .masks import weights


def inspect(run: Run) -> dict:
    folder, masks, clear, cond = (run.dir(k) for k in ('inspect', 'masks', 'clear', 'condition'))
    result = Path(run.options.get('inspect_image', cond / 'master.png')).resolve()
    if image(result).shape[:2] != run.shape:
        raise StageError('inspect_image must be in the native photo frame')
    edit_path = Path(run.options.get('inspect_edit', clear / 'edit.png')).resolve()
    active = mask(edit_path)
    if active.shape != run.shape:
        raise StageError('inspect_edit must be in the native photo frame')
    s = run.s
    rows = load(masks / 'detections.json')['detections']
    if (masks / 'objects.json').exists():       # temporary objects the vision model listed
        rows = rows + load(masks / 'objects.json')['detections']
    items = {i['id']: i for i in load(masks / 'items.json')}
    targets = [dict(r, decision=items[r['id']]['decision']) for r in rows if r['id'] in items]
    dump(folder / 'base_detections.json', dict(image_sha256=sha(run.base), detections=targets))
    detect(result, weights(), active, folder / 'result_detections.json')
    layers = [dict(row, path=str(cond / row['path'])) for row in load(cond / 'condition.json')['layers']]
    spec = dict(base=str(run.base), result=str(result), edit=str(edit_path), lot=str(masks / 'lot.png'),
                paint=str(masks / 'paint.png'), fixtures=str(clear / 'keep.png'), grass=str(masks / 'grass.png'),
                objects=str(masks / 'body.png'), condition=str(masks / 'water.png'), signs={}, layers=layers,
                base_detections=str(folder / 'base_detections.json'), result_detections=str(folder / 'result_detections.json'),
                edge_objects=str(masks / 'body.png'), edge_paint=str(masks / 'paint.png'),
                features=str(cond / 'features.json'), feature_masks=str(cond / 'feature_masks'),
                edge_band_px=px(24, s, 4))
    dump(folder / 'manifest.json', spec)
    # A pair review belongs to one result image. Its per-batch answers are cached by folder,
    # so a review of an older result is moved aside whole, never topped up.
    vision, record = folder / 'vision', folder / 'vision' / 'vision.json'
    if vision.exists() and not (record.exists() and load(record).get('result_sha256') == sha(result)):
        vision.rename(folder / f'vision-previous-{time.strftime("%H%M%S")}')
    vision_calls = 0
    if not run.flag('skip_vision') and not record.exists():
        from pipeline.v3.cleanslate.concrete import dilate
        from pipeline.v3.inspect.checks import sl
        from pipeline.v3.inspect.run import bbox, windows
        from pipeline.v3.inspect.vision import review
        vicinity = dilate(active, 120)
        tiles = [b for b in windows(active.shape, bbox(active, 120), 720, 540) if vicinity[sl(b)].any()]
        batches = (len(tiles) + 3) // 4
        allowed = min(batches, run.left('vision'), int(run.options.get('inspect_vision_cap', 4)))
        if allowed:
            run.log(f'inspect: independent pair review, {allowed} of {batches} batches')
            review(spec, vision, only=set(range(allowed)))
            vision_calls = allowed
    if record.exists():
        spec['vision'] = str(record)
        dump(folder / 'manifest.json', spec)
    report = v3.inspect(spec, folder / 'v3')
    removed = {i['id'] for i in items.values() if i['decision'] == 'remove'}
    states, not_cleared = {}, []
    for row in report.get('objects', []):
        if row['id'] in removed:
            states[row['state']] = states.get(row['state'], 0) + 1
            if row['state'] != 'changed':       # the inspector does not flag an untouched removal as serious
                not_cleared.append(dict(id=row['id'], state=row['state'], changed=round(row['changed'], 3), box=list(row['box'])))
    by_type = {}
    for flag in report['flags']:
        by_type[flag['type']] = by_type.get(flag['type'], 0) + 1
    summary = dict(flags=len(report['flags']), serious=report['serious'], by_type=by_type, removed_item_states=states,
                   removed_not_cleared=not_cleared, outside_changed_pixels=report['outside_changed_pixels'],
                   vision_batches=vision_calls, leftover_detections=len(load(folder / 'result_detections.json')['detections']),
                   edge_band_px=spec['edge_band_px'])
    dump(folder / 'inspect.json', summary)
    return {k: (len(v) if k == 'removed_not_cleared' else v) for k, v in summary.items()}
