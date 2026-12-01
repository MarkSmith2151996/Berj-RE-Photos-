"""Replay the Fraser fixture traces, then publish binary masks in the V1 frame.

Run as `python -m pipeline.v3.round2.protection` (private exchange defaults).
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from ..lane2.evidence import BASE, OUT, load
from ..lane2.scene import FRAME, BASE_SHA256, draw, guided_wire


def save(path, image):
    """Make each published PNG/JPEG individually atomic for concurrent readers."""
    tmp = path.with_name('.' + path.name)
    if not cv.imwrite(str(tmp), image):
        raise OSError(tmp)
    tmp.replace(path)


def mask(path):
    im = load(path, cv.IMREAD_UNCHANGED)
    if im.shape != FRAME[::-1] or im.dtype != np.uint8 or np.any((im != 0) & (im != 255)):
        raise ValueError(f'Expected binary native-frame mask: {path}')
    return im


def fixture_sources(base, lane, out):
    """Render pre-RE012 traces; preserve visible foreground strands, not their shadows."""
    spec = json.loads((lane/'traces.json').read_text())
    gray = cv.cvtColor(base, cv.COLOR_BGR2GRAY)
    raw = np.zeros_like(gray)
    front = np.zeros_like(gray)
    corral = np.zeros_like(gray)
    fixtures = Counter()
    for ident, kind, _, _, rings, strokes, shadows in spec['fixtures']:
        part = np.zeros_like(gray)
        if kind in ('overhead_wire', 'guy_wire'):
            # Restrict costly morphology to a padded ROI around the actual guide.
            xy = np.concatenate([np.array(s[1:]).reshape(-1, 2) for s in strokes])
            a,b = np.maximum(0, xy.min(axis=0)-20)
            c,d = np.minimum(FRAME, xy.max(axis=0)+21)
            local = [[s[0], *(np.array(s[1:]).reshape(-1,2)-[a,b]).ravel()] for s in strokes]
            part[b:d,a:c] = guided_wire(gray[b:d,a:c], local)
            front |= part
        else:
            draw(part, rings, strokes)
        if ident.startswith('corral-36'):
            # These native source traces are the sign faces, uprights and rails
            # visibly crossing the parked cars. Never promote traced shadows.
            corral |= part
            front |= part
        draw(part, [], shadows)
        raw |= part
        fixtures[kind] += 1
    for row in json.loads((lane/'evidence/sam/proposals.json').read_text()):
        if row['id'] in spec['accepted_solids']:
            a,b,_,_ = row['context']; x,y,u,v = row['bbox']
            raw[y:v,x:u] |= load(lane/row['path'], cv.IMREAD_GRAYSCALE)[y-b:v-b,x-a:u-a]
            fixtures[row['class']] += 1
    # These source-reviewed pole core polygons correct the older coarse traces.
    for row in json.loads((lane/'vehicle_keep_exceptions.json').read_text()):
        cv.fillPoly(front,[np.asarray(row['polygon'], np.int32)],255)
    for name, image in [('raw',raw), ('front',front), ('corral36',corral)]:
        save(out/f'{name}.png',image)
    (out/'fixtures.json').write_text(json.dumps(fixtures,indent=2)+'\n')


def publish(base, out, lane, proof):
    from .overlay import render
    manifest = out/'lane1/items.json'
    rows = json.loads(manifest.read_text())
    if not rows or len(rows) != len({int(r['id']) for r in rows}):
        raise ValueError('Empty manifest or duplicate IDs')
    bodies = np.zeros(FRAME[::-1],np.uint8); fixed = np.zeros_like(bodies)
    for row in rows:
        body = mask(out/'lane1'/row['body'])
        if row['decision'] == 'protected':
            fixed |= body
        elif row['decision'] in ('remove','unsure'):
            bodies |= body
        else:
            raise ValueError(row['decision'])
    raw, front, corral = [mask(proof/f'{n}.png') for n in ('raw','front','corral36')]
    keep = (raw & ~bodies) | front | fixed
    labels = load(lane/'markings_label.png',cv.IMREAD_UNCHANGED)
    if labels.shape != bodies.shape:
        raise ValueError('Incorrect markings frame')
    paint = np.uint8(labels != 0)*255 & ~bodies
    save(out/'keep.png',keep); save(out/'paint.png',paint)
    old = mask(lane/'keep_mask.png')
    gain = corral & keep & ~old
    stats = dict(base_sha256=BASE_SHA256,manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                 keep_pixels=cv.countNonZero(keep),paint_pixels=cv.countNonZero(paint),
                 fixtures=json.loads((proof/'fixtures.json').read_text()),
                 foreground_inside_body=cv.countNonZero(front & bodies),
                 corral36_traced=cv.countNonZero(corral),corral36_kept=cv.countNonZero(corral & keep),
                 corral36_restored=cv.countNonZero(gain),items={})
    (out/'removals').mkdir(exist_ok=True)
    allowed = ~(keep | paint)
    for row in rows:
        if row['decision'] != 'remove':
            continue
        env = mask(out/'lane1'/row['envelope']); result = env & allowed
        path = out/'removals'/f"{int(row['id'])}.png"
        save(path,result)
        if not np.array_equal(mask(path),result):
            raise ValueError(f'Roundtrip mismatch {path}')
        stats['items'][row['id']] = dict(removal_pixels=cv.countNonZero(result),
            keep_excluded=cv.countNonZero(env & keep), paint_excluded=cv.countNonZero(env & paint))
    render(base,out,lane,rows,keep,paint,gain,stats)
    (proof/'metrics.json').write_text(json.dumps(stats,indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exchange',type=Path,default=OUT.parent)
    parser.add_argument('--base',type=Path,default=BASE)
    parser.add_argument('--phase',choices=['all','trace','publish'],default='all')
    args=parser.parse_args(); cv.setNumThreads(2)
    with args.base.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != BASE_SHA256:
            raise ValueError('Expected frozen Fraser V1')
    base=load(args.base); lane=args.exchange/'lane2'; out=args.exchange/'round2'; proof=out/'proof'
    proof.mkdir(parents=True,exist_ok=True)
    if args.phase in ('all','trace'):
        fixture_sources(base,lane,proof)
    if args.phase in ('all','publish'):
        publish(base,out,lane,proof)


if __name__=='__main__':
    main()
