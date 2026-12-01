"""Validate lane 1 exchange bytes, decisions, cluster integrity and frozen sources."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from find import FRAME, FROZEN_HASH, ROOT, digest, image, readj, touching_clusters, writej

ORIGINAL_HASH = '94e39583f0f591dbf0287009f69dc9528f6ee17801c81a57ce3a057dd8799ff5'


def verify(out: Path) -> dict:
    inv = readj(out/'inventory.json')
    rows = inv['items']
    ids = [r['id'] for r in rows]
    assert inv['frame']==list(FRAME) and inv['schema_version']==1
    assert len(ids)>0 and len(ids)==len(set(ids)) and all(type(n) is int for n in ids)
    assert digest(ROOT/'review/RE-002/V1.png')==FROZEN_HASH
    assert digest(ROOT/'input/fraser/original.jpg')==ORIGINAL_HASH
    assert digest(out/'lot.json')==inv['lot_sha256']
    assert image(out/'overlay.jpg').shape[:2]==FRAME[::-1]
    masks = {}
    dispositions = Counter()
    decisions = defaultdict(list)
    for r in rows:
        n = r['id']
        assert r['mask']==f'masks/item_{n}.png'
        a = image(out/r['mask'],cv2.IMREAD_UNCHANGED)
        assert a.shape==FRAME[::-1] and a.dtype==np.uint8
        assert not ((a!=255)&(a!=0)).any(), n
        x,y,w,h = cv2.boundingRect(a)
        assert w>0 and h>0 and [x,y,x+w,y+h]==r['grown_bbox'], n
        assert cv2.countNonZero(a)==r['body_pixels']+r['shadow_pixels'], n
        assert r['shadow_pixels']<=1.2*r['body_pixels'] and 3<=r['body_grow_px']<=8, n
        if r['class'] in {'truck','van'} and r['conf'] is not None:
            assert r['conf']>=.60, n
        disposition = r['disposition']
        assert r['decision']==({'protected':'flag','unsure':'flag'}.get(disposition,disposition)) and r['reason'], n
        if r.get('marking_overlap_pixels'):
            assert disposition=='protected', n
        dispositions[disposition]+=1
        masks[n] = a[y:y+h,x:x+w]!=0
        for group in (('parking',r['parking_group']),('cluster',r['cluster_id'])):
            decisions[group].append(r['decision'])
    actual = touching_clusters(rows,masks)
    assert all(actual[r['id']]==r['cluster_id'] for r in rows)
    assert all('remove' not in g or set(g)=={'remove'} for g in decisions.values())
    metrics = readj(out/'metrics.json')
    for artifact in metrics['native_crops']:
        x,y,r,b = artifact['bbox']
        for name in ('overlay','source'):
            assert image(out/artifact[name]).shape[:2]==(b-y,r-x)
    assert len(metrics['native_crops'])>=10
    return {'status':'pass','frame':list(FRAME),'items':len(ids),'dispositions':dict(dispositions),
            'native_100pct_crops':len(metrics['native_crops']),'clusters':len(set(actual.values())),
            'source_hashes':{'v1':FROZEN_HASH,'original':ORIGINAL_HASH}}


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    out = p.parse_args().out
    cv2.setNumThreads(4)
    d = verify(out)
    writej(out/'verification.json',d)
    print(d)
