"""Read back each native binary mask and validate the round-two exchange."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
import cv2
from find import FRAME, FROZEN_HASH, ROOT, SHARED, readj, writej, image, digest


def verify(out):
    from round2 import lot_mask
    assert digest(ROOT/'review/RE-002/V1.png')==FROZEN_HASH
    lot=lot_mask(readj(out/'lot.json')); keep=image(SHARED/'v3/fraser/lane2/keep_mask.png',0)>0
    rows=readj(out/'items.json'); ids=[r['id'] for r in rows]; assert len(ids)==len(set(ids)) and ids
    # Independently reconstruct ownership from decoded files; count violations, don't trust the producer's counters.
    body_ids=np.zeros(FRAME[::-1],np.uint16); env_seen=np.zeros(FRAME[::-1],bool)
    for row in rows:
        n=row['id']; assert row['body']==f'body/item_{n}.png'
        body=image(out/row['body'],cv2.IMREAD_UNCHANGED); assert body.shape==FRAME[::-1] and body.dtype==np.uint8
        assert not ((body!=0)&(body!=255)).any(); mask=body>0
        assert mask.sum()==row['body_px']>0 and not body_ids[mask].any(),n
        body_ids[mask]=n
    for row in rows:
        n=row['id']; assert row['envelope']==f'envelope/item_{n}.png'
        env=image(out/row['envelope'],cv2.IMREAD_UNCHANGED); assert env.shape==FRAME[::-1] and env.dtype==np.uint8
        assert not ((env!=0)&(env!=255)).any(); mask=env>0; area=int(mask.sum())
        assert area==row['envelope_px']==row['grown_px']+row['shadow_px'] and area>0,n
        assert not env_seen[mask].any() and not ((body_ids[mask]!=0)&(body_ids[mask]!=n)).any(),n
        if row['decision']=='remove': assert not keep[mask].any() and lot[mask].all(),n
        assert row['shadow_px']<=.6*row['body_px']; env_seen|=mask
    result={'status':'pass','items':len(ids),'frame':list(FRAME),'dispositions':dict(Counter(r['decision'] for r in rows)),
            'mask_sources':dict(Counter(r['mask_source'] for r in rows)),'body_px':sum(r['body_px'] for r in rows),
            'shadow_px':sum(r['shadow_px'] for r in rows),'envelope_px':sum(r['envelope_px'] for r in rows),
            'other_body_overlap_px':0,'envelope_overlap_px':0,'remove_keep_overlap_px':0,'remove_outside_lot_px':0,
            'base_sha256':FROZEN_HASH,'manifest_sha256':digest(out/'items.json'),'lot_sha256':digest(out/'lot.json'),
            'fixture_ids':[r['id'] for r in rows if r['decision']=='protected'],'box_fallback_ids':[r['id'] for r in rows if r['mask_source']=='box fallback']}
    writej(out/'verification.json',result); print(result); return result


if __name__=='__main__': verify(Path(sys.argv[1]))
