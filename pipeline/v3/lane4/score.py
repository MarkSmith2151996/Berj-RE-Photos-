"""Reconstitute full frames from private crops and run the pinned lane-0 checks."""
from collections import Counter
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from experiment import BASE, OUT, ROOT, X, dump, load, save


def sheet(path, labels, panels):
    w = panels[0].shape[1]
    labeled = []
    for name, img in zip(labels, panels):
        if img.ndim == 2:
            img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
        header = np.full((25,w,3), 30, np.uint8)
        cv.putText(header, name, (6,17), cv.FONT_HERSHEY_SIMPLEX, .44, (242,242,242), 1, cv.LINE_AA)
        labeled.append(np.vstack((header,img)))
    save(path, np.vstack(labeled))


def main():
    cv.setNumThreads(4)
    sys.path.insert(0,str(ROOT))
    from pipeline.v3.checks.identity import check_identity
    from pipeline.v3.checks.leftover import check_leftover
    from pipeline.v3.checks.verify_lock import verify_lock

    bench = Path(sys.argv[1]) if len(sys.argv)>1 else OUT/'benchmark'
    from pipeline.v3.checks.common import run
    try:
        lock = verify_lock(X/'checks.lock.json',bench/'lock')
    except FileNotFoundError:
        run('verify_lock', bench/'lock', lambda: verify_lock(X/'checks.lock.json',bench/'lock'), frame=None)
        lock = json.loads((bench/'lock/metrics.json').read_text())
    if any(lock['metrics'].get(key) for key in ('missing','modified','symlinks')):
        raise RuntimeError('unverified check sources; see lock metrics')
    print('lock', lock['status'], lock['metrics'], flush=True)
    config = json.loads((bench/'inputs.json').read_text())
    keep = load(Path(config['keep']),True)
    for r in config.get('retained', []):
        keep |= load(Path(config['inventory']).parent/r['mask'], True)
    base = load(BASE)
    valid = np.zeros(keep.shape,np.uint8)
    fullenvelope, fulledit = valid.copy(), valid.copy()
    aggregate = []
    for name in config['groups']:
        folder = bench/name
        if not (folder/'result.json').exists():
            aggregate.append({'case':name,'methods':{},'reason':'worker did not write result'})
            continue
        row = json.loads((folder/'result.json').read_text())
        if name == '36' and Path(config['keep']).parent.name == 'standin':
            row['visual_veto'] = 'Stand-in did not protect the cart-corral sign, posts and cables; reject both candidates.'
        x,y,u,v = row['bbox']
        sl = np.s_[y:v,x:u]
        fullenvelope[sl] = load(folder/'envelope.png',True)
        fulledit[sl] = load(folder/'edit.png',True)
        valid[sl] = 255-load(folder/'ring_eligible.png',True)
        before = load(folder/'before.png')
        if not np.array_equal(before,base[sl]):
            raise RuntimeError('saved crop is not base-exact')
        labels, panels = ['Frozen V1' + (' | VETO: missing corral protection' if row.get('visual_veto') else '')], [before]
        for method,data in row['methods'].items():
            if data['status'] != 'generated':
                identity = check_identity(base,base,[fulledit],keep,folder/method/'retained_v1_identity')
                leftover = check_leftover(base,fullenvelope,folder/method/'retained_v1_leftover',item_id=name,ring_exclude=valid)
                data['retained_v1_checks'] = {'identity':identity['status'],'leftover':leftover['status'],
                                              'residual_metrics':leftover['metrics']}
                labels.append(method+' (blocked; V1 shown)'); panels.append(before)
                continue
            result = base.copy()
            crop = load(folder/f'{method}.png')
            result[sl] = crop
            identity = check_identity(base,result,[fulledit],keep,folder/method/'identity')
            leftover = check_leftover(result,fullenvelope,folder/method/'leftover',item_id=name,ring_exclude=valid)
            data['identity'] = {'status':identity['status'],**identity['metrics']}
            data['leftover'] = {'status':leftover['status'],**leftover['metrics']}
            labels.append(f'{method} | identity {identity["status"]} | residual {leftover["status"]}')
            panels.append(crop)
        if name in ('21','36','50','pair-27-28','row-26-31'):
            sheet(folder/'native-sheet.png',labels,panels)
        fullenvelope[sl] = fulledit[sl] = valid[sl] = 0
        aggregate.append(row)
    counts = {m:dict(Counter(r.get('methods',{}).get(m,{}).get('leftover',{}).get('status','blocked')
                            for r in aggregate if r['case'].isdigit())) for m in ('patch','lama')}
    dump(bench/'scores.json',{'lock':lock['status'],'counts':counts,'items':aggregate})
    print(counts, flush=True)


if __name__ == '__main__':
    main()
