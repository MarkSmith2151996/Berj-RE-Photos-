"""Source-first staged reveal and tightly scoped fix validation."""
import argparse
import json
from pathlib import Path
import shutil
from concurrent.futures import ThreadPoolExecutor
import time

import cv2 as cv

from .render import boost, render
from .session import launch, run

REVIEW = '''Independent source-first review of one parking-marking trace. Stay inside this workspace; no external material, network or subagents. First inspect source.png and boosted.png, including enlargements as needed, and write inventory.md with your independent observations and uncertainties before reading any geometry or overlay. The parent releases the candidate and four remaining views only when inventory.md exists. Then inspect the six views in order, separately: source.png, boosted.png, shapes.png, lines.png, stripes.png, full.png. Read candidate.json only after the views to identify exact feature IDs. Spend time on localized failures that matter: physical paint alignment and ends, missing/false lines, usable stall entrances, clip shape and stripe placement. Do not require a correction if the source is unresolvable. Write review.json with verdict (plain text), unresolved (array), corrections (array of objects each with marking, evidence, change, ids [exact existing record IDs permitted to change/delete, empty for addition], add_ids [exact new IDs allowed, empty if none], and keep [geometry to preserve]). If nothing needs fixing, return corrections: [].'''


def review(work, source, candidate, timeout, *, prompt=REVIEW, extras=None, effort='high', model=None):
    work.mkdir(mode=0o700)
    shutil.copyfile(source,work/'source.png')
    image = cv.imread(str(source)); cv.imwrite(str(work/'boosted.png'),boost(image))
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(launch,work,prompt,timeout,effort=effort,model=model)
        while not future.done():
            if (work/'inventory.md').is_file() and (work/'inventory.md').stat().st_size:
                geometry = json.loads(candidate.read_text())
                for view in ('shapes','lines','stripes','full'):
                    cv.imwrite(str(work/(view+'.png')),render(image,geometry,view))
                for name, path in (extras or {}).items():
                    shutil.copyfile(path, work/name)
                shutil.copyfile(candidate,work/'candidate.pending')
                (work/'candidate.pending').rename(work/'candidate.json')
                break
            time.sleep(.25)
        receipt = future.result()
    if receipt['exit'] or not (work/'inventory.md').is_file() or not (work/'candidate.json').is_file():
        raise RuntimeError(f'Review did not complete staged reveal: {receipt}')
    return json.loads((work/'review.json').read_text())


def validate(before, after, corrections):
    allowed = {i for c in corrections for i in c.get('ids', [])}
    added = {i for c in corrections for i in c.get('add_ids', [])}
    old = {x['id']:(k,x) for k in ('lines','zones','grids') for x in before[k]}
    new = {x['id']:(k,x) for k in ('lines','zones','grids') for x in after[k]}
    if len(new) != sum(len(after[k]) for k in ('lines','zones','grids')):
        raise ValueError('Duplicate IDs')
    changed = {i for i in old if old[i] != new.get(i)}
    illegal = (changed-allowed)|((set(new)-set(old))-added)
    if illegal:
        raise ValueError(f'Out-of-scope records: {sorted(illegal)}')
    if {k:v for k,v in before.items() if k not in ('lines','zones','grids')} != {k:v for k,v in after.items() if k not in ('lines','zones','grids')}:
        raise ValueError('Out-of-scope metadata change')
    return sorted(changed | (set(new)-set(old)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source','candidate','work'):
        p.add_argument(key,type=Path)
    p.add_argument('--review-timeout',type=int,default=720)
    p.add_argument('--fix-timeout',type=int,default=660)
    a=p.parse_args()
    verdict=review(a.work,a.source,a.candidate,a.review_timeout)
    if not verdict['corrections']:
        return
    fix=a.work.with_name(a.work.name+'-fix')
    receipt=run(fix,a.source,'fix',a.candidate,a.work/'review.json',a.fix_timeout)
    if receipt['exit']:
        raise RuntimeError(receipt)
    changed=validate(json.loads(a.candidate.read_text()),json.loads((fix/'result.json').read_text()),verdict['corrections'])
    (fix/'scope.json').write_text(json.dumps(changed))


if __name__ == '__main__':
    main()
