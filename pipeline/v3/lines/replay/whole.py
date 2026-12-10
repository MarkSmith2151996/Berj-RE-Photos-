"""Stage a whole-lot config B replay with native crops and exact pixel maps."""
import argparse
import json
from pathlib import Path
import shutil

import cv2 as cv
import numpy as np

from . import session


def stage(root: Path, work: Path, box=None):
    meta = json.loads((root / 'overhead.json').read_text())
    native = cv.imread(str(root / 'overhead.png'))
    h, w = native.shape[:2]
    x, y, X, Y = box or (0, 0, w, h)
    if not (0 <= x < X <= w and 0 <= y < Y <= h):
        raise ValueError('Overview bounds outside capture')
    factor = max(1, round(.43 / meta['pixel_ft']))
    W, H = (X-x)//factor, (Y-y)//factor
    X, Y = x+W*factor, y+H*factor
    work.mkdir(mode=0o700)
    source = cv.resize(native[y:Y, x:X], (W, H), interpolation=cv.INTER_AREA)
    if not cv.imwrite(str(work / 'source.png'), source):
        raise OSError('Cannot stage source')
    crops = work / 'native'
    crops.mkdir()
    cards = []
    for j in range(y, Y, 1200):
        for i in range(x, X, 1200):
            rect = [max(x, i-120), max(y, j-120), min(X, i+1320), min(Y, j+1320)]
            a, b, c, d = rect
            filename = f'native/{(i-x)//1200}_{(j-y)//1200}.png'
            if not cv.imwrite(str(work / filename), native[b:d, a:c]):
                raise OSError(f'Cannot stage {filename}')
            cards.append(dict(file=filename, native_offset=[a, b], overview_bounds=[(a-x)/factor, (b-y)/factor, (c-x)/factor, (d-y)/factor]))
    center = (factor-1)/2
    t = [[factor, 0, x+center], [0, factor, y+center], [0, 0, 1]]
    (work / 'crop_index.json').write_text(json.dumps(dict(native_origin=[x, y], factor=factor, cards=cards), indent=1))
    meta.update(to_feet=(np.array(meta['to_feet']) @ t).tolist(), pixel_ft=meta['pixel_ft']*factor, size=[W,H], native_box=[x,y,X,Y])
    (root / 'source_map.json').write_text(json.dumps(meta, indent=1))
    for filename in ('method.md', 'lessons.md'):
        shutil.copyfile(session.DOCS / filename, work / filename)
    shutil.copyfile(Path(__file__).with_name('render.py'), work / 'render.py')
    prompt = session.TRACE + f'''
Also read lessons.md before tracing. This is Fraser's whole Fraser Shopping Center lot, not a benchmark crop.
Inventory all parking rows and both sides of buildings including the outparcel banks; exclude unrelated road or neighboring-property markings. Inspect faint paint at native resolution. crop_index.json indexes overlapping native/*.png cards with native offsets and overview bounds. For crop-local (u,v), source coordinates are ((u+cardX-originX-{center})/{factor}, (v+cardY-originY-{center})/{factor}), where origin and native crop offset come from the index. Output only source.png coordinates.
Fraser paint is yellow and blue (faded paint may look white); use native color evidence to classify and flag genuinely unresolved color. Write per-area inventory and any omissions or uncertainty in investigation.md. Inspect a rendered composite before finishing. Use a shared grid only for stripes that actually share phase, and explicit lines for isolated paint including any supported symbols.
'''
    (work / 'prompt.txt').write_text(prompt)
    return prompt


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('work', type=Path)
    p.add_argument('--box', nargs=4, type=int)
    p.add_argument('--timeout', type=int, default=5400)
    a = p.parse_args()
    work = a.work.resolve()
    prompt = stage(a.root, work, a.box)
    result = session.launch(work, prompt, a.timeout)
    print(result)
    raise SystemExit(bool(result['exit']))
