"""One summary sheet of the most serious findings across many photos.

    python -m pipeline.v3.finder.summary --runs DIR [DIR ...] --out SHEET.jpg [--top 20] [--skip FALSE_ALARMS.json]

Each DIR holds per-photo run folders (``<slug>/findings.json``). Findings are ranked by the
same score the per-photo sheets use, high severity first; each row shows the photo, the
finding, and original | final | marked crops (native and 4x).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .common import image, unit, write
from .sheet import PANEL, crops, font, label

SEV = dict(high=0, medium=1, low=2)


def collect(dirs: list[Path]) -> list[tuple[Path, dict, dict]]:
    rows = []
    for d in dirs:
        for fj in sorted(Path(d).glob('*/findings.json')):
            doc = json.loads(fj.read_text())
            for i, f in enumerate(doc['findings'], 1):
                f.setdefault('rank', i)
                rows.append((fj.parent, doc, f))
    rows.sort(key=lambda r: (SEV.get(r[2]['severity'], 3), -r[2]['rank_score']))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(prog='python -m pipeline.v3.finder.summary')
    ap.add_argument('--runs', nargs='+', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--top', type=int, default=20)
    ap.add_argument('--skip', type=Path, help='JSON list of {"photo": run folder name, "id": finding id} to leave out '
                                              '(findings the scorer judged false alarms by looking at their crops)')
    a = ap.parse_args()
    skip = {(r['photo'], r['id']) for r in json.loads(a.skip.read_text())} if a.skip else set()
    rows = [r for r in collect(a.runs) if (r[0].name, r[2]['id']) not in skip][:a.top]
    W = 6 * PANEL + 7 * 6
    parts = []
    fn = font(15)
    cache: dict = {}
    listing = []
    for n, (run, doc, f) in enumerate(rows, 1):
        key = str(run)
        if key not in cache:
            cache.clear()
            O = image(Path(doc['original']))
            reg = doc['registration']['method']
            F = image(Path(doc['final']) if reg.startswith('as is') else run / 'work' / 'registered-final.png')
            cache[key] = (O, F)
        O, F = cache[key]
        c = crops(O, F, f, unit(O.shape))
        cap = Image.new('RGB', (W, 64), (16, 16, 16))
        ImageDraw.Draw(cap).multiline_text((6, 2), f'{n}. {run.name}\n' + label(f), fill=(235, 235, 235), font=fn)
        strip = np.full((PANEL + 12, W, 3), 16, np.uint8)
        for j, p in enumerate(c['native'] + c['zoom']):
            x = 6 + j * (PANEL + 6)
            strip[6:6 + PANEL, x:x + PANEL] = p
        parts += [np.asarray(cap)[..., ::-1], strip]
        listing.append(dict(n=n, photo=run.name, id=f['id'], cls=f['cls'], kind=f['kind'], severity=f['severity'],
                            score=round(f['rank_score'], 2), box=f['box'], first_stage=f.get('first_stage'),
                            review=(f.get('review') or {}).get('verdict')))
    write(a.out, np.vstack(parts), 85)
    a.out.with_suffix('.json').write_text(json.dumps(listing, indent=1))
    print(f'{len(rows)} findings -> {a.out}')


if __name__ == '__main__':
    main()
