"""python -m pipeline.v3.finder --original O --final F [--stages DIR] --out OUT [--review]

``--stages DIR`` is a folder of stage images, either a front-run folder (01-daylight/daylight.png,
04-clear/cleared.png, 04-spotfix/spotfixed.png, 05-condition/master.png, then zone2/trash
masters when present) or any folder of images named ``NN-<stage>.png`` in order. ``--stage
NAME=PATH`` adds stages one by one (in the order given).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .run import run

FRONT = (('daylight', '01-daylight/daylight.png'), ('clear', '04-clear/cleared.png'),
         ('spotfix', '04-spotfix/spotfixed.png'), ('condition', '05-condition/master.png'),
         ('zone2', 'zone2/master.png'), ('zone2', 'zone/master.png'), ('trash', 'trash/master.png'))


def stage_list(folder: Path | None, extra: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    if folder:
        folder = Path(folder)
        if (folder / '01-daylight').is_dir():
            for name, rel in FRONT:
                p = folder / rel
                if p.is_file() and name not in [n for n, _ in out]:
                    out.append((name, p))
        else:
            for p in sorted(folder.glob('*.png')):
                stem = p.stem
                name = stem.split('-', 1)[1] if '-' in stem and stem.split('-', 1)[0].isdigit() else stem
                out.append((name, p))
    for item in extra or []:
        name, _, path = item.partition('=')
        out.append((name, Path(path)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(prog='python -m pipeline.v3.finder', description=__doc__)
    ap.add_argument('--original', required=True, type=Path)
    ap.add_argument('--final', required=True, type=Path)
    ap.add_argument('--stages', type=Path)
    ap.add_argument('--stage', action='append', default=[], help='NAME=PATH, repeatable, in order')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--settings', type=Path, help='JSON overrides (calibration only)')
    ap.add_argument('--cache', type=Path, help='shared cache of detections and OCR')
    ap.add_argument('--review', action='store_true', help='independent vision review of the top findings')
    ap.add_argument('--sheet', action='store_true', help='write the ranked contact sheet')
    a = ap.parse_args()
    doc = run(a.original, a.final, a.out, stage_list(a.stages, a.stage), a.settings, a.cache)
    if a.review:
        from .review import review
        review(a.original, a.out)
    if a.sheet or a.review:
        from .sheet import sheet
        sheet(a.original, a.out)
    print(f"{len(doc['findings'])} findings -> {a.out / 'findings.json'}")


if __name__ == '__main__':
    main()
