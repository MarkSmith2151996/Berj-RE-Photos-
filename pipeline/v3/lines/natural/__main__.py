"""Natural parking paint tools. Run `python -m pipeline.v3.lines.natural <command> -h`.

  convert   RE-054/057 marks (photo px) -> ground-foot marks
  topdown   the drone photo (and masks) flipped top-down, plus the paint detector
  render    marks onto a slab: top-down sheet, camera warp, slab light, layer stack
  objects   standing-objects cut-outs from GPT-picked points snapped to edges
  slabfix   hidden standing-object bases copied from a visible one, plus the tile-seam check
  zones     wedges, zones, aisles and symbols rebuilt from points on the real paint
  lengths   stall-line lengths walked out on the top-down drone view
  review    region crops (original boosted / top-down drone / result) for the independent reviewer
  magnet    a magnet result.json -> ground-foot marks, coloured from the photo (one colour per row)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


MODULES = {'topdown': 'topdown', 'objects': 'standing', 'slabfix': 'slabfix', 'zones': 'zones',
           'lengths': 'lengths', 'ada': 'ada', 'arrows': 'arrows', 'review': 'review', 'magnet': 'magnet'}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in MODULES:     # module commands parse their own options
        import importlib
        return importlib.import_module(f'{__package__}.{MODULES[argv[0]]}').main(argv[1:])
    p = argparse.ArgumentParser(prog='natural', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    c = sub.add_parser('convert', help='photo-px marks -> ground-foot marks')
    c.add_argument('marks', type=Path); c.add_argument('--camera', type=Path, required=True); c.add_argument('--out', type=Path, required=True)

    r = sub.add_parser('render', help='marks onto a slab')
    r.add_argument('--marks', type=Path, required=True); r.add_argument('--slab', type=Path, required=True)
    r.add_argument('--camera', type=Path, required=True); r.add_argument('--lot', type=Path, required=True)
    r.add_argument('--objects', type=Path, help='standing-objects alpha PNG (paint goes behind)')
    r.add_argument('--wires', type=Path, help='wire alpha PNG, or the slab class map (class 11 = wire hint)')
    r.add_argument('--extra-pavement', type=Path, help='mask of visible drone paint that counts as pavement')
    r.add_argument('--paint-pavement', type=Path, help='photo paint detection (topdown det_photo.png): pieces continuing from '
                   'the lot over asphalt-looking ground count as pavement (checked against --map)')
    r.add_argument('--map', type=Path, help='slab class map for --paint-pavement')
    r.add_argument('--flat', action='store_true', help='no wear'); r.add_argument('--name', default='render')
    r.add_argument('--out', type=Path, required=True)

    for name, mod in MODULES.items():
        sub.add_parser(name, help=f'see natural/{mod}.py (own options)')

    a = p.parse_args(argv)
    from .ground import Ground
    if a.cmd == 'convert':
        from . import marks as mk
        g = Ground.load(a.camera); m = mk.from_photo_marks(a.marks, g)
        mk.save(a.out, m, g, note=f'converted from {a.marks}'); print(len(m), 'marks ->', a.out); return
    if a.cmd == 'render':
        import cv2 as cv
        from . import marks as mk, paint
        from .render import read_mask, read_map, render
        g = Ground.load(a.camera); lot = read_mask(a.lot)
        obj = read_mask(a.objects).astype(np.float32) / 255. if a.objects else None
        wires = None
        if a.wires:
            if a.wires.name.startswith('map'):
                slab = cv.imread(str(a.slab)); wires = paint.wire_alpha(slab, read_map(a.wires) == 11, lot > 0)
            else:
                wires = read_mask(a.wires).astype(np.float32) / 255.
        extra = read_mask(a.extra_pavement) if a.extra_pavement else None
        if a.paint_pavement:
            from .render import paint_pavement
            pp = paint_pavement(read_mask(a.paint_pavement), lot, cv.imread(str(a.slab)), read_map(a.map) if a.map else None)
            cv.imwrite(str(a.out / f'{a.name}_paint_pavement.png'), pp) if a.out.exists() else None
            extra = pp if extra is None else np.maximum(extra, pp)
        render(a.slab, mk.load(a.marks), g, lot, a.out, objects=obj, wires=wires, extra_pavement=extra,
               worn=not a.flat, name=a.name)
        print('wrote', a.out); return


if __name__ == '__main__':
    main()
