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
  stray     stray-stroke check of a magnet overlay (five checks per short or unattached mark) and, with --apply, the
            cleaned marks copy (RE-090 switch stray_cleanup)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


MODULES = {'topdown': 'topdown', 'objects': 'standing', 'slabfix': 'slabfix', 'zones': 'zones',
           'lengths': 'lengths', 'ada': 'ada', 'arrows': 'arrows', 'review': 'review', 'magnet': 'magnet',
           'stray': 'stray'}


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
    r.add_argument('--hard', type=Path, help='registered no-paint mask, applied after ground-edge softening')
    r.add_argument('--wires', type=Path, help='wire alpha PNG, or the slab class map (class 11 = wire hint)')
    r.add_argument('--extra-pavement', type=Path, help='mask of visible drone paint that counts as pavement')
    r.add_argument('--paint-pavement', type=Path, help='photo paint detection (topdown det_photo.png): pieces continuing from '
                   'the lot over asphalt-looking ground count as pavement (checked against --map)')
    r.add_argument('--map', type=Path, help='slab class map for --paint-pavement, and (visibility on) to keep contrast '
                   'samples off vehicles, shadows, temporary objects and fixtures')
    r.add_argument('--photo', type=Path, help='the raw photo in the slab frame (visibility on: real paint contrast by '
                   'distance, for the contrast compensation)')
    r.add_argument('--preset', choices=('fresh', 'worn', 'enhanced'),
                   help='look (default fresh): fresh = clean daylight paint with a slight visibility boost; worn = '
                        'existing-condition wear; enhanced = stronger visibility, for comparison only')
    r.add_argument('--visibility', choices=('on', 'off'), default='on',
                   help='RE-090 visibility switch (default on): each line once, minimum photo width, camera-matched '
                        'softness, distance contrast. off = the RE-087 renderer (worn, or fresh = --flat)')
    r.add_argument('--pavement-ground', choices=('on', 'off'), default='off',
                   help='RE-090 ground switch (default off): paint goes on the lot outline plus the class map\'s ground '
                        'classes plus open pavement beyond them under the placed marks (natural/surface.py); needs '
                        '--photo and --map. off = the lot outline only (as before)')
    r.add_argument('--flat', action='store_true', help='no wear: the fresh preset (RE-087 flag)')
    r.add_argument('--line-keep', action='store_true', help='Use the exact placement ground receipt embedded in --marks')
    r.add_argument('--name', default='render')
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
        from .visibility import DEFAULT, look
        if a.flat and a.preset not in (None, 'fresh'):
            p.error('--flat is the fresh preset')
        preset = a.preset or ('fresh' if a.flat else DEFAULT)
        lk = look(preset, visibility=a.visibility == 'on')        # refuses enhanced with visibility off
        photo = cls = None
        pg = a.pavement_ground == 'on'
        if pg and not (a.photo and a.map):
            p.error('--pavement-ground on needs --photo (the raw photo) and --map (the slab class map)')
        if lk.visibility or pg:
            if not a.photo:
                p.error('--visibility on needs --photo (the raw photo): contrast compensation is measured on its paint')
            photo = cv.imread(str(a.photo))
            if photo is None: p.error(f'photo not readable: {a.photo}')
            cls = read_map(a.map) if a.map else None
        keep = None
        if a.line_keep:
            marks_doc = json.loads(a.marks.read_text())
            keep = marks_doc.get('line_keep')
            if not keep:
                p.error('--line-keep needs marks prepared by natural magnet --line-keep')
            if not np.allclose(g.h, marks_doc['ground_to_photo'], rtol=0, atol=1e-8):
                p.error('--line-keep: marks camera does not match render camera')
        render(a.slab, mk.load(a.marks), g, lot, a.out, objects=obj, wires=wires, extra_pavement=extra,
               worn=lk.wear, name=a.name, look=lk if lk.visibility else None, photo=photo, cls_map=cls,
               pavement_ground=pg, line_keep=keep, hard=read_mask(a.hard) if a.hard else None)
        print('wrote', a.out); return


if __name__ == '__main__':
    main()
