"""Run one property photo through independently callable paint stages."""
import argparse
from pathlib import Path
import subprocess
import sys
import cv2 as cv

from .photo import Photo, decode, dump
from .wipe import paint_wipe


def judge_lines(photo, workers=4, limit=0):
    from ..judge.lines import judge
    def rgb(p): return cv.cvtColor(decode(p),cv.COLOR_BGR2RGB)
    alpha=cv.imread(str(photo.out/'fresh-lines.png'),cv.IMREAD_UNCHANGED)[...,3]
    if not limit:
        summary=dict(sectors=0,fallback='vision budget zero',unresolved=[])
    else:
        summary=judge(rgb(photo.image),rgb(photo.clean or photo.out/'clean.png'),rgb(photo.out/'fresh.png'),
                      rgb(photo.out/'matched.png'),alpha,photo.out/'judge',workers,limit)
    dump(photo.out/'lines-judge.json',summary)


def register_camera(photo):
    from .layout import discover,row_tracks
    from .registration import photo_registration
    import numpy as np
    src,_,lot,keep=photo.load(); conf=photo.data(); allowed=lot&~keep
    if 'rows' in conf:
        rows=[(np.asarray(r['indices']),np.asarray(r['lines_px']),r['color']) for r in conf['rows'] if len(r['indices'])>=2]
    else:
        visible=conf.get('visible_markings')
        occ=photo.get_mask(photo.occlusion,lot.shape)
        rows=row_tracks(discover(src,allowed&~occ) if visible is None else visible)
    photo_registration(photo,src,allowed,rows)


def build_layout(photo):
    from .layout import build_layout as build
    return build(photo)


def render_lines(photo):
    from .render import render_lines as render
    return render(photo)


STAGES={'wipe':paint_wipe,'layout':build_layout,'registration':register_camera,'render':render_lines}


def run_lines(photo: Photo | None = None, *, workers: int = 4, vision_limit: int = 0,
              placement_args: list[str] | None = None):
    """Run bounded native stages in separate processes, stopping at first error."""
    if placement_args is not None:
        from .placement_v2.__main__ import main as placement_main
        return placement_main(placement_args)
    if photo is None:
        raise ValueError('Photo configuration is required for the render pipeline')
    base=[sys.executable,'-B','-m','pipeline.v3.lines']
    opts=['--workers',str(workers),'--vision-limit',str(vision_limit)]
    for k,v in vars(photo).items():
        if v is not None: opts.extend((f'--{k}',str(v)))
    mode = photo.data().get('camera_lock')
    stages = (('photo-first',) if mode and photo.reference else
              ('templates',) if photo.reference else ('layout','render')) + ('judge',)
    if photo.clean is None: stages = ('wipe',) + stages
    for stage in stages:
        subprocess.run([*base,stage,*opts],check=True)


def main():
    if sys.argv[1:2] and sys.argv[1] in ('import-gpt-export', 'register-aerial', 'paint-layout'):
        from .aerial_cli import main as aerial_main
        return aerial_main(sys.argv[1:])
    if sys.argv[1:2] == ['finish']:
        from .finish.run import main as finish_main
        sys.argv = [sys.argv[0] + ' finish'] + sys.argv[2:]
        raise SystemExit(finish_main())
    if sys.argv[1:2] == ['loop']:
        from .loop.run import main as loop_main
        return loop_main(sys.argv[2:])
    if sys.argv[1:2] == ['gpt-trace']:
        from .gpt.pipeline import main as gpt_main
        return gpt_main(sys.argv[2:])
    if sys.argv[1:2] == ['trace']:
        from .trace.pipeline import main as trace_main
        return trace_main(sys.argv[2:])
    if sys.argv[1:2] == ['placement-v2']:
        return run_lines(placement_args=sys.argv[2:])
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('stage',choices=('all',*STAGES,'overhead','templates','photo-first','judge'))
    for k in ('image','slab','outline','keep','original','out'):
        parser.add_argument(f'--{k}',type=Path,required=True)
    for k in ('recipe','occlusion','paint','reference','clean'): parser.add_argument(f'--{k}',type=Path)
    parser.add_argument('--workers',type=int,default=4); parser.add_argument('--vision-limit',type=int,default=0)
    args=vars(parser.parse_args()); stage=args.pop('stage'); workers=args.pop('workers'); limit=args.pop('vision_limit')
    photo=Photo(**args); photo.out.mkdir(parents=True,exist_ok=True); cv.setNumThreads(4)
    if stage=='all': run_lines(photo,workers=workers,vision_limit=limit)
    elif stage=='judge': judge_lines(photo,workers,limit)
    elif stage=='photo-first':
        from .photo_first import run
        if photo.reference is None or photo.recipe is None: parser.error('photo-first needs --reference and --recipe JSON')
        run(photo,workers,limit)
    elif stage=='templates':
        from .run_templates import run
        if photo.reference is None: parser.error('templates needs --reference JSON')
        run(photo,workers,limit)
    elif stage=='overhead':
        from .overhead import run
        if photo.reference is None: parser.error('overhead needs --reference JSON')
        run(photo,workers,limit)
    else: STAGES[stage](photo)


if __name__=='__main__': main()
