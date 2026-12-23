"""Run the line magnet, write vector receipts, and optionally stage overlay review."""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np

from ..droneagent.compare import image
from ..grade.ballot import put, take
from ..natural.ground import Ground
from .align import Settings, align, hold_samples, hold_summary
from .evidence import PaintMap
from .io import frame_select, insert_coarse, read_lines, retraces
from .merge import merge
from .rows import MOVES, apply as row_apply


def camera(path):
    return Ground(np.load(path,allow_pickle=False)) if path.suffix=='.npy' else Ground.load(path)


def run(a):
    s = Settings(**take(a.settings)) if a.settings else Settings()
    ground, photo = camera(a.camera), image(a.photo)
    dims = photo.shape[:2]
    all_masks = None
    if any(getattr(a,k) for k in ('map','lot','objects','wires','hard')):
        from ...slab.common import CODE
        from ..autotrace.paint import blocked_masks
        from ...slab.common import CLASSES

        def layer(path, default=0):
            if path is None:
                return np.full(dims,default,np.uint8)
            m = cv.imread(str(path),cv.IMREAD_UNCHANGED)
            if m is None:
                raise FileNotFoundError(path)
            return m

        cls = layer(a.map,CODE['pavement'])
        if cls.ndim==3:
            rgb, cls = cls[:,:,:3], np.zeros(dims,np.uint8)
            for code, _, _, color in CLASSES:
                cls[np.all(rgb==color[::-1],axis=-1)] = code
        def alpha(path, default=0):
            m = layer(path,default)
            return m[:,:,-1] if m.ndim==3 else m
        lot, objects, wires, hard = alpha(a.lot,255)>0, alpha(a.objects), alpha(a.wires), alpha(a.hard)>0
        all_masks = cls, lot, objects, wires, hard
        if any(p.shape != dims for p in all_masks):
            raise ValueError('Mask and photo shapes differ')
        block = blocked_masks((0,0,dims[1],dims[0]),cls,wires,objects)
        hidden = hard | np.logical_or.reduce(list(block.values())) | (cls == CODE['ground_fixture'])
        if a.aerial_first:
            from ..onetoone.place import run as aerial_first
            focal = take(a.camera)['placement']['camera']['focal_px']
            open_lot = lot | (cls == CODE['pavement'])
            decision = None
            if a.line_keep:
                from ..line_keep import GroundDecision
                decision = GroundDecision(photo, ground, lot, cls if a.map else None, objects, wires, hard)
            covers = np.logical_or.reduce(list(block.values())).astype(np.uint8) if a.follow_drone else None
            return aerial_first(a,photo,(open_lot & ~hidden).astype(np.uint8),open_lot,focal,ground.h,put,decision,covers)
        evidence = PaintMap(photo,ground,a.frame,s,(lot,hidden))
    else:
        if a.aerial_first:
            raise SystemExit('--aerial-first needs the pavement masks: --map, --lot, --objects, --wires')
        evidence = PaintMap(photo,ground,a.frame,s)
    drone = read_lines(take(a.drone),'drone',grids=not a.explicit_drone_only)
    if a.retraces:
        drone += retraces(take(a.retraces))
    aerial = read_lines(take(a.aerial),'aerial')
    coarse_out = []
    if a.coarse_aerial:
        extra, coarse_out = insert_coarse(aerial,take(a.coarse_aerial),ground,s)
        aerial += extra
    drone, d_out = frame_select(drone,ground,a.frame,s)
    aerial, a_out = frame_select(aerial,ground,a.frame,s)
    moved, log, hold = align(drone,aerial,evidence,s)
    held = list(hold_samples(drone,aerial,moved,hold,s))
    result, ledger, trimmed = merge(drone,moved,log,evidence,s,hold)
    rows = [dict(group=g,**e['row_follow']) for g,e in log.items() if 'row_follow' in e]
    if any(r['action'] in MOVES for r in rows):
        # The held-out check measures the final pose: the RE-080 pose plus any row-follow move.
        held = list(hold_samples(drone,aerial,row_apply(moved,log),hold,s))
    ledger.extend(dict(id=m.id,source=m.source,actions=[why],outputs=[]) for seq, why in
                  [(d_out+a_out,'outside requested frame'),(coarse_out,'inside detailed aerial coverage')] for m in seq)
    for m in result:
        m['photo_px'] = ground.to_photo(m['ground_ft']).tolist()
    counts = dict(Counter(m['tag'] for m in result))
    a.out.mkdir(parents=True,exist_ok=True)
    doc = dict(frame_photo_px=a.frame,marks=result,counts=counts)
    if a.line_keep:
        from ..line_keep import GroundDecision, cut, refine
        if a.lot is None:
            raise ValueError('--line-keep needs --lot')
        cls, lot, objects, wires, hard = all_masks
        decision = GroundDecision(photo, ground, lot, cls if a.map else None, objects, wires, hard)
        have = {m['id'] for m in result}
        candidates = [dict(id=m.id, kind=m.kind, group=m.group, tag='drone-only', ground_ft=m.pts.tolist(),
                           sources=[dict(id=m.id, layer='drone', source=m.source)]) for m in drone if m.id not in have]
        frame_cuts = [cut(m.id, m.pts, ground, 'outside requested frame', 'magnet') for m in d_out+a_out]
        doc = refine(doc, decision, candidates, prior_cuts=frame_cuts)
        result = doc['marks']
    put(a.out/'result.json',doc)
    put(a.out/'ledger.json',dict(inputs=ledger,**({'rows':rows} if rows else {})))
    put(a.out/'magnet_log.json',dict(settings=asdict(s),groups=log,held_out_ids=sorted(hold),
                                    held_out=hold_summary(held,s),input_counts=dict(drone=len(drone),aerial=len(aerial),
                                            selected_coarse=sum(m.source=='coarse' for m in aerial))))
    print(counts,hold_summary(held,s) | {'eligible_drone_ids':'see log'},flush=True)
    if a.prior or a.pictures or a.cards:
        from .review import review
        review(a,ground,photo,s,all_masks,result,trimmed,log,held)


def main():
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('photo','camera','drone','aerial','out'):
        p.add_argument('--'+name,required=True,type=Path)
    for name in ('settings','coarse-aerial','retraces','map','lot','objects','wires','hard','prior','sectors','pictures','cards'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--frame',type=int,nargs=4,metavar=('X0','Y0','X1','Y1'))
    p.add_argument('--aerial-first',type=Path,metavar='TRACE',help='Off by default. Place this one-to-one overhead trace as whole '
                   'groups instead of merging traces (lines/onetoone); --prior is then the placement kept for unproven groups')
    p.add_argument('--follow-drone',action='store_true',help='Off by default, only with --aerial-first: a placed line that sits 2 to 9 in '
                   'beside its own stroke in --drone, near or in the middle distance, bends gently onto it (onetoone/follow.py)')
    p.add_argument('--keep-drone-trace',action='store_true',help='Off by default, only with --aerial-first and --line-keep: line keep also '
                   'gets the raw --drone trace; a copy of a placed line is listed, not drawn (onetoone/drone_only.py)')
    p.add_argument('--keep-drone-symbols',action='store_true',help='Off by default, only with --aerial-first and --line-keep: line keep keeps '
                   'an arrow or symbol only the drone shows, whole, where the photo shows its paint and none is placed')
    p.add_argument('--explicit-drone-only',action='store_true',help='Replay a trace using only explicit strokes, no grid expansion')
    p.add_argument('--line-keep',action='store_true',help='Retain original paint; embed shared ground and cut ledger for natural render')
    a = p.parse_args()
    if a.frame and (a.frame[0]>=a.frame[2] or a.frame[1]>=a.frame[3]):
        p.error('frame must be X0 Y0 X1 Y1 with positive width and height')
    if a.follow_drone and not a.aerial_first:
        p.error('--follow-drone corrects the --aerial-first placement and needs it')
    if (a.keep_drone_trace or a.keep_drone_symbols) and not (a.aerial_first and a.line_keep):
        p.error('--keep-drone-trace and --keep-drone-symbols need --aerial-first and --line-keep')
    if a.line_keep and not a.lot:
        p.error('--line-keep needs --lot')
    run(a)


if __name__=='__main__':
    main()
