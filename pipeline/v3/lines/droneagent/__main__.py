"""Plan overlapping photo sectors and run independent source-only replay sessions."""
import argparse
import json
from pathlib import Path
import shutil
from shlex import quote
import sys

import cv2 as cv
import numpy as np

from ..natural.ground import Frame, Ground, boost
from ..replay.session import DOCS, agent_session


PROMPT = """Trace the visible parking markings in this sector. Read method.md and lessons.md first. Source.png is the metric top-down view, boost.png its colour-enhanced copy, and oblique.png the native perspective crop. The views are the same exposure. Read scale.json for feet per pixel and the oblique-to-top-down transform. Use the supplied interpreter with OpenCV, NumPy and Shapely for your own measurements and zooms. Inventory, fit from image evidence, render, inspect the overlay and correct it. Stay in this working folder; no network, other runs or references.

Write result.json using the replay renderer's three arrays, in top-down crop pixels (x right, y down); the parent converts the complete replay to ground feet. Lines are {id, kind, color, points, row?, zone?, visibility, reason?}; draw separate physical strokes, including stall_line, divider, zone_edge, stripe, arrow, symbol and other. Model curved strokes with polylines without joining through gaps. For arrows and symbols trace the visible outline or recognizable fragments. Zones are {id, kind, color, polygon, holes?, row?, group?, part?, visibility, reason?}; kind can be wedge, curved, handicap, sign or other. A zone polygon is a clip, not a painted border. Grids are {id, zones, angle_deg, pitch_px, phase_px, color, visibility, reason?}, with parallel stripes at normal projection phase plus integer times pitch. Use grids only when the clipped strokes are visible; otherwise emit each visible stripe segment explicitly. Never draw the unreadable parts of a marking. Use stable unique IDs, and use your best observed color (white/yellow/blue, or unknown if unreadable). Visibility is clear, faint, partial or hidden-guess; do not emit hidden-guess geometry in this test. Give a short evidence reason for uncertain marks and log 'can't see' for unreadable areas. Save investigation.md documenting inventory, measurements, evidence limits and overlay corrections. Use render.py to review your result against source.png. Write an initial result as soon as a meaningful trace exists, then refine in place."""


def load(path):
    return json.loads(Path(path).read_text())


def save(path, doc):
    Path(path).write_text(json.dumps(doc, indent=2, allow_nan=False) + '\n')


def image(path, mode=cv.IMREAD_COLOR):
    result = cv.imread(str(path), mode)
    if result is None:
        raise FileNotFoundError(path)
    return result


def write(path, img):
    if not cv.imwrite(str(path), img):
        raise OSError(f'Cannot write {path}')


def plan(photo, lot, ground, work, span, overlap):
    """Tile the lot in oriented feet; render only a reduced selection map here."""
    if not 0 < overlap < 1 or min(span) <= 0 or lot.shape != photo.shape[:2]:
        raise ValueError('Invalid sector dimensions, overlap, or lot mask shape')
    frame = Frame.around(ground, lot, .8, oriented=True)
    mask = frame.from_photo_img(lot, ground, cv.INTER_NEAREST) > 0
    overview = frame.from_photo_img(photo, ground)
    jobs = {}
    windows = np.maximum(2, np.ceil(np.asarray(span) / frame.res).astype(int))

    def positions(length, window):
        last = max(0, length-window)
        count = int(np.ceil(last / (window*(1-overlap)))) + 1
        return np.linspace(0, last, count).round().astype(int)

    for r, y in enumerate(positions(frame.h, windows[1])):
        for c, x in enumerate(positions(frame.w, windows[0])):
            u, v = min(x+windows[0], frame.w), min(y+windows[1], frame.h)
            if not mask[y:v, x:u].any():
                continue
            name = f'r{r:02d}c{c:02d}'
            jobs[name] = {'origin': (frame.g0 + [x*frame.res, y*frame.res]).tolist(),
                          'span': [(u-x)*frame.res, (v-y)*frame.res], 'rot': frame.R.tolist()}
            cv.rectangle(overview, (x,y), (u-1,v-1), (40,225,255), 1)
            cv.putText(overview, name, (x+4,y+17), cv.FONT_HERSHEY_SIMPLEX, .4, (10,10,10), 3, cv.LINE_AA)
            cv.putText(overview, name, (x+4,y+17), cv.FONT_HERSHEY_SIMPLEX, .4, (255,255,255), 1, cv.LINE_AA)
    write(work/'grid.jpg', overview)
    save(work/'grid.json', jobs)


def stage(photo, ground, job, folder, oblique_photo=None):
    """Warp directly from native photo, with a sampling rate from the local Jacobian."""
    origin, span, rot = (np.asarray(job[k]) for k in ('origin','span','rot'))
    corners = np.array([[0,0], [span[0],0], span, [0,span[1]]])
    ground_corners = (origin + corners) @ rot
    oblique = ground.to_photo(ground_corners)
    # Preserve the finest directional sampling in the crop (the warp adds no detail).
    axes = (ground.to_photo(ground_corners[:, None, :] + np.eye(2)*.5) -
            ground.to_photo(ground_corners[:, None, :] - np.eye(2)*.5)).reshape(-1,2,2).transpose(0,2,1)
    ppft = float(np.linalg.svd(axes, compute_uv=False)[:,0].max())
    frame = Frame(origin, 1 / ppft, np.ceil(span*ppft).astype(int), rot)
    pad = .05 * np.ptp(oblique, axis=0)
    x,y = np.maximum(0, np.floor(oblique.min(0)-pad).astype(int))
    u,v = np.minimum(photo.shape[1::-1], np.ceil(oblique.max(0)+pad).astype(int)+1)
    if u <= x or v <= y:
        raise ValueError('Sector misses the native image')
    folder.mkdir(mode=0o700)
    src = frame.from_photo_img(photo, ground)
    write(folder/'source.png', src)
    write(folder/'boost.png', boost(src))
    if oblique_photo is not None and oblique_photo.shape != photo.shape:
        raise ValueError('Both views must share a registered camera frame')
    write(folder/'oblique.png', (photo if oblique_photo is None else oblique_photo)[y:v,x:u])
    save(folder/'scale.json', {'feet_per_pixel': frame.res,
                              'oblique_to_topdown': (frame.photo_to_frame(ground) @
                                  [[1,0,int(x)],[0,1,int(y)],[0,0,1]]).tolist()})
    for name in ('method.md','lessons.md'):
        shutil.copyfile(DOCS/name, folder/name)
    shutil.copyfile(DOCS.parent/'pipeline/v3/lines/replay/render.py', folder/'render.py')
    return frame.meta()


def main():
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('plan','stage','trace'))
    p.add_argument('work', type=Path)
    p.add_argument('--photo', type=Path)
    p.add_argument('--original', type=Path,help='Optional raw photo registered to --photo, for the oblique crop')
    p.add_argument('--camera', type=Path)
    p.add_argument('--lot', type=Path)
    p.add_argument('--span', type=float, nargs=2, default=(116.,88.))
    p.add_argument('--overlap', type=float, default=.22)
    p.add_argument('--sector')
    p.add_argument('--timeout', type=int, default=1800)
    a = p.parse_args()
    if a.action == 'plan':
        plan(image(a.photo), image(a.lot, cv.IMREAD_GRAYSCALE), Ground.load(a.camera), a.work, a.span, a.overlap)
    else:
        jobs = load(a.work/'grid.json')
        folder = a.work/'blind'/a.sector
        if a.action == 'stage':
            meta = stage(image(a.photo), Ground.load(a.camera), jobs[a.sector], folder,
                         image(a.original) if a.original else None)
            save(a.work/f'{a.sector}-frame.json', meta)
        else:
            prompt = f'Use `{quote(sys.executable)} -E` for every Python command. Do not install packages.\n\n' + PROMPT
            (folder/'prompt.txt').write_text(prompt)
            receipt = agent_session(folder, [folder/k for k in ('source.png','boost.png','oblique.png')],
                                    prompt, effort='xhigh', model='gpt-6.2-astra', timeout=a.timeout)
            print(json.dumps(receipt), flush=True)
            sys.exit(bool(receipt['exit']))


if __name__ == '__main__':
    main()
