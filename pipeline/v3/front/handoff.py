"""Package a finished front run without changing it or launching a model.

    python -m pipeline.v3.front.handoff --run PRIVATE_RUN --out PRIVATE_HANDOFF
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

from .common import FOLDERS, Run, StageError, dump, image, inside_repo, load, px, sha, write, write_mask
from .protect import ATTACH_DE, LINE_LENGTH, fill_holes, lab, line_kernels, pavement_level, touching
from ..cleanslate.concrete import dilate
from ..slab.common import CODE

VERSION = 1
BINARY = 'PNG uint8 binary 0/255'
LABELS = 'PNG uint8 slab class codes, plus the handoff ground codes'
MATTE = 'PNG uint8 matte 0-255'
# Ground codes beside the slab classes. ``conditional`` ground can carry a marking but needs evidence; the others say
# why a pixel can't. A map without them (any map made before these rules) is read exactly as before.
GROUND = dict(conditional=12, grass=13, building=14, curb=15, wheel_stop=16, base=17)

# Pixel sizes are presets at 5280 wide, carried to the photo's width with ``px``.
SPECK = 24              # a grass or building label smaller than this square is colour-map noise, not ground
CURB = 16               # widest curb strip read beside grass
WALL = 24               # how far past a building label its wall can reach
EDGE = 5                # a kept ground edge this near grass is its curb
RIM = 16                # uncertain ground kept along the lot outline
FLAT_L, FLAT_AB = 14., 6.   # smoothed ground this near the lot's own pavement level is the same surface
WIRE = 48               # shortest straight dark run read as a wire
WIRE_WIDE = 9           # ... and the widest
MATTE_DE = 10.          # an object pixel differs from the pavement around it by more than this (LAB)


def raster(path: Path, shape: tuple[int, int], values: tuple | None = (0, 255)) -> np.ndarray:
    data = image(path, cv.IMREAD_UNCHANGED)
    if data.shape != shape or data.dtype != np.uint8:
        raise StageError(f'{path}: expected single-channel uint8, frame {shape[::-1]}; got {data.shape}, {data.dtype}')
    if values is not None and not np.isin(np.unique(data), values).all():
        raise StageError(f'{path}: unexpected pixel values; expected only {values}')
    return data


def photo_record(path: Path) -> dict:
    with Image.open(path) as im:
        frame = ImageOps.exif_transpose(im).size if im.getexif().get(274, 1) in (5, 6, 7, 8) else im.size
        return dict(path=str(path), sha256=sha(path), frame=list(frame), format=f'{im.format} {im.mode}')


def convert(lot, paint, body, shadow, grass, building, concrete, parts, covers, pads, wheel_stops, kept):
    """Resolve only disagreements the native run has evidence for; don't grow paint into its surroundings."""
    edges = parts == 3
    # A colour-map edge is not exact in the native raster. Where it crosses a
    # native stripe, leave edge cells to the existing line tool's own evidence
    # check. Do not grow the paint class or open a confirmed kept edge.
    cell = max(1, int(np.ceil(lot.shape[1] / 2048)))
    near_paint = cv.dilate(paint.astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*cell+1, 2*cell+1))) > 0
    ambiguous_edge = concrete & ~lot & ~paint & near_paint & ~edges & ~grass & ~building & ~wheel_stops
    hard = building | grass | wheel_stops | (edges & ~paint) | (concrete & ~lot & ~paint & ~ambiguous_edge & ~pads)
    # A cover/drain is ground, not a standing object. A flat pad can carry visible paint.
    # The clear's appearance-consensus keep can also label fragments of hatching as
    # fixtures. Do not take a weak keep label over corroborating native lot paint.
    weak_keep = (parts == 4) & ~covers & ~pads & ~wheel_stops
    conflict = weak_keep & paint & ~hard & ~kept
    objects = ((parts == 1) | (parts == 2) | (weak_keep & ~conflict) | kept) & ~edges & ~wheel_stops
    unsure = (concrete & lot & ~paint & ~edges) | (edges & paint & ~grass & ~building) | conflict | ambiguous_edge
    cls = np.zeros(lot.shape, np.uint8)
    cls[lot] = CODE['pavement']
    cls[lot & shadow] = CODE['shadow']
    cls[paint] = CODE['paint']
    cls[body & (lot | paint)] = CODE['vehicle']
    cls[covers | (pads & ~paint)] = CODE['ground_fixture']
    cls[hard] = CODE['outside']
    cls[objects | wheel_stops] = CODE['fixture']
    return cls, hard, objects, unsure


def pieces(m, least):
    """``m`` without its connected pieces smaller than ``least`` pixels."""
    n, labels, stats, _ = cv.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    big = stats[:, cv.CC_STAT_AREA] >= least
    big[0] = False
    return big[labels]


def disk(r):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*r+1, 2*r+1))


def morph(m, how, r):
    return cv.morphologyEx(m.astype(np.uint8), how, disk(r)) > 0


def departure(photo, sample, s):
    """LAB of every pixel minus the open pavement's own level around it."""
    v = lab(photo)
    return v - pavement_level(v, sample, s).astype(np.float32)


def snapped(building, diff, s):
    """Pixels just outside a building label that look like the building beside them, not like pavement: the colour map's edge
    is only good to a cell or two."""
    inside = cv.erode(building.astype(np.uint8), disk(px(3, s, 1))) > 0
    if not inside.any():
        return np.zeros_like(building)
    d, nearest = cv.distanceTransformWithLabels((~inside).astype(np.uint8), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
    band = ~building & (d <= px(3, s, 1)+px(8, s, 3))
    colour = np.zeros((int(nearest.max())+1, 3), np.float32)
    colour[nearest[inside]] = diff[inside]
    here = diff[band]
    own = np.linalg.norm(here-colour[nearest[band]], axis=1)
    like = np.zeros_like(building)
    like[band] = (own < .6*np.linalg.norm(here, axis=1)) & (own < ATTACH_DE)
    # A grey wall can be as bright as the pavement and still have its own faint tint.
    tint = np.dstack([cv.blur(diff[..., k], (3, 3)) for k in (1, 2)])
    there = np.zeros((len(colour), 2), np.float32)
    there[nearest[inside]] = tint[inside]
    like[band] |= (np.linalg.norm(tint[band]-there[nearest[band]], axis=1) < 2.5) & (np.linalg.norm(tint[band], axis=1) > 3.) & (np.abs(here[:, 0]) < FLAT_L)
    return touching(morph(like, cv.MORPH_OPEN, 1) | building, building) & ~building


def surface(lot, paint, body, grass, building, concrete, parts, stops, diff, shown, s):
    """What each pixel can physically carry. Material alone never blocks: a label is a veto only for grass, a building
    footprint, a wheel stop and a curb. Returns {name: mask}."""
    least = px(SPECK, s, 6)**2
    grass, building = pieces(grass, least), pieces(building, least)
    building |= snapped(building, diff, s) & ~grass & ~paint & ~body
    blocked = grass | building | stops
    # Native paint that runs away from the grass is a stall line ending there; a strip that only follows it is a curb.
    beside = dilate(grass, px(CURB, s, 3))
    n, labels, stats, _ = cv.connectedComponentsWithStats(paint.astype(np.uint8), connectivity=8)
    away = np.bincount(labels.ravel(), weights=(~beside).ravel(), minlength=n) >= .5*stats[:, cv.CC_STAT_AREA]
    away[0] = False
    marking = away[labels]
    odd = (np.linalg.norm(diff, axis=2) > ATTACH_DE) & ((diff[..., 0] > 0) | (np.hypot(diff[..., 1], diff[..., 2]) > 2*FLAT_AB))   # not mere shade
    curb = touching((odd & beside & ~marking) | grass, grass) & ~grass
    # A pale strip that leaves the grass is a stall line or a walk; only a coloured one, or one that hugs the grass, is a curb.
    plain = curb & (np.hypot(diff[..., 1], diff[..., 2]) < 2*FLAT_AB)
    off = cv.distanceTransform((~grass).astype(np.uint8), cv.DIST_L2, 5)
    n, labels = cv.connectedComponents(plain.astype(np.uint8), connectivity=8)
    reach = np.zeros(n, np.float32)
    np.maximum.at(reach, labels[plain], off[plain])
    curb &= ~(plain & (reach[labels] >= .7*px(CURB, s, 3)) & (off > px(3, s, 1)))
    curb |= (parts == 3) & dilate(grass, px(EDGE, s, 3)) & ~marking
    curb &= ~blocked
    blocked |= curb
    # The same surface as the lot, joined to it: asphalt, whatever the colour map called it.
    k = px(15, s, 5) | 1
    smooth = [cv.medianBlur(np.clip(diff[..., i]+128, 0, 255).astype(np.uint8), k).astype(np.float32)-128 for i in range(3)]
    flat = (np.abs(smooth[0]) < FLAT_L) & (np.hypot(smooth[1], smooth[2]) < FLAT_AB)
    flat = morph(morph(flat, cv.MORPH_OPEN, px(4, s, 1)), cv.MORPH_CLOSE, px(6, s, 2))
    other = ~lot & ~blocked & ~body
    near = dilate(lot, px(RIM, s, 4))
    asphalt = touching((flat & other & (concrete | near)) | lot, lot) & ~lot
    asphalt = pieces(asphalt, least)
    # Everything else that joins the lot is ground that needs evidence: concrete, a kept edge, the outline's own rim.
    edge = other & ~asphalt
    # A wall's cap or foot can reach past the building label. Beside a building, ground that does not look like the lot is not
    # refused (it can be the wall's own shade, with real lines in it), but a line there has to be seen.
    k = px(5, s, 3) | 1
    soft = np.dstack([cv.medianBlur(np.clip(shown[..., i]+128, 0, 255).astype(np.uint8), k).astype(np.float32)-128 for i in range(3)])
    wall = dilate(building, px(WALL, s, 6)) & (np.linalg.norm(soft, axis=2) > FLAT_L) & ~blocked & ~marking
    wall = touching(wall | building, building) & ~building
    conditional = touching((edge & (concrete | (parts == 3) | near | fill_holes(lot | asphalt))) | lot | asphalt, lot) & edge
    asphalt &= ~wall
    conditional |= wall & (lot | asphalt | body)
    return dict(grass=grass, building=building, curb=curb, asphalt=asphalt, conditional=conditional)


def relabel(lot, paint, body, shadow, grass, building, concrete, parts, covers, pads, wheel_stops, kept, pale, plan, diff):
    """The ground map from ``surface``. Returns (ground a marking can lie on, labels, hard, receipt notes)."""
    hard = plan['grass'] | plan['building'] | plan['curb'] | wheel_stops
    base = (lot | plan['asphalt']) & ~hard & ~plan['conditional']
    # A cover or drain is dark iron; a bright compact thing on open pavement is paint. A pad is pale and plain: one with
    # paint's colour, or with the notched outline of an arrow, is a marking.
    pad = pads.copy()
    n, labels, stats, _ = cv.connectedComponentsWithStats(pads.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        cut = np.s_[y:y+h, x:x+w]
        m = labels[cut] == i
        hull = cv.convexHull(cv.findNonZero(m.astype(np.uint8)))
        if np.hypot(*(np.median(diff[cut][m][:, k]) for k in (1, 2))) > 2*FLAT_AB or area < .75*cv.contourArea(hull):
            pad[cut] &= ~m
    cls = np.zeros(lot.shape, np.uint8)
    cls[plan['conditional']] = GROUND['conditional']
    cls[base] = CODE['pavement']
    cls[base & shadow] = CODE['shadow']
    cls[paint] = CODE['paint']
    cls[body] = CODE['vehicle']
    cls[((covers & ~pale) | pad) & ~paint & ~body] = CODE['ground_fixture']
    for name in ('building', 'grass', 'curb'):
        cls[plan[name]] = GROUND[name]
    cls[wheel_stops] = GROUND['wheel_stop']
    notes = dict(pixels={name: int((cls == code).sum()) for name, code in GROUND.items()},
                 disagreements={
                     'colour map says concrete, photo shows the lot surface': int((plan['asphalt'] & concrete).sum()),
                     'outline leaves it out, photo shows the lot surface': int((plan['asphalt'] & ~concrete).sum()),
                     'colour map says concrete inside the lot outline': int((concrete & lot).sum()),
                     'grass or building label too small to be ground': int((grass & ~plan['grass']).sum() + (building & ~plan['building']).sum()),
                     'native paint on grass, a building or a curb': int((paint & hard).sum()),
                     'cover or pad that is a marking': int(((covers & pale) | (pads & ~pad)).sum())})
    # A car on uncertain ground stays a car, so its bodywork is never read as paint; out of the lot, it still needs evidence.
    ground = (lot | base | plan['conditional']) & ~(plan['conditional'] & body)
    return ground.astype(np.uint8) * 255, cls, hard, notes


def wires_of(diff, seed, where, s):
    """Straight, thin, dark, isolated runs: a soft matte on the wire's own pixels. ``seed`` is what the clear kept; a run
    counts when some of it was kept. ``where`` leaves out vehicles, buildings and grass."""
    dark = np.clip(-diff[..., 0], 0, 255).astype(np.uint8)
    wide = px(WIRE_WIDE, s, 3)
    hat = cv.subtract(dark, cv.morphologyEx(dark, cv.MORPH_OPEN, disk(max(1, wide//2+1))))
    spread = 1.4826*float(np.median(np.abs(hat[where].astype(np.float32)-np.median(hat[where])))) if where.any() else 0.
    cut = max(6., float(np.median(hat[where]))+4*spread) if where.any() else 6.
    thin = ((hat > cut) & where).astype(np.uint8)
    long = px(WIRE, s, 14) | 1
    run = np.zeros(thin.shape, bool)
    c = (long-1)/2
    for deg in range(-60, 61, 5):           # steeper than this is a pole, not a wire
        kernel = np.zeros((long, long), np.uint8)
        dx, dy = np.cos(np.radians(deg))*c, np.sin(np.radians(deg))*c
        cv.line(kernel, (round(c-dx), round(c-dy)), (round(c+dx), round(c+dy)), 1, 1)
        run |= cv.morphologyEx(thin, cv.MORPH_OPEN, kernel) > 0
    # One long straight stretch tells a wire from a crack or the streaks of a tree's shadow.
    found = cv.HoughLinesP(run.astype(np.uint8)*255, 1, np.pi/360, 2*long, minLineLength=4*long, maxLineGap=px(20, s, 5))
    straight = np.zeros(thin.shape, np.uint8)
    for x0, y0, x1, y1 in found.reshape(-1, 4) if found is not None else ():
        cv.line(straight, (int(x0), int(y0)), (int(x1), int(y1)), 1, max(3, wide//2))
    joined = morph(run & (straight > 0), cv.MORPH_CLOSE, px(4, s, 1))
    n, labels, stats, _ = cv.connectedComponentsWithStats(joined.astype(np.uint8), connectivity=8)
    kept = (np.bincount(labels.ravel(), weights=seed.ravel(), minlength=n) > 0) | (stats[:, cv.CC_STAT_WIDTH] >= 4*long)
    kept[0] = False
    wire = kept[labels] & run
    # The clear also kept shorter pieces of the same wires, broken by paint and cars: long, and no wider than a bundle.
    joined = morph(run, cv.MORPH_CLOSE, px(4, s, 1))
    n, labels, stats, _ = cv.connectedComponentsWithStats(joined.astype(np.uint8), connectivity=8)
    seeded = np.bincount(labels.ravel(), weights=(seed & run).ravel(), minlength=n) > .5*long
    for i in np.flatnonzero(seeded & (stats[:, cv.CC_STAT_WIDTH] >= 1.5*long)):
        if i:
            x, y, w, h, _ = stats[i]
            q = np.argwhere(labels[y:y+h, x:x+w] == i).astype(np.float32)
            if np.sqrt(max(np.linalg.eigvalsh(np.cov(q.T))[0], 0)) < (wide/2 if stats[i, cv.CC_STAT_WIDTH] >= 3*long else wide/5):
                wire[y:y+h, x:x+w] |= (labels[y:y+h, x:x+w] == i) & run[y:y+h, x:x+w]
    near = dilate(wire, 1) if wire.any() else wire
    level = np.where(near, hat, 0).astype(np.float32)
    peak = cv.dilate(level, disk(wide))
    return np.where(near, np.clip(level/np.maximum(.6*peak, cut)*255, 0, 255), 0).astype(np.uint8)


def standing_objects(parts, kept, lot, paint, body, concrete, blocked, wires, diff, s):
    """The labelled things that really stand on the ground, fitted to their own pixels. Returns (objects, bases, dropped)."""
    half = cv.distanceTransform(paint.astype(np.uint8), cv.DIST_L2, 3)
    ridge = paint & (half >= cv.dilate(half, disk(2)))
    stroke = float(np.clip(np.median(half[ridge]), 1., px(6, s, 2))) if ridge.any() else 1.
    fat = max(int(np.ceil(1.5*stroke))+1, px(5, s, 2))  # wider than a painted stroke
    ours = ((parts == 1) | (parts == 2) | (parts == 4) | kept) & (wires < 90)
    colour = np.hypot(diff[..., 1], diff[..., 2])
    differs = np.linalg.norm(diff, axis=2) > MATTE_DE
    plain = colour < 1.4*FLAT_AB
    dark = differs & (diff[..., 0] < 0) & plain
    # Dark things: a flat stain, shadow or crack is dark too. It stands when it runs upright, or hangs on something upright.
    level = cv.medianBlur(np.clip(diff[..., 0]+128, 0, 255).astype(np.uint8), px(9, s, 3) | 1)
    free = ~blocked

    def runs_up(m, long):
        out = np.zeros(m.shape, bool)
        for kernel in line_kernels(px(long, s, 10) | 1):
            out |= cv.morphologyEx(m.astype(np.uint8), cv.MORPH_OPEN, kernel) > 0
        return out
    tall = runs_up(((level < 128-FLAT_L) & plain | differs & (diff[..., 0] < 0)) & free, 1.25*LINE_LENGTH)
    n, labels, stats, _ = cv.connectedComponentsWithStats(tall.astype(np.uint8), connectivity=8)
    height = np.maximum(stats[:, cv.CC_STAT_HEIGHT], 1)
    narrow = (height >= 4*stats[:, cv.CC_STAT_AREA]/height) & (np.bincount(labels.ravel(), weights=(ours & tall).ravel(), minlength=n) > height/2)
    narrow[0] = False
    upright = (parts == 1) | narrow[labels] | (runs_up((parts == 1) | (parts == 2), LINE_LENGTH) & (parts == 2) & ~paint)
    bar = morph(ours & (parts == 2) & dark, cv.MORPH_OPEN, 1)
    hung = touching(bar | upright, upright) & bar
    # Bright or coloured things: wider than a stroke, sharp-edged (a pool of lamplight is not), and joined to something that
    # stands or to a wall. The label often stops inside the thing, so it is followed to where its own colour ends.
    k = px(5, s, 3) | 1
    soft = np.dstack([cv.medianBlur(np.clip(diff[..., i]+128, 0, 255).astype(np.uint8), k).astype(np.float32)-128 for i in range(3)])
    tint = np.hypot(soft[..., 1], soft[..., 2])
    lively = (np.linalg.norm(soft, axis=2) > MATTE_DE) & ((soft[..., 0] > 0) | (tint > 1.4*FLAT_AB) & (soft[..., 2] > -FLAT_AB)) & free
    lively &= ~body | dilate(upright, px(30, s, 8))     # inside a removed outline only what belongs to something standing
    lively &= ~(concrete & ~lot) | (tint > 2.5*FLAT_AB)         # a walk is pale all over; only what is coloured stands out on it
    slope = np.hypot(cv.Sobel(soft[..., 0], cv.CV_32F, 1, 0), cv.Sobel(soft[..., 0], cv.CV_32F, 0, 1)) + np.hypot(
        cv.Sobel(soft[..., 2], cv.CV_32F, 1, 0), cv.Sobel(soft[..., 2], cv.CV_32F, 0, 1))
    support = upright | blocked
    wide = morph(lively, cv.MORPH_OPEN, fat)
    n, labels, stats, _ = cv.connectedComponentsWithStats(wide.astype(np.uint8), connectivity=8)
    count = lambda m: np.bincount(labels.ravel(), weights=m.ravel(), minlength=n)
    rim = wide & (cv.erode(wide.astype(np.uint8), disk(1)) == 0) & ~dilate(support | paint, px(6, s, 2))
    around = count(rim)
    sharp = count(rim*slope) / np.maximum(around, 1) > 120
    size = np.maximum(stats[:, cv.CC_STAT_AREA], 1)
    ours_, walk, colour_ = (count(m & wide)/size > .5 for m in (ours, dilate(concrete, 2), tint > 1.4*FLAT_AB))
    touch = count(dilate(support, px(4, s, 2)) & wide) > 0
    held = touch & (ours_ | walk & colour_ | (count(body & wide) > .5*size)) & (sharp | (around == 0)) & (count(paint & wide) < .5*size)
    held |= ours_ & walk & colour_ & sharp          # a sign's footing, a wheel stop: kept, coloured, and not the lot's surface
    # Markings are white, yellow or blue. A wide red or green thing on the lot is not one, labelled or not.
    red, yellow = soft[..., 1], soft[..., 2]
    tinted = lively & ((red > 1.4*FLAT_AB) & (red > .7*yellow) | (red < -1.4*FLAT_AB) & (yellow > -FLAT_AB/2))
    foreign = morph(tinted, cv.MORPH_OPEN, px(3, s, 1)) & dilate(lot | concrete | body, px(WALL, s, 6))     # on the ground, not a red sky
    stands = held & (size < px(300, s, 60)**2)
    stands[0] = False
    foreign |= ((count(foreign & wide) > .3*size) & (size < px(300, s, 60)**2) & (np.arange(n) > 0))[labels]
    grown = stands[labels] | foreign
    grown |= dilate(grown, px(3, s, 1)) & lively & ~paint
    grown = dilate(grown, px(2, s, 0)) if px(2, s, 0) else grown       # its own soft edge
    n, labels, stats, _ = cv.connectedComponentsWithStats((wide & ours & (sharp & (stats[:, cv.CC_STAT_AREA] > 0))[labels]).astype(np.uint8), connectivity=8)
    w, h, area = (stats[:, k] for k in (cv.CC_STAT_WIDTH, cv.CC_STAT_HEIGHT, cv.CC_STAT_AREA))
    bollard = (h >= 2.2*w) & (area > .5*w*h)            # free-standing, upright and wider than any stripe
    bollard[0] = False
    objects = upright | hung | grown | bollard[labels] | kept
    objects = morph(objects, cv.MORPH_CLOSE, px(4, s, 1)) & (objects | (ours & differs & ~paint)) & (wires < 90)
    lost = ours & ~objects
    dropped = {'wire, handed over as its own matte': int((((parts == 4) | (parts == 2)) & (wires >= 90)).sum()),
               'looks like the pavement around it (halo)': int((lost & ~differs).sum()),
               'flat and dark: stain, shadow or crack': int((lost & dark).sum()),
               'flat and bright, pavement on every side: a marking or patch': int((lost & differs & ~dark).sum())}
    # Its base is the lowest part of a standing thing, where it meets the ground.
    n, labels, stats, _ = cv.connectedComponentsWithStats(objects.astype(np.uint8), connectivity=8)
    yy = np.arange(objects.shape[0])[:, None]
    foot = stats[:, cv.CC_STAT_TOP]+stats[:, cv.CC_STAT_HEIGHT]-np.maximum(2, np.minimum(stats[:, cv.CC_STAT_WIDTH], stats[:, cv.CC_STAT_HEIGHT]//6))
    bases = objects & (yy >= foot[labels]) & ~kept
    return objects, bases, dropped


def build(run: Path, out: Path, *, in_stage: bool = False, ground: str = 'surface', objects: str = 'fitted') -> dict:
    """``ground`` and ``objects`` switch the two corrections separately; ``labels`` for both is the first handoff, byte for byte."""
    run, out = run.resolve(), out.resolve()
    if inside_repo(out):
        raise StageError('--out must be a private folder outside the source repository')
    if run.is_relative_to(out) or (out.is_relative_to(run) and not (in_stage and out == run / FOLDERS['handoff'])):
        raise StageError('standalone handoff needs an output folder separate from the finished run')
    src = run / FOLDERS['photo']
    master = run / FOLDERS['condition'] / 'master.png'
    original = src / 'source.png'  # EXIF-upright, in the exact frame used for every mask
    lot_path = run / FOLDERS['masks'] / 'lot.png'
    absent = [str(p) for p in (master, original, lot_path) if not p.is_file()]
    if absent:
        raise StageError('missing required files: ' + ', '.join(absent))
    inputs, files = {}, {}
    missing = [] if objects == 'fitted' else ['wires: the front half supplies no wire mask']
    files['clean'], files['original'] = photo_record(master), photo_record(original)
    for role in ('clean', 'original'):
        files[role]['sources'] = [files[role]['path']]
    frame = files['clean']['frame']
    shape = tuple(frame[::-1])
    if files['original']['frame'] != frame:
        raise StageError(f'{original}: frame {files["original"]["frame"]} does not match {master}: {frame}')

    def record(path, fmt, size=frame):
        key = str(path)
        inputs[key] = dict(path=key, sha256=sha(path), frame=size, format=fmt)
        return key

    # Record the original encoded file too, when the archived run has it.
    originals = sorted(p for p in src.glob('original.*') if p.is_file())
    if len(originals) == 1:
        raw = photo_record(originals[0])
        inputs[raw['path']] = raw
        files['original']['sources'] = [raw['path']]

    def read_mask(stage_name, name, values=(0, 255)):
        path = run / FOLDERS[stage_name] / (name + '.png')
        if not path.is_file():
            missing.append(str(path.relative_to(run)))
            return np.zeros(shape, np.uint8), []
        data = raster(path, shape, values)
        return data, [record(path, BINARY if values == (0, 255) else 'PNG uint8 front protection labels')]

    lot, lot_src = read_mask('masks', 'lot')
    masks = {k: read_mask('masks', k) for k in ('paint', 'body', 'shadow', 'grass', 'building', 'concrete', 'kept_objects')}
    parts, part_src = read_mask('clear', 'protected_parts', (0, 1, 2, 3, 4))
    keep, keep_src = read_mask('clear', 'keep')
    covers, pads, stops, pale = (np.zeros(shape, bool) for _ in range(4))
    condition = run / FOLDERS['condition']
    feature_receipt = condition / 'features.json'
    feature_src = []
    if feature_receipt.is_file():
        feature_src.append(record(feature_receipt, 'JSON native feature boxes'))
        for row in load(feature_receipt):
            typ = row['type']
            if not row.get('verified') or typ not in ('concrete_pad', 'elongated_fixture', 'cover_or_drain'):
                continue
            feature = condition / 'feature_masks' / f"{row['id']}.png"
            if not feature.is_file():
                missing.append(str(feature.relative_to(run)))
                continue
            x, y, r, b = row['mask_box']
            if not (0 <= x < r <= frame[0] and 0 <= y < b <= frame[1]):
                raise StageError(f'{feature}: feature box lies outside {frame}')
            cut = np.s_[y:b, x:r]
            m = raster(feature, (b-y, r-x)) > 0
            feature_src.append(record(feature, BINARY + ' (box-local)', [r-x, b-y]))
            if typ == 'concrete_pad':
                pads[cut] |= m
            elif typ == 'elongated_fixture':
                stops[cut] |= m & ((keep[cut] > 0) | (parts[cut] == 4))
            else:
                covers[cut] |= m
                pale[cut] |= m & (row.get('polarity', -1) > 0)
    else:
        missing.append(str(feature_receipt.relative_to(run)))
    paint, body, shadow, grass, building, concrete, kept = [data > 0 for data, _ in masks.values()]
    given = dict(lot=lot > 0, paint=paint, body=body, shadow=shadow, grass=grass, building=building, concrete=concrete,
                 parts=parts, covers=covers, pads=pads, wheel_stops=stops, kept=kept)
    cls, hard, matte, unsure = convert(**given)
    layers, notes = [], {}
    if ground == 'surface' or objects == 'fitted':
        s = frame[0] / 5280
        plain = (lot > 0) & (parts == 0) & ~(grass | building | concrete)
        sample = plain & ~dilate(body | shadow | paint, px(8, s, 3))
        sample = sample if sample.sum() >= 200 else plain if plain.any() else lot > 0
        diff = departure(image(original), sample, s)
        # Behind a removed car the original shows the car. What stands there shows only in the clean photo.
        behind = dilate(body, px(2, s, 1))
        shown = np.where(behind[..., None], departure(image(master), sample, s), diff)
        plan = surface(lot > 0, paint, body, grass, building, concrete, parts, stops, diff, shown, s)
    bases, plain_lot = np.zeros(shape, bool), lot > 0
    if objects == 'fitted':
        blocked = plan['grass'] | plan['building'] | plan['curb'] | stops
        wires = wires_of(diff, (parts == 4) | (parts == 2), (lot > 0) & ~(body | plan['grass'] | plan['building'] | (parts == 1)) | plan['conditional'] | plan['asphalt'], s)
        matte, bases, notes['left_out_of_objects'] = standing_objects(parts, kept, plain_lot, paint, body, concrete, blocked, wires, shown, s)
        layers = [('wires', wires, MATTE, part_src)]
    if ground == 'surface':
        lot, cls, hard, notes['ground'] = relabel(**given, pale=pale, plan=plan, diff=diff)
        unsure = cls == GROUND['conditional']
        cls[matte] = CODE['fixture']
        cls[hard] = np.where(cls[hard] == CODE['fixture'], CODE['outside'], cls[hard])
        # A base is labelled, and the object matte keeps paint off it. It is not a veto on the layout: a line that passes
        # behind it stays one line, and is not judged (or coloured) as two.
        cls[bases & ~hard] = GROUND['base']
        notes['ground']['pixels']['base'] = int(bases.sum())
    elif objects == 'fitted':
        cls = convert(**dict(given, parts=np.where(parts == 3, 3, 0), kept=np.zeros(shape, bool)))[0]
        cls[matte | stops] = CODE['fixture']
    out.mkdir(parents=True, exist_ok=True)
    def sources(*names):
        return [p for k in names for p in masks[k][1]]

    for name, data, fmt, provenance in (
        ('lot', lot, BINARY, lot_src),
        ('map', cls, LABELS, lot_src + part_src + keep_src + feature_src + sources(*masks)),
        *layers,
        ('hard', hard, BINARY, lot_src + part_src + keep_src + feature_src + sources('paint', 'grass', 'building', 'concrete')),
        ('objects', matte, BINARY, part_src + keep_src + feature_src + sources('kept_objects', 'paint', 'grass', 'building', 'concrete') + lot_src),
        ('unsure', unsure, BINARY, lot_src + part_src + keep_src + feature_src + sources('concrete', 'paint', 'grass', 'building', 'kept_objects')),
    ):
        path = out / f'{name}.png'
        if path.is_symlink():
            raise StageError(f'refusing to overwrite linked output: {path}')
        (write_mask if data.dtype == bool else write)(path, data)
        files[name] = dict(path=path.name, sources=provenance, sha256=sha(path), frame=frame, format=fmt)
    if notes:
        notes = dict(rules=dict(ground=ground, objects=objects, codes=GROUND), **notes)
    receipt = dict(version=VERSION, front_run=str(run), frame=frame, files=files, inputs=inputs, missing=missing, **notes,
                   unsure=dict(pixels=int(unsure.sum()), reasons=['joins the lot but is not its surface: a marking there needs evidence'] if ground == 'surface' else [
                                                                  'map concrete inside the final lot without native paint or a kept edge',
                                                                  'native paint overlaps a kept edge',
                                                                  'native paint overlaps an untyped clear keep',
                                                                  'coarse concrete edge is within one map cell of native paint']))
    dump(out / 'handoff.json', receipt)
    return receipt


def stage(run: Run) -> dict:
    out = run.out / FOLDERS['handoff']
    doc = build(run.out, out, in_stage=True)
    return dict(receipt=str((out / 'handoff.json').relative_to(run.out)), frame=doc['frame'], missing=doc['missing'])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--ground', choices=('surface', 'labels'), default='surface',
                   help='surface: what the ground can carry, checked on the photo; labels: the colour-map labels as vetoes (RE-111)')
    p.add_argument('--objects', choices=('fitted', 'labels'), default='fitted',
                   help='fitted: standing things on their own pixels and wires apart; labels: every protection label (RE-111)')
    a = p.parse_args()
    try:
        build(a.run, a.out, ground=a.ground, objects=a.objects)
    except (StageError, OSError, ValueError) as error:
        p.error(str(error))
    print(a.out / 'handoff.json')


if __name__ == '__main__':
    main()
