"""Stage 4: vehicles and people with shadows, paint, ground features, and a decision per item.

Reused: the tiled YOLO segmenter of ``inspect.run.detect``, the body-attached shadow
estimate of ``lane1/round2.shadow_mask`` and ``cleanslate.ground_features.proposals``.
Glue that replaces Fraser's hand inputs: the on-lot decision from the outline and colour
map, and a paint mask thresholded from this photo's own pavement statistics.
"""
from __future__ import annotations

import importlib
from inspect import signature
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pipeline.v3.cleanslate.concrete import dilate
from pipeline.v3.cleanslate.ground_features import proposals
from pipeline.v3.judge.codex import Codex

from .common import REPO, Run, StageError, dump, image, load, mask, px, sha, write, write_mask
from .review import panels, sheet

CLASSES = ('lot', 'concrete', 'building', 'street', 'grass', 'other property', 'other')
WEIGHTS = (Path('/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals/RE-028/yolo11x-seg.pt'),
           REPO / '.deps/yolo11m-seg.pt')
PEOPLE = {'person'}
# Decision rules (Berj, Dec 8). Vehicles go when they stand on the property; a vehicle on the public
# street stays. People go wherever they stand in the frame, with what they carry. These temporary
# things go wherever they stand too; the detector has no class for them, so the vision model lists them.
TEMPORARY = ('donation bin', 'drop box', 'traffic cone')


def ellipse(r: int) -> np.ndarray:
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1,) * 2)


def weights() -> Path:
    found = next((p for p in WEIGHTS if p.is_file()), None)
    if found is None:
        raise StageError('No YOLO segmentation weights on disk (looked for yolo11x-seg.pt and .deps/yolo11m-seg.pt)')
    return found


def detect(run: Run) -> dict:
    """Instance outlines for every vehicle and person in the frame, before the outline exists."""
    from pipeline.v3.inspect.run import detect as tiled
    folder = run.dir('masks')
    base = image(run.base)
    h, w = base.shape[:2]
    out = folder / 'detections.json'
    size = int(run.options.get('detect_tile', 1536))
    zoom = float(run.options.get('detect_zoom', 1.0))
    source = run.base
    if zoom != 1.0:  # diagnostic: small objects on a small photo
        source = folder / f'detect_x{zoom:g}.png'
        write(source, cv.resize(base, None, fx=zoom, fy=zoom, interpolation=cv.INTER_LANCZOS4))
    # Outlines, not boxes, decide what is a duplicate: cars parked side by side overlap as boxes.
    tiled(source, weights(), np.ones((round(h * zoom), round(w * zoom)), bool), out, size=size,
          dedup=str(run.options.get('detect_dedup', 'mask')))
    rows = load(out)['detections']
    bodies = np.zeros((h, w), np.uint8)
    for row in rows:
        pieces = [np.rint(np.asarray(p, np.float64) / zoom).astype(np.int32) for p in (row['polygon'], *row.get('parts', []))]
        row['polygon'], row['parts'] = pieces[0].tolist(), [p.tolist() for p in pieces[1:]]
        row['box'] = [int(round(v / zoom)) for v in row['box']]
        if len(pieces) > 1:       # the whole object, on both sides of whatever stands in front of it
            points = np.concatenate(pieces)
            row['box'] = [int(points[:, 0].min()), int(points[:, 1].min()), int(points[:, 0].max()) + 1, int(points[:, 1].max()) + 1]
        cv.fillPoly(bodies, pieces, 255)
    dump(out, dict(image_sha256=sha(run.base), weights=str(weights()), tile=size, zoom=zoom,
                   dedup=str(run.options.get('detect_dedup', 'mask')), detections=rows))
    write(folder / 'bodies_all.png', bodies)
    counts = {}
    for row in rows:
        counts[row['cls']] = counts.get(row['cls'], 0) + 1
    return dict(detections=len(rows), classes=counts, weights=weights().name)


def lot_files(run: Run) -> tuple[Path, Path]:
    folder = run.dir('outline')
    lot = next((p for p in (folder / 'sector-judge/lot.png', folder / 'lot.png') if p.exists()), None)
    colormap = next((p for p in (folder / 'corrected-map.png', folder / 'raw-color-map.png') if p.exists()), None)
    if lot is None or colormap is None:
        raise StageError('outline stage has no lot.png / colour map yet')
    return lot, colormap


def class_maps(colormap: Path, shape: tuple[int, int]) -> np.ndarray:
    from pipeline.v3.outline.lot_outline_lines import read_map
    return cv.resize(read_map(colormap), shape[::-1], interpolation=cv.INTER_NEAREST)


def outlines(row: dict) -> list[np.ndarray]:
    """Every piece of one object's outline: a pole in front of a car cuts its outline in two."""
    return [np.asarray(p, np.int32).reshape(-1, 2) for p in (row['polygon'], *row.get('parts', []))]


def ground_features(base: np.ndarray, lot: np.ndarray, envelope: np.ndarray, paint: np.ndarray, s: float,
                    smallest: float) -> tuple[list, dict]:
    """Covers, drains and pads on the pavement.

    The detector's sizes are pixels of a 5280-wide photo, so it is shown the photo at that width
    and its answers are mapped back. A find shorter than ``smallest`` is litter, not a fixture.
    """
    k = min(1 / s, 4.0)
    if abs(k - 1) < .05:
        rows = proposals(base, lot, envelope, paint, np.zeros(lot.shape, bool))
    else:
        size = (round(base.shape[1] * k), round(base.shape[0] * k))
        up = lambda a: cv.resize(a.astype(np.uint8), size, interpolation=cv.INTER_NEAREST) > 0
        shown = cv.resize(base, size, interpolation=cv.INTER_CUBIC if k > 1 else cv.INTER_AREA)
        rows = proposals(shown, up(lot), up(envelope), up(paint), np.zeros(size[::-1], bool))
        for row in rows:
            row['box'] = [int(round(v / k)) for v in row['box']]
            row['polygon'] = [[int(round(x / k)), int(round(y / k))] for x, y in row['polygon']]
    long_side = lambda r: max(r['box'][2] - r['box'][0], r['box'][3] - r['box'][1])
    kept = [r for r in rows if long_side(r) >= smallest]
    return kept, dict(shown_at=round(k, 3), proposals=len(rows), too_small=len(rows) - len(kept), smallest_px=round(smallest, 1))


def settle_lot(outline: np.ndarray, classes: np.ndarray, bodies: np.ndarray, grow: int) -> tuple[np.ndarray, np.ndarray, list]:
    """Drop outline pieces that are only a vehicle standing on other ground.

    The colour map paints every vehicle as pavement, so a car on the street comes back as a
    small lot of its own. A piece is dropped when a detected vehicle covers it and the ground
    around that vehicle is not the lot; its map class becomes the ground around it.
    """
    count, labels, stats, _ = cv.connectedComponentsWithStats(outline.astype(np.uint8), 8)
    lot, fixed, dropped = outline.copy(), classes.copy(), []
    if count <= 2:
        return lot, fixed, dropped
    main = 1 + int(stats[1:, cv.CC_STAT_AREA].argmax())
    near = dilate(bodies, grow)
    pavement = outline | (classes == CLASSES.index('lot'))
    for index in range(1, count):
        if index == main:
            continue
        x, y, w, h, area = (int(v) for v in stats[index])
        pad = max(3 * grow, (w + h) // 4)
        l, t, r, b = max(0, x - pad), max(0, y - pad), min(outline.shape[1], x + w + pad), min(outline.shape[0], y + h + pad)
        cut = np.s_[t:b, l:r]
        part = labels[cut] == index
        covered = float(near[cut][part].mean())
        ring = dilate(part | (near[cut] & dilate(part, grow)), pad) & ~part & ~near[cut]
        if covered < .8 or ring.sum() < 20 or float(pavement[cut][ring].mean()) > .2:
            continue
        around = int(np.bincount(classes[cut][ring], minlength=len(CLASSES)).argmax())
        lot[cut][part] = False
        fixed[cut][part] = around
        dropped.append(dict(box=[x, y, x + w, y + h], pixels=area, vehicle_cover=round(covered, 3), ground=CLASSES[around]))
    return lot, fixed, dropped


def toward_street(point: tuple[int, int], street: np.ndarray, lot: np.ndarray) -> float | None:
    """Share of the straight path from a ground point to the nearest street pixel that crosses the lot.

    None when the photo shows no street.
    """
    edge = street & ~(cv.erode(street.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    ys, xs = np.nonzero(edge)
    if not len(xs):
        return None
    nearest = int(np.argmin((xs - point[0]) ** 2 + (ys - point[1]) ** 2))
    steps = max(2, int(np.hypot(xs[nearest] - point[0], ys[nearest] - point[1])))
    px_ = np.rint(np.linspace(point[0], xs[nearest], steps)).astype(int)
    py_ = np.rint(np.linspace(point[1], ys[nearest], steps)).astype(int)
    return float(lot[py_, px_].mean())


def pavement_residual(base: np.ndarray, valid: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Lightness and colour of each pixel against its own pavement, and this photo's cuts for a mark.

    The local pavement level is a masked blur over ``valid``; each cut is 3.5 times the photo's
    own robust spread of that difference.
    """
    lab = cv.cvtColor(base, cv.COLOR_BGR2LAB).astype(np.float32)
    ok = valid.astype(np.float32)
    sigma = max(6.0, 45 * s)
    support = np.maximum(cv.GaussianBlur(ok, (0, 0), sigma), .001)

    def residual(channel):
        smooth = cv.medianBlur(np.uint8(np.clip(channel, 0, 255)), 3).astype(np.float32)
        return smooth - cv.GaussianBlur(smooth * ok, (0, 0), sigma) / support

    def spread(values):
        return float(1.4826 * np.median(np.abs(values - np.median(values))))

    d_l, d_a, d_b = (residual(lab[..., i]) for i in range(3))
    chroma = np.hypot(d_a, d_b)
    return d_l, chroma, max(7.0, 3.5 * spread(d_l[valid])), max(5.0, 3.5 * spread(chroma[valid])), sigma


RAISED_RIM = .20      # share of the pavement around a mark plainly darker than that pavement: the mark stands up
RAISED_SIDE = .35     # the same share along one long side alone (a wheel stop's shadow falls on one side)
STROKE = 2.0          # a painted stroke is at most this many times as wide as a stall line (arrow heads, symbols, stop bars)


def raised(d_l: np.ndarray, t_l: float, part: np.ndarray, rim: int, allowed: np.ndarray) -> tuple[bool, dict]:
    """Whether a mark stands up from the pavement (a wheel stop, a curb, a bollard base) or lies on it (paint).

    A thing that stands up casts its own shadow or shows a dark face beside it; paint lying on the
    pavement does not. Read from the pavement right around the mark (``rim`` pixels wide, only where
    ``allowed``): the share of it plainly darker than its own pavement (the photo's own cut ``t_l``),
    over the whole rim and along each long side. With too little pavement around it to tell, the mark
    is called flat (it lies on the surface), and the result says so.
    """
    ring = dilate(part, rim) & ~dilate(part, 1) & allowed
    ys, xs = np.nonzero(ring)
    if ys.size < 8:
        return False, dict(rim_px=int(ys.size), undecided=True)
    dark = d_l[ys, xs] < -t_l
    py, px_ = np.nonzero(part)
    centre = np.array([px_.mean(), py.mean()])
    if py.size >= 3:
        cov = np.cov(np.vstack([px_, py]).astype(np.float64))
        values, vectors = np.linalg.eigh(cov)
        vx, vy = vectors[:, int(np.argmax(values))]
    else:
        vx, vy = 1.0, 0.0
    side = (xs - centre[0]) * vy - (ys - centre[1]) * vx > 0
    shares = [float(dark[side].mean()) if side.any() else 0.0, float(dark[~side].mean()) if (~side).any() else 0.0]
    overall = float(dark.mean())
    up = overall >= RAISED_RIM or max(shares) >= RAISED_SIDE
    return up, dict(rim_px=int(ys.size), rim_dark=round(overall, 3), side_dark=[round(v, 3) for v in shares])


def upright(piece: np.ndarray, deepest: float, line: float) -> bool:
    """A compact solid piece that stands up: the photo is taken at a slant, so what lies on the ground
    is squashed top to bottom, while a bollard top, a sign plate or a post seen from the side is at
    least as tall as it is wide. Compact means no longer than twice its own solid width; strokes,
    hatching and symbols drawn in lines are longer than that, and a piece smaller than two stall-line
    squares is grain, not a thing."""
    ys, xs = np.nonzero(piece)
    if ys.size < 2 * (2 * line + 1) ** 2:
        return False
    length = max(cv.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))[1])
    return length <= 2 * (2 * deepest + 1) and np.ptp(ys) + 1 >= .9 * (np.ptp(xs) + 1)


def post(piece: np.ndarray, deepest: float, line: float) -> bool:
    """A straight piece standing within ten degrees of the picture's vertical, at least two and a half
    times as long as it is wide and no wider than a stroke: a post, or a sign on its post, seen from the
    side. (A painted line only looks like this where it runs straight away from the camera; the masks'
    own post rule makes the same call for thin marks at the lot's edge.)"""
    ys, xs = np.nonzero(piece)
    if ys.size < 2 * (2 * line + 1) ** 2:
        return False
    points = np.column_stack([xs, ys]).astype(np.float32)
    short, length = sorted(cv.minAreaRect(points)[1])
    if length < 2.5 * max(short, 1) or deepest > STROKE * (2 * line + 1) / 2:
        return False
    vx, vy = cv.fitLine(points, cv.DIST_L2, 0, .01, .01).ravel()[:2]
    return np.degrees(np.arctan2(abs(vx), abs(vy))) <= 10


def standing_cores(part: np.ndarray, depth: np.ndarray, line: float) -> np.ndarray:
    """The solid cores of a mark (what is left once everything as thin as a line is opened away) that
    stand up (``upright``), with a two-pixel margin: a bollard on a painted line is one mark with it."""
    radius = int(np.ceil(2 * line + 1))
    padded = np.pad(part, radius + 1).astype(np.uint8)
    cores = (cv.morphologyEx(padded, cv.MORPH_OPEN, ellipse(radius)) > 0)[radius + 1:-radius - 1, radius + 1:-radius - 1]
    found = np.zeros(part.shape, bool)
    count, labels = cv.connectedComponents(cores.astype(np.uint8), connectivity=8)
    for index in range(1, count):
        core = labels == index
        if upright(core, float(depth[core].max()), line):
            found |= core
    return dilate(found, 2) & part if found.any() else found


def foreign_uprights(piece: np.ndarray, chroma: np.ndarray, t_c: float, line: float) -> np.ndarray:
    """Upright things touching coloured paint in the picture: a painted marking is one colour, so a
    white or grey blob on a blue or yellow marking that is compact and stands upright (``upright``) is
    something standing over the paint, such as a sign plate on its post, not part of it. Paint that is
    itself white or grey has nothing to split. Returned with a two-pixel margin."""
    values = chroma[piece]
    if not values.size or float(np.median(values)) <= 2 * t_c:
        return np.zeros(piece.shape, bool)
    other = piece & (chroma < .5 * float(np.median(values)))
    found = np.zeros(piece.shape, bool)
    count, labels = cv.connectedComponents(other.astype(np.uint8), connectivity=8)
    if count <= 1:
        return found
    depth = cv.distanceTransform(other.astype(np.uint8), cv.DIST_L2, 3)
    for index in range(1, count):
        blob = labels == index
        if upright(blob, float(depth[blob].max()), line):
            found |= blob
    return dilate(found, 2) & piece if found.any() else found


def flat_strokes(marks: np.ndarray, depth: np.ndarray, expected: np.ndarray, d_l: np.ndarray, t_l: float,
                 allowed: np.ndarray, rim: int, largest: float, skip: np.ndarray | None = None,
                 vivid: np.ndarray | None = None, fallback: np.ndarray | None = None,
                 chroma: np.ndarray | None = None, t_c: float = 0.0,
                 cores_out: np.ndarray | None = None) -> tuple[np.ndarray, list]:
    """Wide painted marks: hatching, symbols, arrows, stop bars that fail the thin-line test.

    A mark component is paint when its strokes are no wider than ``STROKE`` times a stall line at that
    height in the picture, its broad part (what is left of it once everything as thin as a line is
    opened away) is no larger than ``largest`` (a parked vehicle's body: a broad bright area is a pad,
    a walk or a light pool; a row of stall lines joined by its spine is thin everywhere and is not
    broad however long it is), it is vivid like paint (``vivid``: coloured, or far
    brighter than the pavement; a concrete pad or patch is only a little lighter) and it lies flat
    (``raised`` is false). A solid core of it that stands up (``standing_cores``: a bollard on a line),
    and with ``chroma`` a white blob standing on coloured paint (``foreign_uprights``: a sign plate), is
    left out of the paint and added to ``cores_out`` when given. ``skip`` marks components already called paint. When ``allowed`` leaves
    no pavement around a mark to read, ``fallback`` (a wider choice of pavement) is read instead.
    Returns the accepted pixels and one row per wide component.
    """
    count, labels, stats, _ = cv.connectedComponentsWithStats(marks.astype(np.uint8), 8)
    found = np.zeros(marks.shape, bool)
    rows = []
    if count <= 1:
        return found, rows
    widest = np.zeros(count, np.float32)
    np.maximum.at(widest, labels.ravel(), depth.ravel())
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index])
        part = labels[y:y + h, x:x + w] == index
        if skip is not None and skip[y:y + h, x:x + w][part].all():
            continue
        line = float(np.median(expected[y:y + h]))
        if widest[index] <= 2 * line + 1:          # a thin line: the thin test already decides it
            continue
        row = dict(box=[x, y, x + w, y + h], pixels=area, stroke_half_width=round(float(widest[index]), 2),
                   line_half_width=round(line, 2))
        disk = 2 * int(np.ceil(2 * line + 1)) + 1
        piece = np.pad(part, disk).astype(np.uint8)
        broad = int((cv.morphologyEx(piece, cv.MORPH_OPEN, ellipse(disk // 2)) > 0).sum()) if area > largest else 0
        row['broad_px'] = broad
        if widest[index] > STROKE * (2 * line + 1) or broad > largest:
            row.update(paint=False, reason='too broad for a painted stroke')
            rows.append(row)
            continue
        if vivid is not None and vivid[y:y + h, x:x + w][part].mean() < .5:
            row.update(paint=False, reason='not vivid like paint (a pad or a patch)')
            rows.append(row)
            continue
        pad = rim + 2
        l, t, r, b = max(0, x - pad), max(0, y - pad), min(marks.shape[1], x + w + pad), min(marks.shape[0], y + h + pad)
        window = np.s_[t:b, l:r]
        up, measures = raised(d_l[window], t_l, labels[window] == index, rim, allowed[window] & ~marks[window])
        if measures.get('undecided') and fallback is not None:
            up, measures = raised(d_l[window], t_l, labels[window] == index, rim, fallback[window] & ~marks[window])
            measures['read_in_shadow_reach'] = True
        row.update(measures, paint=not up, reason='raised: casts its own shadow' if up else
                   ('flat: too little pavement around to tell, wiped by default' if measures.get('undecided') else 'flat'))
        if not up:
            piece = labels[window] == index
            cores = standing_cores(piece, depth[window], line)
            if chroma is not None:
                cores |= foreign_uprights(piece, chroma[window], t_c, line)
            if cores.any():
                row['standing_core_px'] = int(cores.sum())
                if cores_out is not None:
                    cores_out[window] |= cores
            found[window] |= piece & ~cores
        rows.append(row)
    return found, rows


def painted_holes(base: np.ndarray, outline: np.ndarray, lot: np.ndarray, classes: np.ndarray, blocked: np.ndarray,
                  s: float, half_line: float, largest: float, close_px: int,
                  shadowed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Painted markings the lot outline left out, and the pavement between them.

    The colour map can name a painted stripe 'concrete' or a hatched aisle 'street', so the outline
    cuts them out of the lot and the lot's fill never reaches them; the photo's own paint then comes
    back along every edge. A gap of the outline no wider than a line (closed at the line's width), or a
    hole wholly enclosed by the lot (up to ``close_px`` or a quarter of the frame across), belongs to the lot surface when what it
    holds is paint lying on the lot's own pavement: it has marks brighter or more coloured than the
    pavement, those marks are thin lines or flat painted strokes, and nearly everything else in it
    looks like the lot's pavement. A hole of other ground (a concrete island, a walk, a pad, a pole
    base) or one with something standing in it stays out. Buildings and grass are never taken.
    Returns the surface to add, the paint in it, and the measures per hole.
    """
    stats = dict(holes=0, accepted=0, surface_px=0, paint_px=0, rejected={})
    valid = lot & ~blocked
    if valid.sum() < 500:
        return np.zeros(lot.shape, bool), np.zeros(lot.shape, bool), dict(stats, note='no open pavement')
    d_l, chroma, t_l, t_c, _ = pavement_residual(base, valid, s)
    mark = (d_l > t_l) | ((chroma > 2 * t_c) & (d_l > -t_l))
    pavement = (np.abs(d_l) <= t_l) & (chroma <= 2 * t_c)
    r = max(2, int(np.ceil(2 * half_line + 1)) + 1)
    pad = r + 2
    closed = cv.morphologyEx(np.pad(outline, pad).astype(np.uint8), cv.MORPH_CLOSE, ellipse(r))[pad:-pad, pad:-pad] > 0
    # Holes wholly enclosed by the lot: everything outside the outline not reachable from the frame's edge.
    outside = (~outline).astype(np.uint8)
    count, labels, st, _ = cv.connectedComponentsWithStats(outside, 4)
    h, w = outline.shape
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    enclosed = np.ones(count, bool)
    enclosed[edge] = False
    enclosed[0] = False
    # A hatched aisle can be a quarter of the frame across; what it holds is tested below either way.
    enclosed &= np.maximum(st[:, cv.CC_STAT_WIDTH], st[:, cv.CC_STAT_HEIGHT]) <= max(close_px, 2 * r, w // 4)
    others = np.isin(classes, [CLASSES.index('building'), CLASSES.index('grass')])
    candidate = (closed | enclosed[labels]) & ~outline & ~others & ~blocked
    count, labels, st, _ = cv.connectedComponentsWithStats(candidate.astype(np.uint8), 8)
    surface = np.zeros(lot.shape, bool)
    paint = np.zeros(lot.shape, bool)
    rim = max(2, int(round(2 * half_line + 1)))
    expected = np.full(lot.shape[0], max(half_line, .5), np.float32)
    reasons, listed = {}, []
    for index in range(1, count):
        x, y, bw, bh, area = (int(v) for v in st[index])
        if area < 4:
            continue
        stats['holes'] += 1
        p = rim + 3
        l, t, rr, b = max(0, x - p), max(0, y - p), min(w, x + bw + p), min(h, y + bh + p)
        window = np.s_[t:b, l:rr]
        part = labels[window] == index
        marks = part & mark[window]
        ground = part & pavement[window] & ~marks
        rest = part & ~marks & ~ground
        standing = np.zeros_like(marks)
        why = None
        if marks.sum() < max(4, .05 * area):
            why = 'no paint in it'
        elif rest.sum() > .25 * area:
            why = 'other ground in it'
        else:
            depth = cv.distanceTransform(marks.astype(np.uint8), cv.DIST_L2, 3)
            thin = depth.max() <= 2 * half_line + 1
            if not thin:
                allowed = (lot[window] | part) & ~blocked[window] & (~shadowed[window] if shadowed is not None else True)
                vivid = (chroma[window] > 2 * t_c) | (d_l[window] > 1.6 * t_l)
                cores = np.zeros_like(marks)
                wide, rows = flat_strokes(marks, depth, expected[t:b], d_l[window], t_l, allowed, rim, largest, vivid=vivid,
                                          chroma=chroma[window], t_c=t_c, cores_out=cores)
                # Thin pieces are lines and pass as they are; only the wider ones must be flat strokes.
                n, pieces = cv.connectedComponents(marks.astype(np.uint8), connectivity=8)
                deepest = np.zeros(n, np.float32)
                np.maximum.at(deepest, pieces.ravel(), depth.ravel())
                lines = marks & (deepest <= 2 * half_line + 1)[pieces]
                standing = marks & ~wide & ~lines & ~cores     # stands up or is too broad: never paint
                if standing.sum() > .25 * marks.sum():
                    why = 'raised or broad marks in it'
                standing |= cores               # upright things on the paint stay; the paint around them goes
        stood = np.zeros_like(marks)
        if not why:
            # A bollard top, a sign plate or a sign on its post in the hole is a piece of its own that
            # stands upright in the picture: compact and at least as tall as wide (``upright``), or
            # straight and standing within ten degrees of the picture's vertical like a post. It stays,
            # and the paint around it is still paint.
            n, pieces = cv.connectedComponents(marks.astype(np.uint8), connectivity=8)
            depth = cv.distanceTransform(marks.astype(np.uint8), cv.DIST_L2, 3)
            for index in range(1, n):
                piece = pieces == index
                deepest = float(depth[piece].max())
                if upright(piece, deepest, half_line) or post(piece, deepest, half_line):
                    stood |= dilate(piece, 2) & marks
                else:
                    stood |= foreign_uprights(piece, chroma[window], t_c, half_line)
        if not why:
            # A thing standing in the hole (a dumpster, a cart corral, a planter) casts its own shadow
            # onto the lot around it; paint lying in it does not.
            free = lot[window] & ~part & ~blocked[window]
            if shadowed is not None:
                free &= ~shadowed[window]
            up, _ = raised(d_l[window], t_l, part, 2 * rim, free)
            if up:
                why = 'something standing in it'
        if why:
            reasons[why] = reasons.get(why, 0) + 1
            if area >= 200:
                listed.append(dict(box=[x, y, x + bw, y + bh], pixels=area, rejected=why))
            continue
        # A raised piece in an accepted hole (a bollard base, a wheel stop) stays out of the lot with a
        # margin, and only the lines and flat strokes in the hole are paint.
        standing |= stood
        surface[window] |= part & ~dilate(standing, rim)
        paint[window] |= marks & ~standing
        stats['accepted'] += 1
        if standing.any():
            stats.setdefault('raised_left_out', []).append([x, y, x + bw, y + bh])
    stats.update(surface_px=int(surface.sum()), paint_px=int(paint.sum()), rejected=reasons, close_px=r, rejected_holes=listed)
    return surface, paint, stats


def paint_mask(base: np.ndarray, lot: np.ndarray, blocked: np.ndarray, s: float, *,
               measure: bool = True, standing: np.ndarray | None = None, wide: bool = False,
               largest: float = np.inf, shadowed: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Thin marks brighter or more coloured than their own pavement.

    The local pavement level is a masked blur; the cut is a multiple of this photo's
    own robust pavement spread, never a fixed number. Broad bright areas (pads, light
    pools) fail the thin test and stay out.

    ``measure`` reads "thin" from the photo instead of from its width: a line is as wide
    as its distance from the camera makes it, so the limit follows the height in the
    picture (twice the typical line there), and a wheel stop beside a far line is too
    thick to be paint. It also leaves out the colour smear next to a bright line, the
    lot's own edge strip, upright posts, and ``standing`` (where the outline tool cut
    around something that stands on the pavement).
    """
    valid = lot & ~blocked
    if valid.sum() < 500:
        return np.zeros(lot.shape, bool), dict(note='no open pavement')
    d_l, chroma, t_l, t_c, sigma = pavement_residual(base, valid, s)
    half = px(14, s, 2)  # a stall line's half width when the photo is an aerial of this width
    reach = px(18, s, 5)
    stats_out = dict(l_threshold=round(t_l, 2), chroma_threshold=round(t_c, 2), half_width_px=half, background_sigma=round(sigma, 1))
    if not measure:
        marks = ((d_l > t_l) | ((chroma > t_c) & (d_l > -t_l))) & valid
        broad = cv.morphologyEx(marks.astype(np.uint8), cv.MORPH_OPEN, ellipse(half)) > 0
        thin = marks & ~dilate(broad, half + 1)
    else:
        # Twice the colour cut: a camera smears a bright line's colour a few pixels onto the asphalt.
        marks = ((d_l > t_l) | ((chroma > 2 * t_c) & (d_l > -t_l))) & valid
        # The lot's own edge strip is curb or walk, not paint (lines do run on under vehicles).
        marks &= ~dilate(~lot, half + 1) | dilate(blocked, half + 1)
        if standing is not None:
            marks &= ~dilate(standing, half + 1)
        depth = cv.distanceTransform(marks.astype(np.uint8), cv.DIST_L2, 3)
        ridge = marks & (depth >= cv.dilate(depth, np.ones((3, 3), np.uint8)) - 1e-3)
        count, labels, stats, _ = cv.connectedComponentsWithStats(marks.astype(np.uint8), 8)
        long = np.maximum(stats[:, cv.CC_STAT_WIDTH], stats[:, cv.CC_STAT_HEIGHT]) >= reach
        long[0] = False
        on_lines = ridge & long[labels]
        rows, widths = np.nonzero(on_lines)[0], depth[on_lines]
        expected = np.full(lot.shape[0], float(np.median(widths)) if widths.size else half / 2, np.float32)
        fit = None
        if widths.size >= 200 and np.ptp(rows) >= 8 * reach:
            edges = np.quantile(rows, np.linspace(0, 1, 7))
            bands = [(rows >= lo) & (rows <= hi) for lo, hi in zip(edges[:-1], edges[1:])]
            points = [(float(rows[b].mean()), float(np.median(widths[b]))) for b in bands if b.sum() >= 30]
            if len(points) >= 3:
                slope, start = np.polyfit(*zip(*points), 1)
                at = np.clip(np.arange(lot.shape[0], dtype=np.float32), rows.min(), rows.max())
                expected = np.clip(start + slope * at, 1, None).astype(np.float32)
                fit = dict(half_width_far=round(float(expected[rows.min()]), 2), half_width_near=round(float(expected[rows.max()]), 2))
        limit = np.minimum(2 * expected + 1, half + .5)
        thick = marks & (depth > limit[:, None])
        thin = marks & ~dilate(thick, int(np.ceil(float(limit.max()))) + 1)
        stats_out.update(line_half_width=fit or round(float(expected[0]), 2))
        if wide:
            # Paint is all-or-nothing: a hatched area, a symbol or an arrow is as much paint as a stall
            # line. A wide mark is paint when its strokes are paint-wide and it lies flat on the pavement;
            # a wheel stop, a curb or a bollard base stands up and casts its own shadow, and stays.
            rim = max(2, int(round(2 * float(np.median(expected)) + 1)))
            # Around a removed vehicle its own shadow darkens the pavement: that is not a mark's shadow.
            around = valid & ~marks & (~shadowed if shadowed is not None else True)
            vivid = (chroma > 2 * t_c) | (d_l > 1.6 * t_l)
            flat, rows = flat_strokes(marks, depth, expected, d_l, t_l, around, rim, largest, vivid=vivid,
                                      fallback=valid & ~marks, chroma=chroma, t_c=t_c)
            thin |= flat
            # A compact cluster of marks that stands up is a coloured thing on the lot (a dumpster's
            # ribs, a planter, a cart corral's rails), not paint: long stripes are never tested.
            joined = cv.dilate(thin.astype(np.uint8), ellipse(rim)) > 0
            count, groups, sizes, _ = cv.connectedComponentsWithStats(joined.astype(np.uint8), 8)
            stood = []
            for index in range(1, count):
                gx, gy, gw, gh, _ = (int(v) for v in sizes[index])
                if max(gw, gh) > 12 * (2 * float(np.median(expected)) + 1):
                    continue
                pad = 2 * rim + 2
                l, tt, r, b = max(0, gx - pad), max(0, gy - pad), min(lot.shape[1], gx + gw + pad), min(lot.shape[0], gy + gh + pad)
                part = groups[tt:b, l:r] == index
                up, _ = raised(d_l[tt:b, l:r], t_l, part, 2 * rim, around[tt:b, l:r] & ~part)
                if up:
                    thin[tt:b, l:r] &= ~part
                    stood.append([gx, gy, gx + gw, gy + gh])
            stats_out.update(wide_marks=dict(accepted=sum(r['paint'] for r in rows), kept=sum(not r['paint'] for r in rows),
                                             undecided_wiped=[r['box'] for r in rows if r.get('undecided') and r['paint']],
                                             raised_kept=[r['box'] for r in rows if not r['paint'] and r['reason'].startswith('raised')],
                                             pixels=int(flat.sum()), rows=rows),
                             standing_clusters_kept=stood)
    count, labels, stats, _ = cv.connectedComponentsWithStats(thin.astype(np.uint8), 8)
    keep = np.zeros(count, bool)
    keep[1:] = (stats[1:, cv.CC_STAT_AREA] >= max(8, round(60 * s * s))) & \
               (np.maximum(stats[1:, cv.CC_STAT_WIDTH], stats[1:, cv.CC_STAT_HEIGHT]) >= reach)
    posts = 0
    if measure:
        # A straight thin mark standing upright in the picture that runs into the lot's edge or
        # behind an object is a post seen against the pavement, not a line lying on it.
        beyond = dilate(~lot | blocked, half + 2)
        for index in np.flatnonzero(keep):
            ys, xs = np.nonzero(labels == index)
            points = np.column_stack([xs, ys]).astype(np.float32)
            short, length = sorted(cv.minAreaRect(points)[1])
            if length < 4 * max(short, 1) or short > 2 * half + 3 or not beyond[ys, xs].any():
                continue
            vx, vy = cv.fitLine(points, cv.DIST_L2, 0, .01, .01).ravel()[:2]
            if np.degrees(np.arctan2(abs(vx), abs(vy))) <= 8:
                keep[index] = False
                posts += 1
        stats_out.update(upright_posts_dropped=posts)
    result = dilate(keep[labels], 1) & lot
    return result, dict(stats_out, pixels=int(result.sum()))


def line_ends(base: np.ndarray, lot: np.ndarray, paint: np.ndarray, blocked: np.ndarray, out: int, half: int) -> tuple[np.ndarray, int]:
    """Pieces of painted lines the lot outline cut off.

    A straight line that runs into the outline is followed past it, inside its own corridor, for as
    long as the pixels stay nearer to the line's colour than to the pavement beside it and stay as
    thin as the line. A run still going after ``out`` pixels is a surface of that colour (a walk, a
    painted curb), not a line end, and is left alone.
    """
    lab = cv.cvtColor(base, cv.COLOR_BGR2LAB).astype(np.float32)
    h, w = lot.shape
    strip = dilate(~lot, half + 3) & ~dilate(blocked, half + 1)
    open_ground = lot & ~blocked & ~dilate(paint, 2)
    rim = dilate(~lot, half + 1)     # the edge strip the paint rule leaves out, and everything past it
    found = np.zeros(lot.shape, bool)
    lines = 0
    count, labels, stats, _ = cv.connectedComponentsWithStats(paint.astype(np.uint8), 8)
    for index in range(1, count):
        x, y, bw, bh = stats[index, :4]
        ys, xs = np.nonzero(labels[y:y + bh, x:x + bw] == index)
        ys, xs = ys + y, xs + x
        if not strip[ys, xs].any():
            continue
        points = np.column_stack([xs, ys]).astype(np.float32)
        short, length = sorted(cv.minAreaRect(points)[1])
        if length < 4 * max(short, 1):
            continue
        vx, vy, px0, py0 = (float(v) for v in cv.fitLine(points, cv.DIST_L2, 0, .01, .01).ravel())
        along = (xs - px0) * vx + (ys - py0) * vy
        l, t, r, b = max(0, x - out), max(0, y - out), min(w, x + bw + out), min(h, y + bh + out)
        window = np.s_[t:b, l:r]
        gy, gx = np.mgrid[t:b, l:r]
        a = (gx - px0) * vx + (gy - py0) * vy
        across = np.abs((gy - py0) * vx - (gx - px0) * vy)
        ground = open_ground[window]
        if ground.sum() < 50:
            continue
        # The line's colour is read from its core (the half of its pixels furthest from the pavement's
        # colour; the rest is the blend at its rim). A pixel is the line's when it lies at least halfway
        # from the pavement's colour to the line's and no further off that axis than half their distance.
        floor = np.median(lab[window][ground], axis=0)
        apart = np.linalg.norm(lab[ys, xs] - floor, axis=1)
        axis = np.median(lab[ys, xs][apart >= np.median(apart)], axis=0) - floor
        gap = float(np.linalg.norm(axis))
        if gap < 1:
            continue
        offset = lab[window] - floor
        share = offset @ axis / (gap * gap)
        like = (share >= .5) & (np.linalg.norm(offset - share[..., None] * axis, axis=2) <= .5 * gap)
        width = short / 2 + 1.5
        depth = cv.distanceTransform(like.astype(np.uint8), cv.DIST_L2, 3)
        like &= ~dilate(depth > width, int(np.ceil(width)) + 1)       # as thin as the line: a wheel stop or a walk is not
        seed = labels[window] == index
        for end in (a < along.min(), a > along.max()):
            candidate = like & (across <= width) & end & ~blocked[window]
            joined, parts = cv.connectedComponents((candidate | seed).astype(np.uint8), 8)
            grown = candidate & np.isin(parts, np.unique(parts[seed]))
            if not grown.any():
                continue
            run = max(float(along.min() - a[grown].min()), float(a[grown].max() - along.max()))
            if run >= out - 1 or not (grown & rim[window]).any():      # only the end at the lot's edge
                continue
            found[window] |= grown
            lines += 1
    return dilate(found, 1) & ~blocked, lines


def object_outline(base: np.ndarray, box, standing: np.ndarray) -> np.ndarray:
    """Outline of an object listed with a box: the box itself, what GrabCut separates from the ground
    just around it, and any hole of the lot outline that lies mostly inside it."""
    h, w = base.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in box)
    pad = max(6, round(.2 * max(x1 - x0, y1 - y0)))
    rx0, ry0, rx1, ry1 = max(0, x0 - pad // 2), max(0, y0 - pad // 2), min(w, x1 + pad // 2), min(h, y1 + pad // 2)
    l, t, r, b = max(0, rx0 - 2 * pad), max(0, ry0 - 2 * pad), min(w, rx1 + 2 * pad), min(h, ry1 + 2 * pad)
    marks = np.zeros((b - t, r - l), np.uint8)
    try:
        cv.grabCut(np.ascontiguousarray(base[t:b, l:r]), marks, (rx0 - l, ry0 - t, rx1 - rx0, ry1 - ry0),
                   np.zeros((1, 65)), np.zeros((1, 65)), 5, cv.GC_INIT_WITH_RECT)
    except cv.error:
        marks[:] = 0
    cut = (marks == cv.GC_FGD) | (marks == cv.GC_PR_FGD)
    area = (rx1 - rx0) * (ry1 - ry0)
    if not .15 * area <= cut.sum() <= .97 * area:       # no clear object against its ground: the listed box itself
        cut[:] = False
        cut[y0 - t:y1 - t, x0 - l:x1 - l] = True
    count, labels, stats, _ = cv.connectedComponentsWithStats(cut.astype(np.uint8), 8)
    if count > 2:
        cut = labels == 1 + int(np.argmax(stats[1:, cv.CC_STAT_AREA]))
    listed = np.zeros_like(cut)
    listed[y0 - t:y1 - t, x0 - l:x1 - l] = True
    count, labels, stats, _ = cv.connectedComponentsWithStats(standing[t:b, l:r].astype(np.uint8), 8)
    for index in range(1, count):
        hole = labels == index
        if (hole & listed).sum() >= .5 * hole.sum():
            cut |= hole
    cut |= listed       # all or nothing: the listed box goes whole, and the outline adds what sticks out of it
    cut = cv.morphologyEx(cut.astype(np.uint8), cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    filled = np.zeros_like(cut)
    contours, _ = cv.findContours(cut, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    cv.drawContours(filled, contours, -1, 1, cv.FILLED)
    result = np.zeros((h, w), bool)
    result[t:b, l:r] = filled > 0
    return result


def temporary_objects(run: Run, base: np.ndarray, focus: np.ndarray, standing: np.ndarray, first_id: int) -> tuple[list[dict], dict]:
    """Donation bins, drop boxes and traffic cones, as detection rows (id, cls, box, polygon, parts).

    One vision session over full-size panels of the lot and what lies around it. The answer is
    kept with its receipt, so a rerun on the same photo asks nothing again.
    """
    if str(run.options.get('temporary_objects', '1')).strip().lower() in ('0', 'false', 'no', 'off'):
        return [], dict(searched=False, note='switched off (temporary_objects=0)')
    root = run.dir('masks') / 'temporary'
    work = root / 'call-1'
    work.mkdir(parents=True, exist_ok=True)
    source = image(run.source)
    images, tags = [], {}
    for index, box in enumerate(panels(base.shape[:2], focus, 6), 1):
        path = work / f'P{index}.jpg'
        sheet(source, base, box, f'P{index}', path)
        images.append(path)
        tags[f'P{index}'] = box
    if run.left('vision') < 1 and not (work / 'receipt.json').exists():
        return [], dict(searched=False, note='vision budget used: temporary objects not searched')
    kinds = ', '.join(TEMPORARY)
    prompt = ('A property photo is being prepared for retouching. Find every temporary object of these kinds that stands or '
              f'lies on the ground anywhere in the frames: {kinds}. A donation bin or drop box is a freestanding collection '
              'container (clothing, shoes, books); a traffic cone includes traffic barrels, standing or knocked over. Do not '
              'list vehicles, people, signs, poles, hydrants, bollards, utility or electrical boxes, mailboxes, dumpsters, '
              'wheel stops, curbs or anything fixed to the ground or to a building. '
              f'Each attached sheet is one frame with an ID ({", ".join(tags)}); both panels show the same frame at full size '
              '(left as photographed, right in daylight). Cyan ticks on the RIGHT panel give pixel coordinates measured from '
              'that panel\'s top-left corner. Look closely at every part of every frame. Do not use tools. Reply with JSON '
              'only: {"objects":[{"pair":"P1","box":[x0,y0,x1,y1],"type":"one of the kinds above","what":"what it is, a few '
              'words"}]}. Boxes are tight around the whole object, in RIGHT-panel pixels. An empty list means there is none.')
    wanted = dict(vision_limit=run.limits['vision'], reasoning_effort='medium', vision_timeout=300)
    accepted = signature(Codex.__init__).parameters
    answer, receipt = Codex(root, **{k: v for k, v in wanted.items() if k in accepted}).vision(work, images, prompt)
    if not isinstance(answer, dict):
        return [], dict(searched=False, note=f"no answer from the vision session ({receipt.get('error') or receipt.get('exit')})")
    listed = []
    for row in answer.get('objects') or []:
        try:
            x, y, r, b = tags[row['pair']]
            bx = [int(round(float(v))) for v in row['box']][:4]
            width, height = r - x, b - y
            if min(bx[0], bx[2]) >= width:           # measured on the whole sheet, not the right panel
                bx[0], bx[2] = bx[0] - width - 8, bx[2] - width - 8
            x0, x1 = sorted((min(max(bx[0], 0), width), min(max(bx[2], 0), width)))
            y0, y1 = sorted((min(max(bx[1], 0), height), min(max(bx[3], 0), height)))
            kind = next((k for k in TEMPORARY if k in str(row.get('type', '')).lower()), None)
            if kind and x1 - x0 >= 3 and y1 - y0 >= 3:
                listed.append(dict(cls=kind, what=str(row.get('what', ''))[:120], listed_box=[x0 + x, y0 + y, x1 + x, y1 + y]))
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    rows = outline_objects(base, standing, first_id, listed)
    dump(run.dir('masks') / 'objects.json', dict(detections=rows))
    return rows, dict(searched=True, panels=len(images), listed=len(listed), outlined=len(rows), kinds=list(TEMPORARY))


def outline_objects(base, standing, first_id, listed):
    rows, taken = [], np.zeros(base.shape[:2], bool)
    for found in listed:
        body = object_outline(base, found['listed_box'], standing) & ~taken     # the same object seen in two panels is one object
        if body.sum() < 12:
            continue
        taken |= body
        contours, _ = cv.findContours(body.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        contours = sorted((q.reshape(-1, 2) for q in contours if len(q) >= 3), key=lambda q: -cv.contourArea(q))
        if not contours:
            continue
        ys, xs = np.nonzero(body)
        rows.append(dict(found, id=first_id + len(rows), conf=1.0, box=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                         polygon=contours[0].tolist(), parts=[q.tolist() for q in contours[1:] if cv.contourArea(q) >= 12]))
    return rows


def scene_plan(run: Run, shape: tuple[int, int]) -> dict:
    from pipeline.v3 import scene

    replay = run.reuse.get('scene_plan')
    if replay:
        judge = load(replay)
    else:
        root = run.dir('masks') / 'scene'
        scene.run(run.photo, root / 'A', allow_launch=run.left('vision') > 0)
        judge = scene.run(run.photo, root / 'B', daylight=run.base, previous=root / 'A/judge.json',
                          allow_launch=run.left('vision') > 0)
    h, w = shape
    if (judge['pass'] != 'B' or judge['size'] != [w, h] or judge['source_sha256'] != scene.sha(run.photo)
            or judge['target_sha256'] != scene.sha(run.base)):
        raise StageError('scene plan must be pass B for these exact source/daylight frames')
    original = judge['findings']
    prior = {i for row in original for i in row['previous_ids']}
    checked = scene.validate(original, (w, h), 'B', prior)
    return dict(judge, findings=scene.removal_routes(checked))


def bind_scene(judge, rows, base, standing, street):
    """Bind standing detections one-to-one; unmatched people/vehicles never get box cuts."""
    def affinity(a, b):
        x, y, r, t = a
        l, u, s, v = b
        overlap = max(0, min(r, s) - max(x, l)) * max(0, min(t, v) - max(y, u))
        return overlap / ((r-x)*(t-y) + (s-l)*(v-u) - overlap)

    bindings, listed, held = {}, [], []
    surface = np.zeros(base.shape[:2], bool)
    protect = np.zeros_like(surface)
    removes = [r for r in judge['findings'] if r['outcome'] == 'remove']
    for row in judge['findings']:
        x, y, r, b = row['box']
        # Broad condition/presentation rows are not pixel masks: they can include
        # separately approved targets. Localized keeps and uncertain areas are protected.
        if ((row['outcome'] in ('flag', 'leave', 'improve') and row['level'] == 'item' and row['shape'] != 'vehicle')
                or (row['outcome'] == 'flag' and row['level'] == 'area')):
            protect[y:b, x:r] = True
    edges = []
    for row in removes:
        x, y, r, b = row['box']
        if row['shape'] in ('person', 'vehicle'):
            for det in rows:
                if (det['cls'] in PEOPLE) == (row['shape'] == 'person'):
                    score = affinity(row['box'], det['box'])
                    if score >= .20:
                        edges.append((score, row['id'], det['id'], row))
        elif row['shape'] == 'surface':
            # Street segmentation independently limits any broad road surface box.
            selected = street[y:b, x:r] & ~protect[y:b, x:r]
            if selected.any():
                surface[y:b, x:r] |= selected
            else:
                held.append(dict(finding=row['id'], reason='no unprotected street pixels in box'))
        elif protect[y:b, x:r].mean() > .50:
            held.append(dict(finding=row['id'], reason='removal overlaps a protected finding'))
        else:
            listed.append(dict(cls=row['kind'], what=row['what'], listed_box=row['box'], judge_id=row['id']))
    used = set()
    for _, key, det, row in sorted(edges, key=lambda item: (-item[0], item[1], item[2])):
        if key not in used and det not in bindings:
            bindings[det] = row
            used.add(key)
    # Protect matched boundary keeps by their silhouettes, not broad boxes.
    # Unmatched boundary findings still get box protection.
    for row in judge['findings']:
        if row['shape'] == 'vehicle' and row['outcome'] in ('flag', 'leave'):
            choices = [(affinity(row['box'], d['box']), d['id']) for d in rows
                       if d['cls'] not in PEOPLE and d['id'] not in bindings]
            score, det = max(choices, default=(0, None))
            if score >= .20:
                bindings[det] = row
            else:
                x, y, r, b = row['box']
                protect[y:b, x:r] = True
    for row in removes:
        if row['shape'] in ('person', 'vehicle') and row['id'] not in used:
            held.append(dict(finding=row['id'], reason='no matching detector outline'))
    found = outline_objects(base, standing, 1 + max((r['id'] for r in rows), default=0), listed)
    lookup = {r['id']: r for r in removes}
    bindings.update({r['id']: lookup[r['judge_id']] for r in found})
    held.extend(dict(finding=r['judge_id'], reason='no usable object outline') for r in listed
                if r['judge_id'] not in {f['judge_id'] for f in found})
    return found, bindings, surface, protect, held


def foot_shadow(rgb: np.ndarray, body: np.ndarray, allowed: np.ndarray, lot: np.ndarray, reach: int,
                bridge: np.ndarray | None = None, whole: int = 0, streak: int = 0) -> np.ndarray:
    """A small object's shadow, read from darkness: ground plainly darker than its own surface
    (the lot and what lies off it are levelled apart), touching the object's lowest quarter, no
    further from it than ``reach``. The cut is 3.5 times that surface's own robust spread.
    ``bridge`` (painted lines) does not count as shadow but does not cut one in two either.
    ``whole`` (a distance) starts from everything that close to the body instead of from its foot:
    what a person holds (a cane, a bag) is dark against the ground too, and hangs beside them.
    ``streak`` (a width, the person's own) adds thin dark streaks: ground darker than every broad
    surface it touches, by 3.5 times the spread of that measure on the ground. A person's shadow at
    a low sun is such a streak, twice as long as they are tall, and it can run along the line where
    two surfaces meet (asphalt and sidewalk), where levelling each surface apart reads nothing. With
    ``streak`` the result may lie up to twice ``reach`` away."""
    level = cv.GaussianBlur(cv.cvtColor(rgb, cv.COLOR_BGR2LAB)[..., 0], (3, 3), 0).astype(np.float32)    # a median would erase a cane
    ground = allowed & ~dilate(body, 2)
    dark = np.zeros(body.shape, bool)
    sigma = max(3.0, reach / 2)
    for surface in (ground & lot, ground & ~lot):
        if surface.sum() < 50:
            continue
        ok = surface.astype(np.float32)
        residual = level - cv.GaussianBlur(level * ok, (0, 0), sigma) / np.maximum(cv.GaussianBlur(ok, (0, 0), sigma), .001)
        values = residual[surface]
        spread = 1.4826 * float(np.median(np.abs(values - np.median(values))))
        dark |= surface & (residual < -max(7.0, 3.5 * spread))
    if streak and ground.sum() >= 50:
        size = max(5, int(streak)) | 1
        hat = cv.morphologyEx(level, cv.MORPH_BLACKHAT, cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size)))
        values = hat[ground]
        centre = float(np.median(values))
        dark |= ground & (hat > max(7.0, centre + 3.5 * 1.4826 * float(np.median(np.abs(values - centre)))))
        reach = 2 * reach
    rows = np.flatnonzero(body.any(axis=1))
    if not rows.size:
        return dark & False
    foot = body.copy()
    foot[:rows[0] + (rows[-1] - rows[0]) * 3 // 4] = False
    foot = dilate(body, max(3, whole)) if whole else dilate(foot, 3)          # the ground starts two pixels off the body
    joined = dark | foot if bridge is None else dark | foot | bridge
    count, labels = cv.connectedComponents(joined.astype(np.uint8), 8)
    touching = np.isin(labels, np.unique(labels[foot]))
    return dark & touching & dilate(foot, reach)


def shadow_at(tool, rgb: np.ndarray, body: np.ndarray, allowed: np.ndarray, k: float):
    """The shadow tool on a window shown at its reference scale.

    Its shape rules are pixel counts of a 5280-wide photo (a dark strip under 10 px across and six
    times as long is a line, not a shadow), which throws out a car's contact shadow on a smaller photo.
    """
    if abs(k - 1) < .05:
        return tool(rgb, body, allowed)
    h, w = body.shape
    size = (max(1, round(w * k)), max(1, round(h * k)))
    up = lambda a: cv.resize(a.astype(np.uint8), size, interpolation=cv.INTER_NEAREST)
    shadow, angle = tool(cv.resize(rgb, size, interpolation=cv.INTER_CUBIC), up(body), up(allowed) > 0)
    return (cv.resize(shadow.astype(np.float32), (w, h), interpolation=cv.INTER_AREA) >= .5).astype(np.uint8), angle


def _shadow_tool():
    folder = str(REPO / 'pipeline/v3/lane1')
    sys.path.insert(0, folder)
    try:
        return importlib.import_module('round2').shadow_mask
    finally:
        sys.path.remove(folder)


def masks(run: Run) -> dict:
    folder = run.dir('masks')
    base = image(run.base)
    h, w = shape = base.shape[:2]
    s = run.s
    lot_path, colormap = lot_files(run)
    classes = class_maps(colormap, shape)
    grass = classes == CLASSES.index('grass')
    outline = mask(lot_path)
    if outline.shape != shape:
        raise StageError('lot outline is not in the photo frame')
    rows = load(folder / 'detections.json')['detections']
    grow = px(4, s, 3)
    every = np.zeros(shape, np.uint8)
    for row in rows:
        cv.fillPoly(every, outlines(row), 1)
    raw_outline = outline
    outline, classes, dropped = settle_lot(outline, classes, every > 0, grow)
    # The lot's footprint. Where a pole, a box or a person stands on the pavement the outline tool
    # cuts a hole or a notch; those up to a vehicle's short side and a half across are closed,
    # unless the colour map names another surface there (walk, grass, street, building).
    sides = [min(r['box'][2] - r['box'][0], r['box'][3] - r['box'][1]) for r in rows if r['cls'] not in PEOPLE]
    reach = round(.75 * float(np.median(sides))) if sides else px(60, s, 8)
    unnamed = np.isin(classes, [CLASSES.index('lot'), CLASSES.index('other')])
    closed = cv.morphologyEx(np.pad(outline, reach).astype(np.uint8), cv.MORPH_CLOSE, ellipse(reach))[reach:-reach, reach:-reach] > 0
    footprint = outline | (closed & unnamed)
    # Specks left inside (a pixel or two of a pole the colour map named something else) are closed too.
    count, labels, stats, _ = cv.connectedComponentsWithStats((~footprint).astype(np.uint8), 4)
    speck = stats[:, cv.CC_STAT_AREA] <= reach * reach / 4
    speck[0] = False
    footprint |= speck[labels] & closed
    lot = outline & ~grass
    temporary_stats = dict(searched=False, note='legacy thresholds: detector classes only')
    street = classes == CLASSES.index('street')
    judge_on = str(run.options.get('judge', '1')) != '0'
    bindings = {}
    if judge_on:
        judge = scene_plan(run, shape)
        found, bindings, surface, protect, held = bind_scene(judge, rows, base, footprint & ~outline, street)
        rows = rows + found
        write_mask(folder / 'scene_surface.png', surface)
        write_mask(folder / 'scene_protect.png', protect)
        dump(folder / 'scene_plan.json', dict(judge, held=held))
        dump(folder / 'objects.json', dict(detections=found))
        temporary_stats = dict(judge=True, bound=len(bindings), surface_px=int(surface.sum()), held=held)
    elif run.relative:
        found, temporary_stats = temporary_objects(run, base, dilate(footprint, 2 * reach), footprint & ~outline,
                                                   1 + max((r['id'] for r in rows), default=0))
        rows = rows + found
    walk = classes == CLASSES.index('concrete')
    ground_level = lot | walk
    to_ground = cv.distanceTransform((~ground_level).astype(np.uint8), cv.DIST_L2, 5)
    to_lot = cv.distanceTransform((~lot).astype(np.uint8), cv.DIST_L2, 5)
    shadow_mask = _shadow_tool()

    items = []
    owner = np.zeros(shape, np.int32)       # one id per pixel: the only per-object mask kept in memory
    for row in sorted(rows, key=lambda r: -r['conf']):
        x0, y0, x1, y1 = row['box']
        pieces = outlines(row)
        poly = np.concatenate(pieces)
        l, t = max(0, min(x0, int(poly[:, 0].min()))), max(0, min(y0, int(poly[:, 1].min())))
        r, b = min(w, max(x1, int(poly[:, 0].max())) + 1), min(h, max(y1, int(poly[:, 1].max())) + 1)
        if r <= l or b <= t:
            continue
        window = np.s_[t:b, l:r]                 # everything below works inside the object's own window
        body = np.zeros((b - t, r - l), np.uint8)
        cv.fillPoly(body, [p - (l, t) for p in pieces], 1)
        body = (body > 0) & (owner[window] == 0)
        if not body.any():
            continue
        foot = body.copy()
        foot[:max(0, y0 + (y1 - y0) * 3 // 4 - t)] = False  # the quarter nearest the ground
        foot_on = float(lot[window][foot].mean()) if foot.any() else 0.0
        body_on = float(lot[window][body].mean())
        gx, gy = min(w - 1, (x0 + x1) // 2), min(h - 1, max(0, y1 - 2))
        ground = (CLASSES[int(np.bincount(classes[window][foot], minlength=7).argmax())] if foot.any()
                  else CLASSES[int(classes[gy, gx])])
        on_lot = foot_on >= .5 or body_on >= .4
        kind = 'person' if row['cls'] in PEOPLE and 'judge_id' not in row else 'object' if 'judge_id' in row or row['cls'] in TEMPORARY else 'vehicle'
        # Off the pavement is not off the property: a storefront walk lies behind the lot, a public
        # sidewalk in front of it. The object counts as on the property when it stands at ground
        # level and the lot lies between it and the street.
        height = max(1, y1 - y0)
        grounded = float(to_ground[gy, gx]) <= max(px(6, s, 3), .25 * height)
        share = None
        if not on_lot and grounded and ground not in ('street', 'other property'):
            share = toward_street((gx, gy), street, lot)
            if share is None:      # no street in the frame: next to the lot is enough
                share = 1.0 if float(to_lot[gy, gx]) <= height else 0.0
        behind_lot = share is not None and share >= .25
        roof = not on_lot and not grounded and ground == 'building'   # roof equipment and wall signs read as vehicles
        # People and the listed temporary things go wherever they stand; a picture of a person on a wall does not stand.
        everywhere = kind != 'vehicle' and run.relative and not roof
        # Vehicles on the public road go too (Berj's rule: on the lot and on the public road). They are not
        # cleared with the lot: the clear leaves them whole and zone 2's road route removes each one. A
        # vehicle parked on a neighbouring property stays.
        on_road = (kind == 'vehicle' and not on_lot and not behind_lot and not roof and ground == 'street'
                   and not run.flag('keep_road_vehicles'))
        remove = on_lot or behind_lot or everywhere or on_road
        item = dict(id=row['id'], cls=row['cls'], kind=kind, conf=round(row['conf'], 3), box=row['box'],
                    body_px=int(body.sum()), foot_on_lot=round(foot_on, 3), body_on_lot=round(body_on, 3), ground=ground,
                    at_ground_level=bool(grounded), lot_share_toward_street=None if share is None else round(share, 3),
                    decision='remove' if remove else 'keep',
                    reason=(f"{row['cls']}: temporary, removed wherever it stands" if kind == 'object' and remove else
                            f'{kind} on the property pavement' if on_lot else
                            f'{kind} on the property beside the lot (stands on {ground}; the lot lies between it and the street)' if behind_lot else
                            f'person off the lot (stands on {ground}): people are removed everywhere in the frame' if everywhere else
                            'vehicle on the public road: removed through the zone-2 road route' if on_road else
                            'detection sits on a building, not on pavement; left alone' if roof else
                            f'{kind} off the lot (stands on {ground}); left alone by default'),
                     berj_call=not remove and not roof)
        if on_road:
            item['route'] = 'road'
        if judge_on:
            planned = bindings.get(row['id'])
            automatic = not planned and ((kind == 'vehicle' and (on_lot or behind_lot)) or (kind == 'person' and not roof))
            approved = planned['outcome'] == 'remove' if planned else automatic
            item.update(decision='remove' if approved else 'keep', judge_id=planned['id'] if planned else None,
                        route=planned.get('route', 'clear') if planned else 'spot' if automatic else None,
                        reason=planned['reason'] if planned else 'not matched to a removal in the scene plan',
                         berj_call=bool(planned and planned['outcome'] == 'flag'))
            if automatic:
                item['reason'] = 'Detector and property geometry support whole-object removal' if kind == 'vehicle' else 'Real people are removal targets throughout the frame'
        owner[window][body] = row['id']
        items.append(item)

    removed = [i for i in items if i['decision'] == 'remove']
    road_items = [i for i in removed if i.get('route') == 'road']
    bodies = np.isin(owner, [i['id'] for i in removed])
    road_bodies = np.isin(owner, [i['id'] for i in road_items])
    kept_bodies = (owner > 0) & ~bodies
    envelope = np.zeros(shape, bool)
    road = np.zeros(shape, bool)        # road vehicles with their shadows: zone 2's targets, left whole by the clear
    shadows = np.zeros(shape, bool)
    shadow_owner = np.zeros(shape, np.uint16)       # which removed thing each shadow pixel belongs to (the first that claims it)
    legacy_paint = run.flag('legacy_paint') or not run.relative
    vehicle_areas = [i['body_px'] for i in removed if i['kind'] == 'vehicle' and i.get('route') != 'road']
    largest = float(np.median(vehicle_areas)) if vehicle_areas else float(px(60, s, 8) ** 2)
    if legacy_paint:
        blocked_paint = dilate(owner > 0, grow)
        hole_stats = dict(note='legacy_paint: outline holes not read')
    else:
        # Paint beside or under a removed vehicle is still paint: only the bodies themselves, and what
        # stays (kept and road vehicles, with a margin), are not measured.
        blocked_paint = bodies | dilate(kept_bodies | road_bodies, grow)
        # Where a removed vehicle's own shadow can lie (half its short side around it), darkness beside
        # a mark says nothing about the mark standing up.
        shorts = [min(i['box'][2] - i['box'][0], i['box'][3] - i['box'][1]) for i in removed if i['kind'] == 'vehicle']
        shadowed = dilate(bodies, max(grow, round(.5 * float(np.median(shorts))))) if shorts else None
        # Paint the outline cut out (the colour map named it another surface) is lot surface and paint.
        # Lines the outline cut out are not seen by the first measure of their width, so it reads them
        # thinner than they are: once the holes join the lot the width is measured again, and the holes
        # are read once more with it when it is plainly wider.
        def line_width(surface):
            _, measured = paint_mask(base, surface, blocked_paint, s, measure=True, standing=footprint & ~outline)
            value = measured.get('line_half_width', 1.0)
            return max(value.values()) if isinstance(value, dict) else float(value)

        line = line_width(lot)
        holes, hole_paint, hole_stats = painted_holes(base, outline, lot, classes, blocked_paint, s, line, largest, reach,
                                                      shadowed=shadowed)
        again = line_width(lot | holes) if holes.any() else line
        if again > 1.15 * line:
            holes, hole_paint, hole_stats = painted_holes(base, outline, lot, classes, blocked_paint, s, again, largest, reach,
                                                          shadowed=shadowed)
        hole_stats.update(line_half_width_first=round(line, 2), line_half_width_again=round(again, 2))
        lot = lot | holes
    paint, paint_stats = paint_mask(base, lot, blocked_paint, s, measure=run.relative,
                                    standing=footprint & ~(outline if legacy_paint else lot), wide=not legacy_paint, largest=largest,
                                    shadowed=None if legacy_paint else shadowed)
    if not legacy_paint:
        paint |= hole_paint & lot
        paint_stats.update(outline_holes=hole_stats, pixels=int(paint.sum()))
    if run.relative:    # a line the outline cut through is one line: the piece past the lot's edge goes with it
        ends, followed = line_ends(base, lot, paint, blocked_paint | dilate(footprint & ~outline, grow), reach, px(14, s, 2))
        ends &= ~paint
        paint |= ends
        paint_stats.update(line_ends_followed=followed, line_end_pixels=int(ends.sum()), line_end_pixels_past_outline=int((ends & ~lot).sum()))
    # Whatever is plainly lighter than its own pavement (faded paint, litter, glare) is never
    # pavement condition: cracks, joints and stains are darker. The condition stage leaves it out.
    lighter = np.zeros(shape, bool)
    open_lot = lot & ~blocked_paint
    if run.relative and open_lot.sum() >= 500:
        d_l, _, t_l, _, _ = pavement_residual(base, open_lot, s)
        lighter = dilate((d_l > .5 * t_l) & open_lot, 1)
    for item in removed:
        x0, y0, x1, y1 = item['box']
        mx, my = max(px(20, s, 8), round((x1 - x0) * .65)), max(px(20, s, 8), round((y1 - y0) * .65))
        small = run.relative and item['kind'] != 'vehicle'      # a person, a bin, a cone
        if small:           # a standing thing's shadow is about as long as it is tall; a person's at a low sun, twice that
            mx = my = max(mx, my, (2 if item['kind'] == 'person' else 1) * (y1 - y0))
        l, t, r, b = max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)
        sub = np.s_[t:b, l:r]
        own_box = np.s_[max(0, y0):y1 + 1, max(0, x0):x1 + 1]
        inside = owner[own_box] == item['id']
        outside_lot = int((inside & ~lot[own_box]).sum())
        local = (owner[sub] == item['id']).astype(np.uint8)
        # A shadow falls on the ground the object stands on: the lot, or for what stands beside or off
        # it (a person on a walk or the public sidewalk, a drop box) any ground that is not a building.
        on_property = item['foot_on_lot'] >= .5 or item['body_on_lot'] >= .4
        floor = lot[sub] if on_property and item.get('route') not in ('spot', 'road') else classes[sub] != CLASSES.index('building')
        allowed = floor & ((owner[sub] == 0) | (owner[sub] == item['id']))
        shadow, angle = shadow_at(shadow_mask, base[sub], local, allowed & ~paint[sub], min(1 / s, 4.0) if run.relative else 1.0)
        # What a person carries (a cane, a bag) goes with them: their rim is half their width.
        rim = max(grow, round(.5 * (x1 - x0))) if run.relative and item['kind'] == 'person' else grow
        if small:           # the shadow tool is tuned on vehicles; a small object's shadow is read from darkness too
            shadow = ((shadow > 0) | foot_shadow(base[sub], local > 0, allowed & ~paint[sub], lot[sub], max(y1 - y0, x1 - x0),
                                                  dilate(paint[sub], 1) & allowed, rim if item['kind'] == 'person' else 0,
                                                  min(x1 - x0, y1 - y0) if item['kind'] == 'person' else 0)).astype(np.uint8)
        if item.get('route') == 'road' and run.relative:
            # Zone 2 must take a road vehicle's whole shadow: the shadow tool stops short where it lies
            # under the cab or past the wheels, so dark ground touching its lowest quarter, no further
            # than a quarter of its length, joins it. The colour map names the ground under a large
            # vehicle anything at all, so only buildings and grass are left out.
            street = allowed & ~paint[sub] & (classes[sub] != CLASSES.index('grass'))
            shadow = ((shadow > 0) | foot_shadow(base[sub], local > 0, street, lot[sub],
                                                  max(3, round(.25 * max(x1 - x0, y1 - y0))))).astype(np.uint8)
        grown = cv.dilate(local, ellipse(rim)) > 0
        own = grown | (shadow > 0)
        if item.get('route') == 'road':     # zone 2 removes it whole; the lot clear leaves it alone
            road[sub] |= own & ~kept_bodies[sub]
        else:
            envelope[sub] |= own & ~kept_bodies[sub]
            shadows[sub] |= (shadow > 0) & ~grown
        claimed = shadow_owner[sub]
        claimed[(shadow > 0) & ~grown & (claimed == 0)] = item['id']
        item.update(shadow_px=int(((shadow > 0) & ~grown).sum()), shadow_direction_deg=angle, grow_px=rim,
                    crosses_lot_edge=bool(outside_lot > .03 * item['body_px']),
                    outside_lot_fraction=round(outside_lot / max(item['body_px'], 1), 3))
    envelope &= ~kept_bodies

    # A fixture is at least a quarter of a parked vehicle's short side across; smaller finds are litter.
    short = [min(i['box'][2] - i['box'][0], i['box'][3] - i['box'][1]) for i in removed
             if i['kind'] == 'vehicle' and i.get('route') != 'road']
    if run.relative:
        features, feature_stats = ground_features(base, lot, envelope, paint, s, .25 * float(np.median(short)) if short else 0.0)
    else:
        features, feature_stats = proposals(base, lot, envelope, paint, np.zeros(shape, bool)), dict(shown_at=1.0)
    for index, row in enumerate(features, 1):
        row['id'] = f'F{index:03}'

    for name, value in (('lot', lot), ('outline', outline), ('outline_tool', raw_outline), ('footprint', footprint), ('grass', grass), ('body', bodies), ('shadow', shadows),
                        ('envelope', envelope), ('kept_objects', kept_bodies), ('paint', paint), ('lighter', lighter),
                        ('road', road), ('concrete', classes == 1), ('building', classes == 2), ('street', classes == 3),
                        ('water', np.zeros(shape, bool))):
        write_mask(folder / f'{name}.png', value)
    cv.imwrite(str(folder / 'shadow_owner.png'), shadow_owner)
    # Both routes repair whole objects after the clear (spotfix), from each object's own pixels.
    if owner.max() > 65535:
        raise StageError('Too many native instance IDs for the spot repair owner map')
    write(folder / 'body_owner.png', owner.astype(np.uint16))
    dump(folder / 'items.json', items)
    dump(folder / 'features.json', features)
    dump(folder / 'masks.json', dict(grow_px=grow, paint=paint_stats, lot_px=int(lot.sum()), envelope_px=int(envelope.sum()),
                                     removed=len(removed), kept=len(items) - len(removed), features=len(features),
                                     road_vehicles=[i['id'] for i in road_items], road_px=int(road.sum()),
                                     paint_rule='legacy' if legacy_paint else 'all-or-nothing',
                                     vehicle_islands_dropped=dropped, feature_search=feature_stats, temporary_objects=temporary_stats,
                                     footprint=dict(close_px=reach, added_px=int((footprint & ~outline).sum())),
                                     outline=str(lot_path), colormap=str(colormap)))
    # The overlay shows what is removed: each body with its grown rim, then its shadow.
    overlay(base, lot, envelope & ~shadows, shadows, kept_bodies, paint, items, features, folder / 'overlay.png')
    return dict(items=len(items), remove=len(removed), keep=len(items) - len(removed), islands_dropped=len(dropped), road=len(road_items),
                berj_calls=[i['id'] for i in items if i['berj_call']], paint_px=int(paint.sum()), features=len(features))


def overlay(base, lot, bodies, shadows, kept, paint, items, features, path: Path) -> None:
    """Full-size review overlay: nothing here is a deliverable."""
    view = base.copy()
    for value, colour in ((bodies, (60, 40, 255)), (shadows, (255, 120, 30)), (kept, (40, 220, 60)), (paint, (0, 230, 255))):
        view[value] = (view[value] * .45 + np.asarray(colour) * .55).astype(np.uint8)
    edge = lot & ~(cv.erode(lot.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    view[dilate(edge, 1)] = (255, 255, 0)
    canvas = Image.fromarray(view[:, :, ::-1])
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('DejaVuSans.ttf', max(11, round(base.shape[1] / 150)))
    for item in items:
        x0, y0, x1, y1 = item['box']
        colour = '#ff4060' if item['decision'] == 'remove' else '#40ff70'
        draw.rectangle((x0, y0, x1, y1), outline=colour, width=1)
        draw.text((x0 + 2, max(0, y0 - font.size - 2)), f"{item['id']} {item['cls']} {item['decision']}", font=font,
                  fill=colour, stroke_width=2, stroke_fill='black')
    for row in features:
        x0, y0, x1, y1 = row['box']
        draw.rectangle((x0 - 2, y0 - 2, x1 + 2, y1 + 2), outline='#ffffff', width=1)
        draw.text((x1 + 3, y0), row['id'], font=font, fill='white', stroke_width=2, stroke_fill='black')
    canvas.save(path, compress_level=3)
