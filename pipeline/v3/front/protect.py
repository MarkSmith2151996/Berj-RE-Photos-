"""Permanent things through every stage, and every stage proves it helped (RE-089).

Two switches, both on by default. ``--option protect_fixtures=0`` and ``--option stage_gate=0`` turn
them off; with both off every stage writes what it wrote before, byte for byte.

**The protected-things map** (``build``, written as ``04-clear/protected.png``). Everything that stands
up, or is a fixed edge of the ground, and is not on the removal list:

- *standing lines*: dark, thin, near-vertical runs at least a pole's standing length (poles, posts,
  sign posts), read in the daylight photo, each reaching clear of every removed object's shadow reach;
- *attachments*: pieces joined to such a line that plainly differ from the pavement around them (lamp
  heads, sign plates, bases), no bigger than a vehicle;
- *ground edges*: the colour map's concrete and grass, and the holes of the lot outline (painted curbs
  included), kept to the lot's edge band and to islands the lot surrounds (curbs, islands, walkway
  edges);
- *fixtures the pipeline already has*: the clear's keep (the source-visible fixtures it kept from its
  fixture list) and the masks stage's covers and drains.

A thing that passes through or over a removed object's outline (a pole in front of a car, lamp heads
above one) is protected inside the outline only where the cleared plate shows the same pixels as the
photo, within two pixels (a standing line only needs the plate to show a thin dark line there): the
photo there is otherwise the car, and the clear can invent things (an island running on under a car)
that must never become protected. Each protected pixel has one source: the daylight photo where
nothing was removed, otherwise the cleared plate; ground edges (kept only where the plate agrees with
the photo) always come from the plate (``04-clear/protected_source.png``: 1 photo, 2 plate). Raw photo
pixels are never pasted back where something was removed.

**Rule 1** (``protect_fixtures``): protected pixels never count toward a removed object's leftover,
spotfix pastes them back from their source (they are its fixture mask) and never greys them for a
retry, and the condition stage stacks them last, above the spot repairs.

**Rule 2** (``stage_gate``): after each editing stage (clear, spotfix, condition, zone 2, trash) its
change is split into areas: one per group of touching target zones (a removal target and its margin),
and one per protected thing outside them. An area's change is thrown out, the previous stage's pixels
kept there, when it damages protected pixels beyond the tolerance, or when it does not reduce the
target it was aimed at, or when it makes a removed object show more. A change that removed an object
is never undone for a protected thing it touched: only the protected thing's own pixels go back, and
only where the previous stage still showed it intact. Every thrown-out area goes into the ledger.

Every setting below is the same on every photo; pixel sizes are presets at 5280 wide carried to the
photo's width with ``px``.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2 as cv
import numpy as np

from pipeline.v3.cleanslate.concrete import dilate

from .common import Run, dump, image, load, mask, px, write, write_mask

PROTECT, GATE = 'protect_fixtures', 'stage_gate'

# ---- protected map ---------------------------------------------------------------------------------
LINE_HALF = 10          # px @5280: half the widest pole or post the line reader takes (thinner than a car's side)
LINE_LENGTH = 48        # px @5280: shortest near-vertical run that is a standing thing
LINE_TILTS = (-14, -7, 0, 7, 14)   # degrees from vertical a standing line may lean (perspective)
HAT_CUT = 5.0           # robust spreads above the pavement's own hat level
HAT_FLOOR = 8.0         # never below this lightness step
ATTACH_DE = 18.0        # an attachment pixel differs from the pavement around it by more than this (LAB)
PAVE_SIGMA = 60         # px @5280: the pavement-around level is the open pavement smoothed this wide
AGREE_DE = 14.0         # inside a removed outline the plate shows the same thing as the photo (within two pixels)
CONFIRM = .5            # a photo line inside a removed outline needs the plate's thin-dark response at half the cut
EDGE_BAND = 8           # px @5280: the curb or walkway edge band kept on the ground side of the lot outline
NEAR = 24               # px @5280: the map only covers what a stage can reach
PAINT_GROW = 2          # px: the paint mask grown this much when a ground piece is read for paint
PAINT_SHARE = .5        # a ground piece with at least this share on paint...
PAINT_WIDTH = 20        # px @5280: ...and less than SOLID_SHARE of it surviving an opening this wide...
SOLID_SHARE = .5        # ...is lot paint (thin strokes), not ground
# ---- stage gate ------------------------------------------------------------------------------------
DAMAGE_DE = 14.0        # a protected pixel is damaged when nothing within one pixel is this close to its source
DAMAGE_SHARE = .05      # ...and an area damages a thing when more than this share of its protected pixels...
DAMAGE_MIN = 40         # ...and more than this many pixels @5280 (scaled by area) were damaged by this stage
REDUCE = .10            # an aimed area has to take away at least this share of what showed of its target
WORSE = .10             # no area may show more of a removed object than this share more...
VIS_MIN = 40            # ...or this many pixels @5280 (scaled by area); also the least that counts as "showing"
LIKE_DE = 10.0          # an object pixel still shows when it is this close to the photo's own pixel
ZONE = 21               # px: a target's zone is its footprint grown by this (spotfix's own envelope margin)


def on(options, name: str) -> bool:
    """A switch that is on unless given as 0, false, no or off."""
    options = getattr(options, 'options', options) or {}
    return str(options.get(name, '1')).strip().lower() not in ('0', 'false', 'no', 'off')


def area_px(n: float, s: float) -> int:
    """A pixel count tuned at 5280 wide, carried to this photo's area."""
    return max(4, round(n * s * s))


def _odd(n: int) -> int:
    return int(n) | 1


def lab(picture: np.ndarray) -> np.ndarray:
    return cv.cvtColor(picture, cv.COLOR_BGR2LAB).astype(np.float32)


def robust_cut(values: np.ndarray, k: float = HAT_CUT, floor: float = HAT_FLOOR) -> float:
    if not values.size:
        return floor
    centre = float(np.median(values))
    return max(floor, centre + k * 1.4826 * float(np.median(np.abs(values - centre))))


def line_kernels(length: int) -> list[np.ndarray]:
    """One-pixel line kernels, ``length`` long, leaning by each of LINE_TILTS from vertical."""
    kernels = []
    for tilt in LINE_TILTS:
        k = np.zeros((length, length), np.uint8)
        c = (length - 1) / 2
        dx, dy = math.sin(math.radians(tilt)) * c, math.cos(math.radians(tilt)) * c
        cv.line(k, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1, 1)
        kernels.append(k)
    return kernels


def thin_dark(level: np.ndarray, s: float, sample: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Pixels darker than both sides at up to a pole's width: a horizontal black-hat over this photo's own cut."""
    half = px(LINE_HALF, s, 2)
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (2 * half + 1, 1))
    hat = cv.morphologyEx(np.uint8(np.clip(level, 0, 255)), cv.MORPH_BLACKHAT, kernel).astype(np.float32)
    cut = robust_cut(hat[sample] if sample.any() else hat.ravel())
    return hat > cut, cut, hat


def standing(thin: np.ndarray, s: float) -> np.ndarray:
    """The parts of ``thin`` that run at least LINE_LENGTH near-vertically (an opening per lean)."""
    length = _odd(px(LINE_LENGTH, s, 10))
    out = np.zeros(thin.shape, bool)
    src = thin.astype(np.uint8)
    for kernel in line_kernels(length):
        out |= cv.morphologyEx(src, cv.MORPH_OPEN, kernel) > 0
    return out


def pavement_level(picture_lab: np.ndarray, pavement: np.ndarray, s: float) -> np.ndarray:
    """The open pavement's own colour around every pixel (its LAB smoothed PAVE_SIGMA wide)."""
    sigma = max(3.0, PAVE_SIGMA * s)
    weight = cv.GaussianBlur(pavement.astype(np.float32), (0, 0), sigma)
    level = np.stack([cv.GaussianBlur(picture_lab[..., i] * pavement, (0, 0), sigma) for i in range(3)], axis=2)
    whole = np.median(picture_lab[pavement], axis=0) if pavement.any() else np.array([128., 128., 128.])
    return np.where(weight[..., None] > 1e-3, level / np.maximum(weight, 1e-3)[..., None], whole)


def agreement(photo: np.ndarray, plate: np.ndarray, where: np.ndarray) -> np.ndarray:
    """Pixels of ``where`` where the plate shows what the photo shows, allowing a one-pixel shift."""
    return where & ~damaged(plate, photo, where, AGREE_DE, shift=2)


def touching(candidate: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Connected pieces of ``candidate`` that reach ``seed``."""
    count, labels = cv.connectedComponents(candidate.astype(np.uint8), connectivity=8)
    hit = np.zeros(count, bool)
    hit[np.unique(labels[seed & candidate])] = True
    hit[0] = False
    return hit[labels]


def fill_holes(m: np.ndarray) -> np.ndarray:
    """``m`` with every enclosed hole filled."""
    h, w = m.shape
    flood = np.zeros((h + 2, w + 2), np.uint8)
    flood[1:-1, 1:-1] = m
    cv.floodFill(flood, None, (0, 0), 1)
    return m | (flood[1:-1, 1:-1] == 0)


def removed_area(run: Run, m: dict) -> np.ndarray:
    """Where something was removed: every removed item's body and shadow, the envelope, what went along."""
    folder = run.dir('masks')
    ids = [i['id'] for i in load(folder / 'items.json') if i['decision'] == 'remove']
    body = image(folder / 'body_owner.png', cv.IMREAD_UNCHANGED)
    shadow = image(folder / 'shadow_owner.png', cv.IMREAD_UNCHANGED)
    return np.isin(body, ids) | np.isin(shadow, ids) | m['envelope']


def build(run: Run, *, preview=None) -> dict:
    """Build the protected-things map from the daylight photo (and, inside removals, the cleared plate)."""
    from pipeline.v3.cleanslate.ground_features import component
    from .clear import FEATURE_BUSY, regions, ring_busy

    folder, masks = run.dir('clear'), run.dir('masks')
    if preview is None:
        base, plate = image(run.base), image(folder / 'plate.png')
    else:
        folder, base, plate, early_keep = preview
        folder.mkdir(parents=True, exist_ok=True)
    s = run.s
    m = regions(run, late=preview is None)
    shape = base.shape[:2]
    removed = removed_area(run, m)
    hard = dilate(removed, px(2, s, 1))              # photo pixels are never the source in here
    tail = max(px(5, s, 2), round(.5 * m['object_short_px'])) if m['object_short_px'] else px(5, s, 2)
    reach_zone = dilate(m['envelope'], tail)         # a removed object's shadow reach (condition's tail reach)
    paint = dilate(m['paint'], 1)
    kept = m['kept_objects']
    near = dilate(m['edit'] | m['envelope'], px(NEAR, s, 8))
    allowed = near & ~paint & ~kept
    level_photo, level_plate = lab(base)[..., 0], lab(plate)[..., 0]
    pavement = m['lot'] & ~dilate(removed, px(8, s, 3)) & ~dilate(m['paint'], px(4, s, 2))
    if pavement.sum() < 200:
        pavement = near & ~hard
    # 1. Standing lines: poles, posts, sign posts. A line is a standing thing when it runs a standing
    #    length clear of every removal's shadow reach; inside a removed outline it counts only where the
    #    plate shows the same thin dark line (within a pixel).
    thin_photo, cut_photo, _ = thin_dark(level_photo, s, pavement)
    _, cut_plate, hat_plate = thin_dark(level_plate, s, pavement)
    agree = agreement(base, plate, near)
    lines_photo = standing(thin_photo, s)
    seeds = standing(thin_photo & ~reach_zone, s)
    # Inside a removed outline the plate only has to confirm a line the photo found: a pole that ran in
    # front of a white car stands on dark asphalt in the plate, a weaker step.
    agreed_line = lines_photo & (dilate(hat_plate > CONFIRM * cut_plate, 2) | agree)
    lines = touching((lines_photo & ~hard) | (agreed_line & hard), seeds) & allowed
    # 2. Attachments: pieces joined to a standing line that plainly differ from the pavement around them
    #    (lamp heads, sign plates, bases), no bigger than a vehicle; inside a removed outline only where
    #    the plate shows the same pixels as the photo (a lamp head seen over a car is in both).
    photo_lab = lab(base)
    far = np.linalg.norm(photo_lab - pavement_level(photo_lab, pavement, s), axis=2) > ATTACH_DE
    attach_candidate = far & allowed & ~lines & (~hard | agree)
    biggest = max(area_px(800, s), round(m['object_area_px'])) if m['object_area_px'] else area_px(8000, s)
    count, labels, stats, _ = cv.connectedComponentsWithStats(attach_candidate.astype(np.uint8), 8)
    joined = np.zeros(count, bool)
    joined[np.unique(labels[dilate(lines, px(2, s, 1)) & attach_candidate])] = True
    joined[0] = False
    joined &= stats[:, cv.CC_STAT_AREA] <= biggest
    attach = joined[labels]
    # A generated lamp head is never pixel-exact: close the speckle a strict agreement leaves in it.
    close = cv.getStructuringElement(cv.MORPH_ELLIPSE, (_odd(px(8, s, 3)),) * 2)
    attach = (cv.morphologyEx(attach.astype(np.uint8), cv.MORPH_CLOSE, close) > 0) & allowed & ~lines
    # 3. Ground edges: curbs, islands, walkway edges. Ground that is not lot by the outline's own decision:
    #    the band along the lot's edge, and whole islands (pieces the lot surrounds).
    state = run.state()
    outline_lot = mask(run.out / state['outline']['lot']) if state.get('outline', {}).get('lot') else m['lot']
    holes = fill_holes(outline_lot) & ~outline_lot
    ground = (m['concrete'] | m['grass'] | holes) & ~outline_lot & ~m['building'] & near & ~kept   # painted curbs too
    band = ground & dilate(outline_lot, px(EDGE_BAND, s, 3))
    # An island is a piece of that ground the lot (or a removed object standing on the lot) surrounds:
    # at least three fifths of its rim, and no bigger than a few vehicles.
    count, labels, stats, _ = cv.connectedComponentsWithStats(ground.astype(np.uint8), 8)
    island = np.zeros(count, bool)
    for index in range(1, count):
        x, y, w, h = (int(v) for v in stats[index, :4])
        l, t, r, b = max(0, x - 3), max(0, y - 3), min(shape[1], x + w + 3), min(shape[0], y + h + 3)
        piece = labels[t:b, l:r] == index
        ring = dilate(piece, 2) & ~piece
        if ring.any() and (outline_lot[t:b, l:r][ring] | removed[t:b, l:r][ring]).mean() >= .6 \
                and stats[index, cv.CC_STAT_AREA] <= max(area_px(60000, s), 4 * (m['object_area_px'] or 0)):
            island[index] = True
    # Ground counts only where the cleared plate shows what the photo shows. Inside a removed outline the
    # clear can invent ground (an island that runs on under a car), and that must never become protected;
    # elsewhere the clear redraws lot paint on purpose (hatching, stall lines the colour map calls
    # concrete), and that is the pipeline's own decision. A curb or island the clear kept is protected.
    # Ground is broad and flat, so it needs no shift allowance: the plate must show the photo's colour at
    # the same pixel. With a pixel or two of slack, a generated wheel stop or stall line drawn a little
    # off lets its edge pass, and pasting it puts slivers of paint beside the real one.
    same = near & ~damaged(plate, base, near, AGREE_DE, shift=0)
    ground_seen = (band | island[labels]) & same
    # Lot paint is not ground: the colour map can call paint concrete and the outline leaves paint out of
    # the lot, so stall lines and hatching read as islands and edge bands. A ground piece mostly on the
    # masks stage's paint (grown PAINT_GROW px) and made of thin strokes (less than SOLID_SHARE of it
    # survives an opening PAINT_WIDTH px across) is paint; the front half and the line stage redraw paint.
    # A raised island's light curb can sit on the paint mask too, but an island is a solid patch.
    count, glabels, _, _ = cv.connectedComponentsWithStats(ground_seen.astype(np.uint8), connectivity=8)
    if count > 1:
        disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (_odd(px(PAINT_WIDTH, s, 3)),) * 2)
        solid = cv.morphologyEx(ground_seen.astype(np.uint8), cv.MORPH_OPEN, disk) > 0
        area = np.bincount(glabels.ravel(), minlength=count).astype(float)
        on_paint = np.bincount(glabels.ravel(), weights=dilate(m['paint'], PAINT_GROW).ravel(), minlength=count)
        on_solid = np.bincount(glabels.ravel(), weights=solid.ravel(), minlength=count)
        paint_piece = (on_paint >= PAINT_SHARE * area) & (on_solid < SOLID_SHARE * area)
        paint_piece[0] = False
        ground_seen &= ~paint_piece[glabels]
    # 4. Fixtures the pipeline already has: the keep and the covers and drains, only where nothing was removed.
    # The clear's coloured fixture list is not used on its own: it carries paint pieces the clear chose
    # not to keep (it and the condition stage redraw paint), and protecting those leaves stray flecks.
    keep_path = folder / 'keep.png'
    keep = early_keep if preview is not None else mask(keep_path) if keep_path.exists() else np.zeros(shape, bool)
    covers = np.zeros(shape, bool)
    busy_base = m['paint'] | m['envelope']
    lighter = masks / 'lighter.png'
    if lighter.exists():
        busy_base = busy_base | mask(lighter)
    for row in load(masks / 'features.json') if (masks / 'features.json').exists() else []:
        # Covers and drains only. Elongated fixtures (wheel stops) count where the clear kept them (keep):
        # the masks stage also tags stall-paint fragments as elongated, and protecting those leaves stubs.
        if row.get('type') in ('concrete_pad', 'elongated_fixture'):
            continue
        box, part = component(base, row)
        l, t, r, b = box
        if not part.any() or (part & hard[t:b, l:r]).any():
            continue
        if ring_busy(part, busy_base[t:b, l:r]) > FEATURE_BUSY:
            continue
        covers[t:b, l:r] |= part
    fixtures = (keep | covers) & ~hard & ~kept
    # Ground edges come from the plate everywhere: the clear kept them (that is what makes them ground
    # here), and the photo's copy can carry paint the clear and the condition stage take away (a stripe's
    # edge beside a curb or between hatch stripes passes the agreement test but is still paint).
    photo_part = (lines | attach | fixtures) & ~hard & ~ground_seen
    plate_part = ((lines | attach) & hard) | ground_seen
    protected = photo_part | plate_part
    source = np.zeros(shape, np.uint8)
    source[photo_part] = 1
    source[plate_part] = 2
    write_mask(folder / 'protected.png', protected)
    write(folder / 'protected_source.png', source)
    parts = dict(standing_lines=lines, attachments=attach, ground_edges=ground_seen & ~fixtures, fixtures=fixtures)
    which = np.zeros(shape, np.uint8)          # 1 lines, 2 attachments, 3 ground edges, 4 fixtures
    for value, part in enumerate(parts.values(), 1):
        which[part & protected & (which == 0)] = value
    write(folder / 'protected_parts.png', which)
    info = dict(pixels=int(protected.sum()), from_photo=int(photo_part.sum()), from_plate=int(plate_part.sum()),
                parts={k: dict(pixels=int((v & protected).sum()), pieces=int(cv.connectedComponents((v & protected).astype(np.uint8), connectivity=8)[0] - 1))
                       for k, v in parts.items()},
                cuts=dict(line_photo=round(cut_photo, 2), line_plate=round(cut_plate, 2)),
                agreeing_px=int(agree.sum()),
                settings=dict(line_half_px=px(LINE_HALF, s, 2), line_length_px=_odd(px(LINE_LENGTH, s, 10)),
                              tilts=list(LINE_TILTS), edge_band_px=px(EDGE_BAND, s, 3), attachment_max_px=biggest,
                              attach_de=ATTACH_DE, agree_de=AGREE_DE, pavement_sigma_px=round(max(3.0, PAVE_SIGMA * s), 1),
                              shadow_reach_px=tail))
    dump(folder / 'protected.json', info)
    return info


def load_map(run) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """The protected map and its per-pixel source image (photo or plate), or (None, None) before it exists.

    ``run`` is a front ``Run`` or the path of a front run folder (zone 2 and trash read it this way).
    """
    folder = run.dir('clear') if hasattr(run, 'dir') else Path(run) / '04-clear'
    daylight = run.base if hasattr(run, 'base') else Path(run) / '01-daylight' / 'daylight.png'
    if not (folder / 'protected.png').exists():
        return None, None
    protected = mask(folder / 'protected.png')
    source = image(folder / 'protected_source.png', cv.IMREAD_GRAYSCALE)
    ref = image(daylight)
    plated = source == 2
    if plated.any():
        ref[plated] = image(folder / 'plate.png')[plated]
    return protected, ref


def damaged(picture: np.ndarray, ref: np.ndarray, where: np.ndarray, tolerance: float = DAMAGE_DE,
            shift: int = 1) -> np.ndarray:
    """Pixels of ``where`` with nothing within ``shift`` pixels in ``picture`` as close as ``tolerance`` to ``ref``."""
    out = np.zeros(where.shape, bool)
    if not where.any():
        return out
    x, y, w, h = cv.boundingRect(where.astype(np.uint8))
    H, W = where.shape
    l, t, r, b = max(0, x - shift), max(0, y - shift), min(W, x + w + shift), min(H, y + h + shift)
    a = cv.copyMakeBorder(lab(picture[t:b, l:r]), shift, shift, shift, shift, cv.BORDER_REPLICATE)
    goal = lab(ref[t:b, l:r])
    best = np.full(goal.shape[:2], np.inf, np.float32)
    for dy in range(2 * shift + 1):
        for dx in range(2 * shift + 1):
            best = np.minimum(best, np.linalg.norm(a[dy:dy + goal.shape[0], dx:dx + goal.shape[1]] - goal, axis=2))
    out[t:b, l:r] = where[t:b, l:r] & (best > tolerance)
    return out


class Targets:
    """Removal targets and how much of each an image still shows.

    A target is the masks stage's own pixels of a removed object (body and shadow owner). Its *showing*
    pixels in an image are footprint pixels
    where the photo plainly differs from the pavement around the target (twice LIKE_DE) and the image
    still has the photo's pixel there (within LIKE_DE). Protected pixels are never part of a target.
    """

    def __init__(self, photo: np.ndarray, rows: list[dict], protected: np.ndarray | None, s: float):
        self.s, self.rows = s, []
        shape = photo.shape[:2]
        every = np.zeros(shape, bool)
        for row in rows:
            l, t, r, b = row['box']
            every[t:b, l:r] |= row['mask']
        for row in rows:
            l, t, r, b = row['box']
            pad = max(px(24, s, 8), ZONE + 2)
            L, T, R, B = max(0, l - pad), max(0, t - pad), min(shape[1], r + pad), min(shape[0], b + pad)
            foot = np.zeros((B - T, R - L), bool)
            foot[t - T:b - T, l - L:r - L] = row['mask']
            if protected is not None:
                foot &= ~protected[T:B, L:R]
            if not foot.any():
                continue
            ring = dilate(foot, px(12, s, 4)) & ~dilate(foot, 2) & ~every[T:B, L:R]
            here = lab(photo[T:B, L:R])
            pave = np.median(here[ring], axis=0) if ring.sum() >= 12 else np.median(here[~foot], axis=0) if (~foot).any() else here[foot].mean(0)
            shows = foot & (np.linalg.norm(here - pave, axis=2) > 2 * LIKE_DE)
            self.rows.append(dict(id=row['id'], window=(L, T, R, B), foot=foot, shows=shows, photo=here, aimed=row.get('aimed', True)))

    def zone(self, shape) -> np.ndarray:
        out = np.zeros(shape, bool)
        for row in self.rows:
            L, T, R, B = row['window']
            out[T:B, L:R] |= dilate(row['foot'], ZONE)
        return out

    def showing(self, row: dict, picture: np.ndarray, within: np.ndarray | None = None) -> int:
        L, T, R, B = row['window']
        still = row['shows'] & (np.linalg.norm(lab(picture[T:B, L:R]) - row['photo'], axis=2) < LIKE_DE)
        if within is not None:
            still &= within[T:B, L:R]
        return int(still.sum())


def gate(stage: str, before: np.ndarray, after: np.ndarray, *, targets: Targets, protected: np.ndarray | None,
         ref: np.ndarray | None, s: float, aimed: bool, aim=None, per_target: bool = True,
         exclude_targets: bool = False) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Split a stage's change into areas and throw out each area's change that did not help.

    Areas: the change inside each group of touching target zones (a target's footprint grown by ZONE),
    and the change on each protected thing outside them (with a one-pixel ring).

    ``aimed``: the stage removes these targets (clear, spotfix, zone 2, trash), so each has to show less
    by REDUCE; ``aim(target_id, picture) -> int`` can replace the showing measure for that test (no stage
    passes one: every stage reads the target's own mask pixels that still show). No target may show more (WORSE). With
    ``per_target`` a target that fails is put back on its own zone, outside the other targets' footprints
    (a clear tile that left one car in a row still removed the others); without it the whole area goes
    back (a spot repair is one generation). Protected pixels an area damaged beyond the tolerance go
    back on their own, where the previous stage showed them intact. ``exclude_targets`` drops protected
    pieces lying mostly inside a target's footprint (zone 2 and trash, whose targets the map does not
    know): those are the targets themselves.
    Returns the gated image, the pixels put back, and one ledger row per area or target thrown out.
    """
    shape = before.shape[:2]
    rows: list[dict] = []
    reverted = np.zeros(shape, bool)
    differs = np.any(before != after, axis=2)
    if not differs.any():
        return after, reverted, rows
    result = after.copy()
    zone = targets.zone(shape)
    count, labels, stats, _ = cv.connectedComponentsWithStats(zone.astype(np.uint8), 8)
    members: dict[int, list[dict]] = {}
    for row in targets.rows:
        L, T, R, B = row['window']
        hit = labels[T:B, L:R][row['foot']]
        hit = hit[hit > 0]
        if hit.size:
            members.setdefault(int(np.bincount(hit).argmax()), []).append(row)
    if protected is not None and exclude_targets:
        # A protected piece lying mostly inside a target's footprint is the target itself (on this stage's
        # removal list); a thing that only passes through the edit (a pole beside the trash) stays.
        own = zone_of(targets, shape, own=True)
        n, pieces = cv.connectedComponents(protected.astype(np.uint8), connectivity=8)
        inside = np.bincount(pieces[own & protected], minlength=n) / np.maximum(np.bincount(pieces.ravel(), minlength=n), 1)
        mostly = inside >= .5
        mostly[0] = False
        protected = protected & ~mostly[pieces]
    tolerance = lambda n: max(area_px(DAMAGE_MIN, s), DAMAGE_SHARE * n)
    least = area_px(VIS_MIN, s)

    def put_back(where: np.ndarray) -> None:
        result[where] = before[where]
        reverted[where] = True

    def measure(r: dict, picture: np.ndarray) -> int:
        return aim(r['id'], picture) if aim is not None else targets.showing(r, picture)

    for k in range(1, count):
        x, y, w, h = (int(v) for v in stats[k, :4])
        win = np.s_[y:y + h, x:x + w]
        here = labels[win] == k
        if not (here & differs[win]).any():
            continue
        full = np.zeros(shape, bool)
        full[win] = here & differs[win]
        group = members.get(k, [])
        base_row = dict(stage=stage, box=[x, y, x + w, y + h])
        if group and not per_target:
            reasons = []
            if aimed:
                was, now = sum(measure(r, before) for r in group), sum(measure(r, after) for r in group)
                if was >= least and now > (1 - REDUCE) * was:
                    reasons.append(f'did not reduce its target ({now} of {was} px still show)')
            more = [(r['id'], targets.showing(r, before), targets.showing(r, after), int(r['shows'].sum())) for r in group]
            more = [m_ for m_ in more if m_[2] - m_[1] > max(least, WORSE * m_[3])]
            if more:
                reasons.append('a removed object shows more: ' + ', '.join(f'{i} {a}->{b} px' for i, a, b, _ in more))
            if reasons:
                put_back(full)
                rows.append(dict(base_row, area=f'Z{k:03d}', kind='target area', pixels=int(full.sum()),
                                 targets=[r['id'] for r in group], reason='; '.join(reasons),
                                 action='whole area kept as the previous stage'))
                continue
        for r in group if per_target else []:
            reasons = []
            if aimed:
                was, now = measure(r, before), measure(r, after)
                if was >= least and now > (1 - REDUCE) * was:
                    reasons.append(f'did not reduce its target ({now} of {was} px still show)')
            was, now = targets.showing(r, before), targets.showing(r, after)
            if now - was > max(least, WORSE * int(r['shows'].sum())):
                reasons.append(f'it shows more ({was} -> {now} px)')
            if not reasons:
                continue
            L, T, R, B = r['window']
            own = np.zeros(shape, bool)
            own[T:B, L:R] = dilate(r['foot'], ZONE)
            for other in group:
                if other is not r:
                    l2, t2, r2, b2 = other['window']
                    own[t2:b2, l2:r2] &= ~dilate(other['foot'], 2)
            own &= full & ~reverted
            put_back(own)
            rows.append(dict(base_row, area=f'Z{k:03d}', kind='target', pixels=int(own.sum()), targets=[r['id']],
                             reason='; '.join(reasons), action="the target's own zone kept as the previous stage"))
        # Protected things inside a target area: only their own pixels go back, where the previous stage
        # still showed them intact; the removal itself stands.
        if protected is not None:
            inside = protected & full & ~reverted
            if inside.any():
                hurt = damaged(after, ref, inside) & ~damaged(before, ref, inside)
                total = int((protected[win] & here).sum())
                if hurt.sum() > tolerance(total):
                    things = np.zeros(shape, bool)
                    things[win] = touching(protected[win] & here, hurt[win])
                    things &= differs & ~reverted
                    # Only the thing's own pixels, and only where the previous stage showed it intact: a
                    # ring around it inside a removal could be the removed object's own pixels.
                    back = things & ~damaged(before, ref, things)
                    put_back(back)
                    rows.append(dict(base_row, area=f'Z{k:03d}', kind='protected in target area', pixels=int(back.sum()),
                                     targets=[r['id'] for r in group],
                                     reason=f'damaged protected pixels ({int(hurt.sum())} of {total})',
                                     action='protected pixels kept as the previous stage; the removal stands'))
    # Protected things outside every target area: the thing and a one-pixel ring go back.
    if protected is not None and protected.any():
        outside = protected & ~zone
        grown = dilate(outside, 1) & ~zone
        n, lab_p, st, _ = cv.connectedComponentsWithStats(grown.astype(np.uint8), 8)
        for k in range(1, n):
            x, y, w, h = (int(v) for v in st[k, :4])
            win = np.s_[y:y + h, x:x + w]
            piece = lab_p[win] == k
            if not (piece & differs[win]).any():
                continue
            own = np.zeros(shape, bool)
            own[win] = piece & outside[win]
            hurt = damaged(after, ref, own) & ~damaged(before, ref, own)
            if hurt.sum() > tolerance(int(own.sum())):
                back = np.zeros(shape, bool)
                back[win] = piece & differs[win]
                put_back(back)
                rows.append(dict(stage=stage, area=f'P{k:04d}', kind='protected', box=[x, y, x + w, y + h], pixels=int(back.sum()),
                                 reason=f'damaged protected pixels ({int(hurt.sum())} of {int(own.sum())})',
                                 action='whole area kept as the previous stage'))
    return result, reverted, rows


def zone_of(targets: Targets, shape, own: bool = False) -> np.ndarray:
    """The targets' own footprints (``own``) or their zones: a removal target is never protected."""
    out = np.zeros(shape, bool)
    for row in targets.rows:
        L, T, R, B = row['window']
        out[T:B, L:R] |= row['foot'] if own else dilate(row['foot'], ZONE)
    return out


def item_targets(run: Run, *, road: bool = False) -> list[dict]:
    """The masks stage's removed items as gate targets (body and shadow), road vehicles only when asked."""
    folder = run.dir('masks')
    body = image(folder / 'body_owner.png', cv.IMREAD_UNCHANGED)
    shadow = image(folder / 'shadow_owner.png', cv.IMREAD_UNCHANGED)
    rows = []
    for item in load(folder / 'items.json'):
        if item['decision'] != 'remove' or (item.get('route') == 'road') != road:
            continue
        foot = (body == item['id']) | (shadow == item['id'])
        if not foot.any():
            continue
        x, y, w, h = cv.boundingRect(foot.astype(np.uint8))
        rows.append(dict(id=item['id'], box=(x, y, x + w, y + h), mask=foot[y:y + h, x:x + w]))
    return rows


def write_ledger(folder: Path, stage: str, rows: list[dict], reverted: np.ndarray, extra: dict | None = None) -> dict:
    """Write the stage's gate ledger (``gate.json``) and the pixels it put back (``gate_rejected.png``)."""
    info = dict(stage=stage, areas_thrown_out=len(rows), pixels_put_back=int(reverted.sum()), rows=rows,
                tolerances=tolerances(), **(extra or {}))
    dump(folder / 'gate.json', info)
    write_mask(folder / 'gate_rejected.png', reverted)
    return info


def tolerances() -> dict:
    return dict(damage_de=DAMAGE_DE, damage_share=DAMAGE_SHARE, damage_min_px_at_5280=DAMAGE_MIN,
                reduce=REDUCE, worse=WORSE, visible_min_px_at_5280=VIS_MIN, like_de=LIKE_DE, zone_px=ZONE)
