"""Stage 2: concrete-only GPT tile clear, aligned, tone-matched to the daylight photo and merged.

Tile layout comes from the lot's shape and the image size. Each tile is the
daylight photo with everything outside a narrow band around the lot painted
flat gray. The built-in ChatGPT image tool returns about 1449 px across
whatever it is given, so tiles are how the cleared plate keeps resolution.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from . import common as c

GENERATED_WIDTH = 1449  # what the built-in image tool hands back for a 4:3 request
GRAY = 128

PROMPT = """Edit image 1, a daylight aerial photo of part of a parking lot. The flat gray areas are masked out: leave them exactly as they are. Make exactly one change: empty the pavement.
REMOVE completely: every vehicle (car, SUV, pickup, van, truck, trailer, motorcycle, bicycle), every person, every shopping cart, trash and debris on the pavement, the shadow of every removed object, and ALL paint markings: every painted parking stripe, stall line, hatched area, crosswalk, curb-side stripe, arrow, letter and painted symbol, in every color.
FILL every removed area with the lot's own pavement, continued naturally from the open pavement right next to it: the same weathered gray tone and brightness, the same fine grain, the same soft uneven wear and mottling. It must look like a real photograph of an older empty lot, not freshly paved. Do not add new cracks, stains, puddles, patches, tire marks, lines, shadows or objects.
KEEP EXACTLY AS THEY ARE: curbs, sidewalks, grass islands, light poles and their bases, sign posts, bollards, utility boxes, overhead wires, cart corrals and all of their shadows; the daylight lighting, white balance and colors.
KEEP EXACTLY AS THEY ARE: manholes, utility covers, drains, storm grates, concrete pads and panels, wheel stops, speed bumps and bollard bases, in their exact positions.
Do not crop, zoom, rotate, shift or change the framing. Photorealistic, high detail."""


def frame_43(box):
    """Smallest centred 4:3 frame around a box (same rule as cleanslate.concrete.frame_43)."""
    x, y, r, b = map(int, box)
    n = max((r - x + 3) // 4, (b - y + 2) // 3)
    left, top = (x + r - 4 * n) // 2, (y + b - 3 * n) // 2
    return left, top, left + 4 * n, top + 3 * n


def crop(im, box, fill=0):
    x, y, r, b = box
    h, w = im.shape[:2]
    l, t, a, z = max(0, x), max(0, y), min(w, r), min(h, b)
    out = np.full((b - y, r - x) + im.shape[2:], fill, im.dtype)
    if a > l and z > t:
        out[t - y:z - y, l - x:a - x] = im[t:z, l:a]
    return out


def layout(lot, units: c.Units, *, max_scale: float = 1.5, max_tiles: int = 6, overlap: float = .22):
    """4:3 tiles that cover the lot at no more than `max_scale` native px per generated px.

    Columns are spread evenly across the lot's width; each column gets as many
    rows as the lot's own height in that column needs. If that takes more than
    `max_tiles`, the scale is relaxed step by step.
    """
    h, w = lot.shape
    pad = units.pm(8)
    big = c.remove_small(lot, max(64, int(lot.sum() * .002)))
    x0, y0, x1, y1 = c.bbox(big)
    scale = max_scale
    while True:
        tw = int(round(GENERATED_WIDTH * scale / 4)) * 4
        th = tw * 3 // 4
        span = x1 - x0
        ncol = 1 if span <= tw else math.ceil((span - tw) / (tw * (1 - overlap))) + 1
        xs = [x0 + (span - tw) // 2] if ncol == 1 else [int(round(x0 + i * (span - tw) / (ncol - 1))) for i in range(ncol)]
        tiles = []
        for x in xs:
            rows = np.nonzero(big[:, max(0, x):min(w, x + tw)].any(axis=1))[0]
            if not len(rows):
                continue
            lo, hi = int(rows[0]) - pad, int(rows[-1]) + 1 + pad
            nrow = 1 if hi - lo <= th else math.ceil((hi - lo - th) / (th * (1 - overlap))) + 1
            ys = [(lo + hi - th) // 2] if nrow == 1 else [int(round(lo + j * (hi - lo - th) / (nrow - 1))) for j in range(nrow)]
            tiles += [(x, y, x + tw, y + th) for y in ys]
        if len(tiles) <= max_tiles or scale > 3:
            break
        scale *= 1.08
    covered = np.zeros_like(lot)
    for x, y, r, b in tiles:
        covered[max(0, y):max(0, b), max(0, x):max(0, r)] = True
    return dict(tiles=[list(t) for t in tiles], scale=round(scale, 3), tile_size=[tw, th],
                uncovered_lot_pixels=int((lot & ~covered).sum()))


def context_mask(lot, overhang, units: c.Units):
    """What a tile shows: the lot, a narrow landmark band around it, and any object hanging over its edge."""
    context = c.dilate(lot, units.pm(20))
    if overhang is not None and overhang.any():
        context |= c.dilate(overhang, units.pm(14))
    return context


def prepare(daylight, context, tiles, dest: Path):
    """Write each tile's masked input and its crop record (an existing tile with the same frame is left alone)."""
    jobs = []
    for i, box in enumerate(tiles):
        job = dest / f'tile{i:02d}'
        job.mkdir(parents=True, exist_ok=True)
        box = tuple(int(v) for v in box)
        jobs.append(job)
        record = job / 'crop.json'
        if record.exists() and tuple(c.load(record)['xyxy']) == box and (job / 'input.png').exists():
            continue
        raw = crop(daylight, box, GRAY)
        allowed = crop(context, box)
        c.write(job / 'input.png', np.where(allowed[..., None], raw, GRAY).astype(np.uint8))
        c.write(job / 'input_unmasked.png', raw)
        c.dump(record, dict(xyxy=list(box), input_sha256=c.sha(job / 'input.png')))
    return jobs


SPOT_PROMPT = PROMPT.replace(
    'KEEP EXACTLY AS THEY ARE: curbs,',
    'This crop contains permanent fixtures that must stay: {what}. Keep every one of them complete and in place; where a '
    'removed vehicle was hiding part of a fixture, finish that fixture naturally.\nKEEP EXACTLY AS THEY ARE: curbs,')


def spot_job(daylight, context, box, dest: Path, index: int, units: c.Units, what: str = 'the fixtures the photo shows',
             *, min_width: int = GENERATED_WIDTH * 3 // 4, pad: int | None = None):
    """A tighter tile around a place the base tiles got wrong; drawn at up to native scale.

    `what` names the fixture the base tile lost; it goes into the prompt. An existing job for the same
    request is left alone.
    """
    request = dict(box=[int(v) for v in box], what=what, min_width=min_width, pad=pad)
    job = dest / f'spot{index:02d}'
    if (job / 'crop.json').exists() and c.load(job / 'crop.json').get('request') == request:
        return job
    x, y, r, b = box
    pad = units.pm(30) if pad is None else pad
    box = frame_43((x - pad, y - pad, r + pad, b + pad))
    minimum = min_width
    if box[2] - box[0] < minimum:           # never ask for more than the tool gives back
        cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        box = frame_43((cx - minimum // 2, cy - minimum * 3 // 8, cx + minimum // 2, cy + minimum * 3 // 8))
    job.mkdir(parents=True, exist_ok=True)
    raw = crop(daylight, box, GRAY)
    allowed = crop(context, box)
    c.write(job / 'input.png', np.where(allowed[..., None], raw, GRAY).astype(np.uint8))
    c.write(job / 'input_unmasked.png', raw)
    (job / 'prompt.txt').write_text(SPOT_PROMPT.format(what=what.replace('{', '(').replace('}', ')')))
    c.dump(job / 'crop.json', dict(xyxy=list(box), input_sha256=c.sha(job / 'input.png'), spot=True, request=request))
    return job


def accepted_attempt(job: Path):
    """Newest attempt whose receipt shows exactly one verbatim built-in image call."""
    for receipt in sorted(job.glob('attempt*/receipt.json'), reverse=True):
        row = c.load(receipt)
        if row.get('accepted') and (receipt.parent / 'raw.png').is_file():
            return receipt.parent
    return None


def count_generations(dest: Path) -> int:
    """Every attempt that reached the image tool counts against the budget, accepted or not."""
    return len(list(dest.glob('tile*/attempt*/request.json'))) + len(list(dest.glob('spot*/attempt*/request.json')))


def generate(job: Path, attempt: str, prompt: str = PROMPT, unmasked: bool = False) -> dict:
    """One audited built-in image call for one tile (reuses cleanslate.concrete.generate)."""
    from ..cleanslate import concrete
    concrete.generate(job, attempt, prompt=prompt, alternate=(job / 'input_unmasked.png') if unmasked else None)
    return c.load(job / attempt / 'receipt.json')


def generate_all(jobs, budget: int, dest: Path, workers: int = 2, progress=None):
    """Generate every tile that has no accepted attempt yet, inside the remaining budget."""
    todo = [j for j in jobs if accepted_attempt(j) is None]
    results = {}

    def one(job):
        n = len(list(job.glob('attempt*')))
        attempt = f'attempt{n + 1}'
        try:
            own = job / 'prompt.txt'
            row = generate(job, attempt, prompt=own.read_text() if own.exists() else PROMPT)
        except Exception as exc:  # a failed CLI call is recorded, not fatal
            row = dict(accepted=False, error=repr(exc)[:300])
        results[job.name] = dict(attempt=attempt, accepted=bool(row.get('accepted')), error=row.get('error'))
        if progress:
            progress(f'{job.name} {attempt}: accepted={row.get("accepted")}')
        return row

    room = budget - count_generations(dest)
    todo = todo[:max(0, room)]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(one, todo))
    return results


# ---------------------------------------------------------------- alignment

def _sift_fit(ref_gray, gen_gray, mask, tol):
    sift = cv.SIFT_create(nfeatures=12000, contrastThreshold=.012)
    kr, dr = sift.detectAndCompute(ref_gray, mask.astype(np.uint8))
    kg, dg = sift.detectAndCompute(gen_gray, c.dilate(mask, 18).astype(np.uint8))
    if dr is None or dg is None or len(dg) < 2:
        raise ValueError('no features')
    pairs = [a for pair in cv.BFMatcher().knnMatch(dr, dg, k=2) if len(pair) == 2
             for a, b in [pair] if a.distance < .76 * b.distance]
    if len(pairs) < 10:
        raise ValueError(f'only {len(pairs)} matches')
    dst = np.float32([kr[a.queryIdx].pt for a in pairs])
    src = np.float32([kg[a.trainIdx].pt for a in pairs])
    H, inl = cv.findHomography(src, dst, cv.RANSAC, tol)
    if H is None or inl.sum() < 10:
        raise ValueError('no consensus')
    sel = inl.ravel() > 0
    return H, src[sel], dst[sel], len(pairs)


def align(reference, generated, fixed, stable, units: c.Units):
    """Warp one generated tile onto its native crop.

    Copied from cleanslate.concrete.align and changed: fits on fixed landmarks
    first, then falls back to all stable content (landmarks plus pavement that
    carries no vehicle or paint); rejects fits that stray from the plain resize;
    lengths are width-relative.
    """
    h, w = reference.shape[:2]
    sw = min(w, GENERATED_WIDTH)
    sh = round(h * sw / w)
    S = np.diag([w / sw, h / sh, 1.])
    small = lambda im: cv.resize(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (sw, sh), interpolation=cv.INTER_AREA)
    smask = lambda m: cv.resize(m.astype(np.uint8), (sw, sh), interpolation=cv.INTER_NEAREST) > 0
    ref, gen = small(reference), small(generated)
    limit = units.pm(9) * sw / w
    tol = max(1.5, units.pm(.6) * sw / w)
    errors = []
    for name, mask in (('fixed', fixed), ('stable', stable)):
        try:
            H, src, dst, matches = _sift_fit(ref, gen, smask(mask), tol)
            corners = np.float32([[[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]]])
            drift = float(np.linalg.norm(cv.perspectiveTransform(corners, H) - corners, axis=2).max())
            spread = cv.contourArea(cv.convexHull(dst)) / (sw * sh)
            if drift > limit:
                raise ValueError(f'fit drifts {drift:.1f} px from the plain resize')
            if spread < .08:
                raise ValueError(f'matches cover only {spread:.3f} of the tile')
            res = np.linalg.norm((cv.perspectiveTransform(src[:, None], H)[:, 0] - dst) * [w / sw, h / sh], axis=1)
            stats = dict(basis=name, matches=matches, inliers=len(src), median=float(np.median(res)),
                         p90=float(np.percentile(res, 90)), corner_drift=drift * w / sw, spread=float(spread),
                         rejected=errors)
            break
        except (ValueError, cv.error) as exc:
            errors.append(f'{name}: {exc}')
    else:
        H = np.eye(3)
        stats = dict(basis='plain resize', rejected=errors, median=None, p90=None)
    gh, gw = generated.shape[:2]
    A = S @ H @ np.linalg.inv(S) @ np.diag([w / gw, h / gh, 1.])
    pixels = cv.warpPerspective(generated, A, (w, h), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    coverage = cv.warpPerspective(np.ones((gh, gw), np.uint8), A, (w, h), flags=cv.INTER_NEAREST) > 0
    stats['matrix'] = A.tolist()
    stats['generated_size'] = [gw, gh]
    return pixels, coverage, stats


def refine(reference, pixels, stable, units: c.Units):
    """Small smooth residual warp from dense flow on stable content only.

    The generated tile is never an exact projective copy; a few pixels of local
    drift double thin fixtures. Flow is trusted only where both pictures show
    the same stable structure and is smoothed across everything else.
    """
    g0 = cv.cvtColor(reference, cv.COLOR_BGR2GRAY)
    g1 = cv.cvtColor(pixels, cv.COLOR_BGR2GRAY)
    k = 2
    small = lambda im: cv.resize(im, None, fx=1 / k, fy=1 / k, interpolation=cv.INTER_AREA)
    f = cv.calcOpticalFlowFarneback(small(g0), small(g1), None, .5, 4, 31, 3, 7, 1.5, 0) * k
    clamp = float(units.pm(1.6))
    ok = small(stable.astype(np.uint8)) > 0
    ok &= (np.abs(f[..., 0]) < clamp) & (np.abs(f[..., 1]) < clamp)
    if ok.mean() < .01:
        return pixels, dict(applied=False, reason='too little stable content')
    sigma = max(4.0, units.pm(16) / k)
    fx, wgt = c.masked_blur(f[..., 0], ok, sigma)
    fy, _ = c.masked_blur(f[..., 1], ok, sigma)
    fade = np.clip(wgt / .05, 0, 1)
    h, w = g0.shape
    fx = cv.resize(fx * fade, (w, h), interpolation=cv.INTER_LINEAR)
    fy = cv.resize(fy * fade, (w, h), interpolation=cv.INTER_LINEAR)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = cv.remap(pixels, gx + fx, gy + fy, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)

    def score(img):
        a = cv.GaussianBlur(g0.astype(np.float32), (0, 0), 1.5)
        b = cv.GaussianBlur(cv.cvtColor(img, cv.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
        a = a - cv.GaussianBlur(a, (0, 0), 8)
        b = b - cv.GaussianBlur(b, (0, 0), 8)
        m = stable
        return float((a[m] * b[m]).sum() / max(1e-3, np.sqrt((a[m] ** 2).sum() * (b[m] ** 2).sum())))

    before, after = score(pixels), score(out)
    info = dict(applied=bool(after > before + .003), ncc_before=round(before, 4), ncc_after=round(after, 4),
                median_shift=float(np.median(np.hypot(fx, fy)[stable])) if stable.any() else 0.0)
    return (out if info['applied'] else pixels), info


def tone_match(pixels, reference, open_pavement, units: c.Units):
    """Give the tile the daylight photo's large-scale pavement tone, keeping the tile's own texture."""
    out = pixels.astype(np.float32)
    ref = reference.astype(np.float32)
    sigma = units.pm(28)
    offsets = []
    for ch in range(3):
        d, wgt = c.masked_blur(ref[..., ch] - out[..., ch], open_pavement, sigma)
        far, wfar = c.masked_blur(ref[..., ch] - out[..., ch], open_pavement, sigma * 4)
        mix = np.clip(wgt / .08, 0, 1)
        whole = float(np.median((ref[..., ch] - out[..., ch])[open_pavement])) if open_pavement.any() else 0.0
        far = np.where(wfar > .01, far, whole)
        d = np.clip(mix * d + (1 - mix) * far, -40, 40)
        out[..., ch] += d
        offsets.append(whole)
    return c.u8(out), dict(median_offset_bgr=[round(v, 2) for v in offsets])


def spot_check(daylight, base_plate, tile, zone, units: c.Units) -> dict:
    """Does a spot tile bring back what the base plate had removed?

    A spot tile is asked to put one fixture back. Inside its frame, away from
    fixture evidence and from places where an object stood (the photo is no
    witness there), every place where the daylight photo differs from the base
    plate is something the clear removed on purpose: paint, a spill, a loose
    stain. A spot tile that shows most of that again is refused: the base plate
    stays as it was in that place.
    """
    box = tile['box']
    low = lambda im: cv.GaussianBlur(cv.cvtColor(im, cv.COLOR_BGR2LAB)[..., 0].astype(np.float32), (0, 0),
                                     max(1.0, units.pm(.6)))
    base = crop(base_plate, box, GRAY)
    where = tile['valid'] & crop(zone, box)
    d, b, t = low(crop(daylight, box, GRAY)), low(base), low(tile['pixels'])
    noise = c.Pavement(base, where, units).global_noise if where.sum() > units.area(40) else 4.0
    gap = d - b
    removed = where & (np.abs(gap) >= max(6.0, 2.5 * noise))
    back = removed & (np.sign(t - b) == np.sign(gap)) & (np.abs(t - b) >= .5 * np.abs(gap))
    n, m = int(removed.sum()), int(back.sum())
    refused = m >= units.area(40) and m >= .35 * n
    return dict(accepted=not refused, removed_by_base_plate_pixels=n, shown_again_pixels=m,
                share=round(m / n, 3) if n else 0.0,
                rule='refused when the spot tile shows again at least 35% (and a real area) of what the base plate removed')


def merge(shape, tiles, lot, units: c.Units, clean_zone=None):
    """Feathered mosaic of aligned tiles.

    Copied from cleanslate.concrete.merge_tiles and changed: the feather is
    width-relative; a spot tile outranks the base tiles inside its frame; and
    where the lot should be plain pavement (`clean_zone`: under removed objects
    and paint) a tile that still shows something there gives way to a tile that
    does not, so one tile's leftover is not averaged into the mosaic.
    """
    total = np.zeros(shape, np.float32)
    weights = np.zeros(shape[:2], np.float32)
    feather = units.pm(34)
    h, w = lot.shape
    report = []
    for tile in tiles:
        x, y, r, b = tile['box']
        im, valid = tile['pixels'], tile['valid']
        l, t, a, z = max(0, x), max(0, y), min(w, r), min(h, b)
        dst = np.s_[t:z, l:a]
        src = np.s_[t - y:z - y, l - x:a - x]
        border = cv.copyMakeBorder(valid.astype(np.uint8), 1, 1, 1, 1, cv.BORDER_CONSTANT, value=0)
        ramp = cv.distanceTransform(border, cv.DIST_L2, 5)[1:-1, 1:-1][src]
        ramp = np.minimum(1, ramp / feather)
        ramp = ramp * ramp * (3 - 2 * ramp) * float(tile.get('priority', 1))
        yielded = 0
        if clean_zone is not None and tile.get('dirty') is not None:
            d = (tile['dirty'][src] & clean_zone[dst]).astype(np.float32)
            yielded = int(d.sum())
            ramp = ramp * (1 - .97 * np.clip(cv.GaussianBlur(d, (0, 0), max(1.0, units.pm(1.2))) * 2.5, 0, 1))
        im = im[src].astype(np.float32)
        weight = weights[dst]
        overlap = (ramp > .15) & (weight > .15) & lot[dst]
        offset = np.zeros(3, np.float32)
        if overlap.sum() >= 200:
            samp = total[dst][overlap][::5] / weight[overlap][::5, None] - im[overlap][::5]
            offset = np.clip(np.median(samp, axis=0), -24, 24)
        report.append(dict(name=tile.get('name'), bgr_offset=[round(float(v), 2) for v in offset],
                           overlap_pixels=int(overlap.sum()), yielded_pixels=yielded))
        total[dst] += (im + offset) * ramp[..., None]
        weight += ramp
    return c.u8(total / np.maximum(weights[..., None], 1e-8)), weights > 0, report
