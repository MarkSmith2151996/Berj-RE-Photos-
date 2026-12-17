"""Copy loose debris away, or graft only the rubber support of an audited road donor."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import re
from subprocess import TimeoutExpired

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from .common import dump, image, inside_repo, load, mask, sha, write
from ..judge.codex import Codex


@dataclass(frozen=True)
class Settings:
    free_sizes: tuple = (2, 3, 4)
    band_sizes: tuple = (3, 5, 8)
    free_vertical_divisor: int = 2
    band_vertical: int = 5
    reference_side: int = 16
    reference_below: int = 8
    reference_stride: int = 3
    lab_distance: float = 12
    score_percentile: float = 99
    feather: float = 1
    copy_expand: int = 1
    rubber_threshold: float = 6
    rubber_blur: float = 1.5
    rubber_open: int = 3
    rubber_min_area: int = 40
    rubber_dilate: int = 9
    rubber_feather: float = 2.5
    tone_ring: int = 15
    tone_min_pixels: int = 24
    alignment_max_p90: float = 4
    crop_margin: int = 32
    vision_timeout: int = 210


def ellipse(size: int) -> np.ndarray:
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))


def box_slice(box):
    x, y, r, b = box
    return np.s_[y:b, x:r]


def grown(box, shape, horizontal, vertical):
    x, y, r, b = box
    return max(0, x-horizontal), max(0, y-vertical), min(shape[1], r+horizontal), min(shape[0], b+vertical)


def lab(a: np.ndarray) -> np.ndarray:
    return cv.cvtColor(a, cv.COLOR_BGR2LAB)


def copy_trials(src, box, occupied, allowed, s):
    """Rank the twelve shift-map variants using only clean side/below samples."""
    if not hasattr(cv, 'xphoto'):
        raise ValueError('Copy fill requires opencv-contrib-python-headless in a private venv')
    l, t, r, b = box
    h, w = src.shape[:2]
    box_area = box_slice(box)
    reference = np.zeros((h, w), bool)
    y = min(h, b + s.reference_below)
    reference[t:y, max(0, l-s.reference_side):l] = True
    reference[t:y, r:min(w, r+s.reference_side)] = True
    reference[b:y, l:r] = True
    ref = lab(src)[reference & ~occupied][::s.reference_stride]
    if not ref.size:
        raise ValueError('No uncontaminated side/below colour samples')
    tree = cKDTree(ref)
    pool = []
    max_dim = max(r-l, b-t)
    errors = []
    for kind, sizes in [('free', s.free_sizes), ('band', s.band_sizes)]:
        for size in sizes:
            pad = size * max_dim
            vertical = pad // s.free_vertical_divisor if kind == 'free' else s.band_vertical
            region = grown(box, src.shape, pad, vertical)
            x, y, _, _ = region
            crop = src[box_slice(region)].copy()
            keep = (~occupied[box_slice(region)]).astype('uint8') * 255
            fill_box = box_slice((l-x, t-y, r-x, b-y))
            for space in ('lab', 'bgr'):
                original = lab(crop) if space == 'lab' else crop
                dst = np.zeros_like(original)
                try:
                    cv.xphoto.inpaint(original, keep, dst, cv.xphoto.INPAINT_SHIFTMAP)
                except cv.error as exc:
                    errors.append(dict(context=kind, size=size, space=space, error=str(exc)))
                    continue
                dst = cv.cvtColor(dst, cv.COLOR_LAB2BGR) if space == 'lab' else dst
                patch = dst[fill_box].copy()
                distances = tree.query(lab(patch)[allowed[box_area]])[0]
                key = (float(np.mean(distances > s.lab_distance)), float(np.percentile(distances, s.score_percentile)))
                pool.append((key, patch, dict(context=kind, size=size, space=space, score=list(key))))
    if not pool:
        raise ValueError(f'All shift-map attempts failed: {errors[:1]}')
    pool.sort(key=lambda row: row[0])
    return pool, errors


def rubber(src, donor, allowed, keep, s):
    """Suppress only donor-supported dark rubber; explicitly lock joints and paint."""
    valid = allowed & ~keep
    if int(valid.sum()) < s.tone_min_pixels:
        raise ValueError('Not enough editable road for an offset estimate')
    diff = lab(donor)[..., 0].astype(np.float32) - lab(src)[..., 0].astype(np.float32)
    # A modest global donor lift is not rubber. The tight mark box must still
    # contain mostly sound roadway; the final channel offsets use only its calm rim.
    diff -= np.median(diff[valid])
    smoothed = cv.GaussianBlur(diff, (0, 0), s.rubber_blur)
    blob = cv.morphologyEx(((smoothed > s.rubber_threshold) & valid).astype('uint8'), cv.MORPH_OPEN,
                          np.ones((s.rubber_open, s.rubber_open), np.uint8))
    _, labels, stats, _ = cv.connectedComponentsWithStats(blob, 8)
    sizes = stats[:, cv.CC_STAT_AREA].copy()
    sizes[0] = 0
    core = cv.dilate((sizes[labels] >= s.rubber_min_area).astype('uint8'), ellipse(s.rubber_dilate)) > 0
    core &= valid
    if not core.any():
        raise ValueError('No road components passed the rubber-only gate')
    calm = allowed & ~keep & (cv.dilate(core.astype('uint8'), ellipse(s.tone_ring)) == 0)
    if int(calm.sum()) < s.tone_min_pixels:
        raise ValueError('Not enough untouched road for the donor tone offset')
    offset = np.median(src[calm].astype(np.float32) - donor[calm], axis=0)
    alpha = cv.GaussianBlur(core.astype(np.float32), (0, 0), s.rubber_feather) * core
    result = blend(src, donor + offset, alpha)
    return result, dict(support_pixels=int(core.sum()), calm_pixels=int(calm.sum()), tone_offset=offset.tolist())


def blend(src, dst, alpha):
    out = src.copy()
    edit = alpha > 0
    a = alpha[edit, None]
    out[edit] = np.rint(np.clip((1-a)*src[edit] + a*dst[edit], 0, 255)).astype('uint8')
    return out


def pair(before, after, path, zoom):
    w, h = before.shape[1]*zoom, before.shape[0]*zoom
    canvas = Image.new('RGB', (2*w+8, h+24), '#212121')
    for index, (label, frame) in enumerate(zip(('Before', 'Candidate'), (before, after))):
        im = Image.fromarray(frame[:, :, ::-1]).resize((w, h), Image.Resampling.NEAREST)
        canvas.paste(im, (index*(w+8), 24))
        ImageDraw.Draw(canvas).text((index*(w+8)+4, 4), f'{label} ({zoom*100}%)', fill='white')
    canvas.save(path, quality=96, subsampling=0)


REVIEW = '''These are two scales of the same single-object photo edit: before on the left, candidate on the right.
Inspect both at the shown magnifications, including the original edges at the target. Approve only if the whole
named temporary item is gone, joints/curbs/paint and brick or wall edges continue naturally, and there are no copied
scraps, smear, colour seams or altered permanent details. If uncertain, reject. Return only JSON with a boolean
"accept" and a short concrete "reason". The target coordinates are in the original photo, not these review crops.'''


def run(a):
    s = Settings(**(load(a.settings) if a.settings else {}))
    src, zones = image(a.image), image(a.zones, cv.IMREAD_GRAYSCALE)
    if src.shape[:2] != zones.shape or not np.isin(zones, (1, 2, 3)).all():
        raise ValueError('Trash requires a whole-frame 1/2/3 zone raster in the source pixel frame')
    rows = load(a.targets)
    occupied = np.zeros(zones.shape, bool)
    known_ids = set()
    for row in rows:
        l, t, r, b = row['box']
        if not (0 <= l < r <= zones.shape[1] and 0 <= t < b <= zones.shape[0]):
            raise ValueError(f'Invalid target box: {row}')
        if not re.fullmatch(r'[A-Z][0-9]{2,4}', row['id']) or row['id'] in known_ids:
            raise ValueError('Unsafe or duplicate target ID')
        known_ids.add(row['id'])
        occupied[box_slice(row['box'])] = True
    if a.protect:
        protect = mask(a.protect)
        if protect.shape != zones.shape:
            raise ValueError('Protection mask does not match the image')
    else:
        protect = np.zeros(zones.shape, bool)
    base_allowed = (zones == 2) & ~protect
    use_heal = getattr(a, 'trash_fill', 'copy') == 'heal'
    heal_lock = protect.copy() if use_heal else None
    if use_heal and getattr(a, 'protected_run', None):
        from . import protect as rules
        p = a.protected_run
        # A per-photo prepared paint/joint lock remains authoritative. Augment it with
        # front paint and kept-object masks; the stage gate still guards fixture pieces.
        for name in ('paint', 'kept_objects'):
            heal_lock |= mask(p / '03-masks' / f'{name}.png')
        protected, _ = rules.load_map(p)
        if protected is not None:
            heal_lock |= protected
    a.out.mkdir(parents=True, exist_ok=True)
    current = src.copy()
    applied = np.zeros(zones.shape, bool)
    backend = Codex(a.out/'vision', vision_limit=a.vision_limit, generation_limit=0,
                    model=a.model, reasoning_effort='medium', vision_timeout=s.vision_timeout)
    ledger = []
    for row in rows:
        ident, route, box = row['id'], row['route'], row['box']
        record = dict(row, attempts=[], status='held')
        ledger.append(record)
        if route == 'hold':
            continue
        allowed = base_allowed & ~applied
        if use_heal and route == 'copy':
            allowed &= ~heal_lock
        region = box_slice(box)
        local_allowed = allowed[region]
        if not local_allowed.any():
            record['reason'] = 'No editable support in target box'
            continue
        view = box_slice(grown(box, zones.shape, s.crop_margin, s.crop_margin))
        folder = a.out/ident
        folder.mkdir(exist_ok=True)
        try:
            if route == 'copy' and use_heal:
                from .tool_edits import trash_heal
                proposals = [trash_heal(a, row, folder, current, occupied, allowed,
                                        heal_lock | applied | (zones != 2))]
            elif route == 'copy':
                ranked, errors = copy_trials(src, box, occupied, allowed, s)
                record['ranking'] = [ranking for _, _, ranking in ranked]
                record['copy_errors'] = errors
                proposals = []
                # A Lab/BGR round trip can produce the same trial; spend no review on exact duplicates.
                for _, patch, info in ranked:
                    if any(np.array_equal(patch, p[0]) for p in proposals):
                        continue
                    proposals.append((patch, info))
                    if len(proposals) == 2:
                        break
            elif route == 'rubber':
                if not a.protect:
                    raise ValueError('Rubber swap requires a registered paint/joint protection mask')
                proposals = []
                donor_errors = []
                for d in row.get('donors', [])[:2]:
                    try:
                        audit = load(Path(d['audit']))
                        donor_path = Path(d['image'])
                        if (not audit.get('accepted') or audit.get('box') != list(box)
                                or not 0 <= audit['registration_p90_px'] <= s.alignment_max_p90
                                or audit['aligned_sha256'] != sha(donor_path) or audit['source_sha256'] != sha(a.image)):
                            raise ValueError('Unaudited or misregistered road donor')
                        donor = image(donor_path)
                        if donor.shape != src.shape:
                            raise ValueError('Road donor not in the source pixel frame')
                        road, proof = rubber(current[region], donor[region], zones[region] == 2,
                                             protect[region] | applied[region], s)
                    except (OSError, ValueError, KeyError, cv.error) as exc:
                        donor_errors.append(dict(donor=d, error=str(exc)))
                        continue
                    proposals.append((road, proof))
                record['donor_errors'] = donor_errors
                if not proposals:
                    raise ValueError('No usable audited whole-object road donor')
            else:
                raise ValueError(f'Unknown route {route}')
        except (OSError, ValueError, RuntimeError, TimeoutExpired, KeyError, cv.error) as exc:
            record['reason'] = f'{type(exc).__name__}: {exc}'
            continue
        before = current[region].copy()
        for i, (patch, details) in enumerate(proposals, 1):
            attempt = dict(number=i, **details)
            record['attempts'].append(attempt)
            if route == 'copy' and not use_heal:
                # A padded occupancy mask makes the rolloff reach the edge of the box without changing pixels outside it.
                rim = s.copy_expand + max(1, int(np.ceil(3*s.feather)))
                core = np.pad(np.ones(local_allowed.shape, np.float32), rim)
                if s.copy_expand:
                    core = cv.dilate(core, ellipse(2*s.copy_expand+1))
                alpha = cv.GaussianBlur(core, (0, 0), s.feather)[rim:-rim, rim:-rim] * local_allowed
                edited = blend(before, patch, alpha)
            else:
                edited = patch
            diff = np.any(edited != before, axis=2)
            if not diff.any() or (diff & ~local_allowed).any():
                attempt['reason'] = 'No change or out-of-scope pixels'
                continue
            comparison = current[view].copy()
            candidate = current.copy()
            candidate[region] = edited
            pictures = [folder/f'attempt{i}-{zoom*100}.jpg' for zoom in (1, 2)]
            for zoom, path in enumerate(pictures, 1):
                pair(comparison, candidate[view], path, zoom)
            verdict, receipt = backend.vision(a.out/'vision'/f'{ident}-{i}', pictures,
                                             f"{REVIEW}\nTarget: {row['kind']}; native box {box}.")
            attempt.update(vision=verdict, receipt=receipt, changed_pixels=int(diff.sum()))
            if verdict.get('accept') is True and not receipt.get('error'):
                current[region] = edited
                applied[region] |= diff
                record.update(status='removed', selected=i, changed_pixels=int(diff.sum()))
                break
    gate_info = None
    if getattr(a, 'stage_gate', 1) and applied.any():
        # RE-089 rule 2: each removal has to take its own target away and spare protected things.
        from . import protect as rules
        targets = []
        for record in ledger:
            if record.get('status') != 'removed':
                continue
            l, t, r, b = record['box']
            own = applied[t:b, l:r] & np.any(current[t:b, l:r] != src[t:b, l:r], axis=2)
            if own.any():
                targets.append(dict(id=record['id'], box=(l, t, r, b), mask=own))
        run_folder = getattr(a, 'protected_run', None)
        protected, ref = rules.load_map(run_folder) if run_folder else (None, None)
        scale = src.shape[1] / 5280
        gated, reverted, rows_out = rules.gate('trash', src, current, targets=rules.Targets(src, targets, protected, scale),
                                               protected=protected, ref=ref, s=scale, aimed=True, exclude_targets=True)
        current = gated
        applied &= ~reverted
        gate_info = rules.write_ledger(a.out, 'trash', rows_out, reverted, dict(protected_map=protected is not None))
        thrown = {t for g in rows_out for t in g.get('targets', []) if g['kind'] in ('target', 'target area')}
        for record in ledger:
            if record['id'] in thrown:
                record['status'] = 'thrown out by the stage gate'
    write(a.out/'master.png', current)
    delta = np.any(image(a.out/'master.png') != src, axis=2)
    if (delta & ~base_allowed).any() or not np.array_equal(delta, applied):
        raise ValueError('Written PNG failed the exact trash containment proof')
    write(a.out/'diff.png', delta.astype('uint8')*255)
    dump(a.out/'trash.json', dict(settings=asdict(s), image_sha256=sha(a.image), zones_sha256=sha(a.zones),
         master_sha256=sha(a.out/'master.png'), changed_by_zone=[int((delta & (zones == i)).sum()) for i in (1, 2, 3)],
         protection_changed=int((delta & protect).sum()), edits=ledger,
         **({'gate': {k: v for k, v in gate_info.items() if k != 'rows'}} if gate_info else {})))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('image', 'zones', 'targets', 'out'):
        p.add_argument(f'--{name}', type=Path, required=True)
    p.add_argument('--protect', type=Path)
    p.add_argument('--settings', type=Path, help='JSON overrides for the named Settings fields')
    p.add_argument('--model')
    p.add_argument('--trash-fill', choices=('copy', 'heal'), default='copy')
    p.add_argument('--vision-limit', type=int, default=60)
    p.add_argument('--stage-gate', type=int, choices=(0, 1), default=1,
                   help='RE-089 rule 2: throw out a removal that does not take its target away or damages protected things')
    p.add_argument('--protected-run', type=Path, help='Front run folder whose 04-clear/protected.png the gate protects')
    a = p.parse_args()
    if inside_repo(a.out) or 'baseline' in (part.lower() for part in a.out.resolve().parts):
        p.error('Use a new private output folder outside the repository and baseline tree')
    run(a)


if __name__ == '__main__':
    main()
