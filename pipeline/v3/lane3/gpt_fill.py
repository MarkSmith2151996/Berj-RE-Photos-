"""Audited GPT clean plates. Boxes are half-open coordinates in the supplied base."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re

import cv2
import numpy as np

from pipeline.codex_images import call

PROMPTS = {
    'a': 'Edit this photo: remove every vehicle and person from the parking lot and roads. Fill where they were with plain asphalt matching the surrounding pavement, and continue the existing parking stall lines and markings exactly. Change nothing else: keep every building, sign, pole, wire, tree, curb, stain, crack and marking in its exact position. Same lighting, same colors, same viewpoint. Photorealistic.',
    'c': 'Fill only the magenta area with asphalt that matches the surrounding pavement, continuing any parking lines and markings that clearly pass through it. Change nothing outside the magenta area. Same lighting, colors and viewpoint. Photorealistic.',
}
PROMPTS['b'] = PROMPTS['a'] + ' Keep every shopping cart corral, light pole, sign, curb and painted line, with its exact color, unchanged.'


def read(path: Path, mode: int = cv2.IMREAD_COLOR) -> np.ndarray:
    image = cv2.imread(str(path), mode)
    if image is None:
        raise ValueError(f'Unreadable image: {path}')
    return image


def png(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Could not write {path}')


def dump(path: Path, data: object) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def register(before: np.ndarray, raw: np.ndarray, excluded: np.ndarray) -> tuple[np.ndarray, dict]:
    """RE-009 SIFT/RANSAC + ±6 px flow, anchored on non-edit context."""
    h, w = before.shape[:2]
    raw_h, raw_w = raw.shape[:2]
    if max((raw_w / raw_h) / (w / h), (w / h) / (raw_w / raw_h)) > 1.06:
        raise ValueError(f'Unexpected generated aspect ratio: {raw_w}x{raw_h} for {w}x{h}')
    raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_CUBIC)
    gray = lambda a: cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    context = cv2.bitwise_not(cv2.dilate(excluded, np.ones((11, 11), np.uint8)))
    sift = cv2.SIFT_create(nfeatures=3500)
    src, sd = sift.detectAndCompute(gray(before), context)
    gen, gd = sift.detectAndCompute(gray(raw), None)
    if sd is None or gd is None or len(sd) < 2:
        raise ValueError('Insufficient SIFT context descriptors')
    matches = [p[0] for p in cv2.BFMatcher().knnMatch(gd, sd, k=2)
               if len(p) == 2 and p[0].distance < .72 * p[1].distance]
    if len(matches) < 12:
        raise ValueError(f'Insufficient context matches: {len(matches)}')
    gp = np.float32([gen[m.queryIdx].pt for m in matches])
    sp = np.float32([src[m.trainIdx].pt for m in matches])
    H, flags = cv2.findHomography(gp, sp, cv2.RANSAC, 3.0)
    if H is None or flags is None or not np.isfinite(H).all():
        raise ValueError('Homography failed')
    inliers = flags.ravel().astype(bool)
    selected = sp[inliers]
    frac = float(inliers.mean())
    coverage = float(cv2.contourArea(cv2.convexHull(selected)) / (w*h))
    corners = np.float32([[[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]])
    corner_shift = float(np.linalg.norm(cv2.perspectiveTransform(corners, H)-corners, axis=2).max())
    if inliers.sum() < 12 or frac < .50 or coverage < .07 or corner_shift > .09 * min(w, h):
        raise ValueError(f'Weak/unstable registration: inliers={inliers.sum()}/{len(matches)}, coverage={coverage:.3f}, corner shift={corner_shift:.1f}px')
    aligned = cv2.warpPerspective(raw, H, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    valid = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
    flow = cv2.calcOpticalFlowFarneback(gray(before), gray(aligned), None, .5, 4, 31, 3, 5, 1.2, 0)
    # Continue nearby background motion into the hole; do not align fill to the car.
    flow = np.clip(flow, -6, 6)
    for axis in (0, 1):
        clean = flow[..., axis].copy()
        clean[context == 0] = 0
        flow[..., axis] = cv2.inpaint(clean, cv2.bitwise_not(context), 4, cv2.INPAINT_NS).clip(-6, 6)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    xx += flow[..., 0]; yy += flow[..., 1]
    valid = cv2.remap(cv2.erode(valid, np.ones((5, 5), np.uint8)), xx, yy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    if np.any((valid == 0) & (excluded != 0)):
        raise ValueError('Registration leaves unsupported pixels in a removal mask')
    aligned = cv2.remap(aligned, xx, yy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return aligned, {'matches': len(matches), 'inliers': int(inliers.sum()), 'inlier_fraction': frac,
                     'context_hull_fraction': coverage, 'corner_shift_px': corner_shift,
                     'local_flow_clamp_px': 6, 'raw_size': [raw_w, raw_h]}


def generate(base_image: Path | np.ndarray, crops: list[dict], variant: str, n: int) -> list[dict]:
    """Generate n plates per crop. Supply id, box, output_dir and crop-local uint8 mask.

    Each record returns a registered PNG aligned to box, or a blocked reason,
    plus the session-log receipt. Run private, and batch via the lane runner.
    """
    if variant not in PROMPTS or not 1 <= n <= 200:
        raise ValueError('Expected variant a/b/c and 1–200 replicates')
    base = base_image if isinstance(base_image, np.ndarray) else read(base_image)
    results = []
    for crop in crops:
        cid = crop['crop_id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', cid):
            raise ValueError(f'Invalid crop id: {cid!r}')
        x, y, u, v = crop['box']
        if not (0 <= x < u <= base.shape[1] and 0 <= y < v <= base.shape[0]):
            raise ValueError(f'Out-of-frame box: {crop["box"]}')
        before = base[y:v, x:u]
        mask = crop.get('mask', np.zeros(before.shape[:2], np.uint8))
        if mask.shape != before.shape[:2] or mask.dtype != np.uint8 or np.any((mask != 0) & (mask != 255)):
            raise ValueError('Expected a crop-local binary uint8 mask')
        if variant == 'c' and not mask.any():
            raise ValueError('Marked-area variant requires a nonempty mask')
        marked = before.copy()
        if variant == 'c':
            marked[mask > 0] = (255, 0, 255)
        input_digest = sha256(marked.tobytes()).hexdigest()[:16]
        start = int(crop.get('replicate', 1))
        for i in range(start, start + n):
            folder = Path(crop['output_dir']).resolve() / cid / f'{variant}-{i:02}'
            folder.mkdir(parents=True, exist_ok=True)
            inp = folder / f'input-{input_digest}.png'
            previous = list(folder.glob('input-*.png'))
            if previous and previous != [inp]:
                raise ValueError(f'Output slot is bound to a different input; choose a fresh output_dir: {folder}')
            if not inp.exists():
                png(inp, marked)
            dest = folder / 'raw.png'
            saved = dest.with_suffix('.receipt.json')
            if dest.exists() and not saved.exists():
                raise ValueError(f'Unaudited prior output: {dest}')
            # A replicate is a single auditable attempt. Retrying requires a new slot.
            receipt = json.loads(saved.read_text()) if saved.exists() else call([inp], PROMPTS[variant], dest, timeout=240)
            row = {'crop_id': cid, 'box': list(crop['box']), 'variant': variant, 'n': i,
                   'receipt': receipt, 'registered': None, 'input': str(inp)}
            try:
                if not receipt['accepted'] or len(receipt['tool_calls']) != 1 or not (
                    receipt['tool_calls'][0]['prompt'] == PROMPTS[variant] and
                    receipt['tool_calls'][0]['images'] == [str(inp)] and receipt['tool_calls'][0]['verbatim']
                ):
                    raise ValueError('Codex output missing or verbatim session-log audit failed')
                plate, stats = register(before, read(dest), mask)
                path = folder / 'registered.png'
                png(path, plate)
                row.update(registered=str(path), registration=stats)
            except ValueError as exc:
                row['blocked'] = str(exc)
            results.append(row)
    return results
