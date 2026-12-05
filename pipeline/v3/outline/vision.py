"""Audited grid-coordinate tracing via the ChatGPT-authenticated Codex CLI."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PRESETS = {'fine': (340, 20, 2.5, 6), 'wide': (470, 32, 2.0, 6)}  # side, cell, zoom, batch
RULES = ('Trace the subject property pavement. Asphalt, flush gutter next to grass, cars, trucks, people, carts, '
         'paint, puddles and shadows ON pavement count as lot; ignore occluding poles and wires. '
         'Exclude concrete sidewalks/aprons/islands, grass, public street and other properties. '
         'At buildings follow the OUTER roof/parapet including its light cap, or visible wall base. '
         'Visible pavement beyond a roof is lot. Trace the physical boundary BEFORE applying any inset. '
         'If ownership or an edge is indeterminate say unsure. Do not infer an edge along a vehicle.')
FONT = ImageFont.truetype('DejaVuSans.ttf', 20)


def ask(folder, images, prompt):
    folder.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(('codex-stdin-v1\0'+prompt).encode())
    for image in images:
        signature.update(image.read_bytes())
    request = signature.hexdigest()
    receipt = folder / 'receipt.json'
    answer = folder / 'answer.txt'
    if receipt.exists():
        prior = json.loads(receipt.read_text())
        if prior.get('request') == request and prior['exit'] != -2:
            return parse(answer.read_text()) if answer.exists() and prior['exit'] == 0 else {}
    (folder / 'prompt.txt').write_text(prompt)
    env = {k: v for k, v in os.environ.items() if k != 'OPENAI_API_KEY'}
    cmd = ['codex', 'exec', '--ignore-user-config', '--ignore-rules', '--skip-git-repo-check',
           '--disable', 'image_generation', '-s', 'read-only', '-C', str(folder.resolve()), '--json',
           '-c', 'model_reasoning_effort="low"', '-o', str(answer.resolve())]
    for image in images:
        cmd += ['-i', str(image.resolve())]
    try:
        r = subprocess.run(cmd + ['--', '-'], input=prompt.encode(), capture_output=True, timeout=180, env=env)
        code, stdout, stderr = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as exc:
        code, stdout, stderr = -1, exc.stdout or b'', b'Codex vision timeout'
    except OSError as exc:
        code, stdout, stderr = -2, b'', str(exc).encode()
    (folder / 'events.jsonl').write_bytes(stdout)
    (folder / 'stderr.txt').write_bytes(stderr)
    receipt.write_text(json.dumps({'exit': code, 'request': request, 'images': [p.name for p in images]}))
    return parse(answer.read_text()) if code == 0 and answer.exists() else {}


def parse(text):
    try:
        value = json.loads(text[text.index('{'):text.rindex('}') + 1])
        return value if isinstance(value, dict) else {}
    except (ValueError, TypeError):
        return {}


def crop(img, center, side, zoom):
    h, w = img.shape[:2]
    side = min(side, h, w)
    x, y = np.clip(np.round(center - side / 2).astype(int), 0, [w - side, h - side])
    tile = Image.fromarray(cv.cvtColor(img[y:y+side, x:x+side], cv.COLOR_BGR2RGB))
    out = round(side * zoom)
    return tile.resize((out, out), Image.Resampling.BICUBIC), np.array([x, y]), out / side


def grid(tile, pitch, title):
    overlay = Image.new('RGBA', tile.size)
    d = ImageDraw.Draw(overlay)
    for i in range(int(tile.width / pitch) + 1):
        q = round(i * pitch)
        d.line((q, 0, q, tile.height), fill=(230, 255, 255, 86))
        d.line((0, q, tile.width, q), fill=(230, 255, 255, 86))
        for x, y in ((q + 2, 0), (0, q + 2)):
            d.text((x, y), str(i), font=FONT, fill='white', stroke_width=2, stroke_fill='black')
    d.text((38, tile.height-26), title, font=FONT, fill='white', stroke_width=2, stroke_fill='black')
    return Image.alpha_composite(tile.convert('RGBA'), overlay).convert('RGB')


def decode(points, origin, cell, shape):
    if not isinstance(points, list) or not 2 <= len(points) <= 40:
        return None
    try:
        q = np.asarray(points, dtype=float)
        if q.shape != (len(points), 4) or not np.isfinite(q).all():
            return None
        if np.any(q[:, :2] != np.floor(q[:, :2])) or np.any((q[:, 2:] < 0) | (q[:, 2:] >= 1)):
            return None
        p = origin + cell * (q[:, :2] + q[:, 2:])
        return p if np.all((p >= origin) & (p < origin + shape)) else None
    except (ValueError, TypeError):
        return None


def batches(root, jobs, prompt, size, workers, cap, query=ask):
    groups = [jobs[i:i+size] for i in range(0, len(jobs), size)][:cap]
    def run(pair):
        i, group = pair
        return query(root / f'batch-{i:03}', [p for _, p in group], prompt)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return {k: v for answer in pool.map(run, enumerate(groups)) for k, v in answer.items()}


def trace(img, contours, name, root, workers=3, cap=36, query=ask, scale=None, replay=None):
    side, cell, zoom, size = PRESETS[name]
    scale = img.shape[1] / 5280 if scale is None else scale
    side, cell = max(48, round(side * scale)), max(3, round(cell * scale))
    root.mkdir(parents=True, exist_ok=True)
    jobs, meta = [], {}
    for ci, c in enumerate(contours):
        p = c['ps']; n = len(p)
        # Overlap by half a window; small islands use one window per direction.
        radius = min(max(12, side // 3), max(2, n // 4))
        count = max(2, int(np.ceil(n / max(radius * 1.4, 1))))
        for mid in np.linspace(0, n, count, endpoint=False, dtype=int):
            ids = np.arange(mid-radius, mid+radius+1) % n
            tile, origin, z = crop(img, p[mid], side, zoom)
            draw = ImageDraw.Draw(tile)
            for pt, color in ((p[ids[0]], '#47ff43'), (p[ids[-1]], '#ff5237'), (p[mid], '#ffffff')):
                x, y = (pt - origin) * z
                draw.ellipse((x-4, y-4, x+4, y+4), outline=color, width=2)
            tag = f'T{len(jobs):04}'
            path = root / f'{tag}.jpg'
            grid(tile, cell*z, tag).save(path, quality=93)
            meta[tag] = (ci, ids, origin, tile.width / z)
            jobs.append((tag, path))
    (root/'windows.json').write_text(json.dumps({k: [ci, ids.tolist(), xy.tolist(), side, cell]
                                                for k, (ci, ids, xy, side) in meta.items()}))
    prompt = (RULES + '\nEach image has a T ID. Follow ONLY the single boundary arc from near the green ring '
              'to near the red ring through the vicinity of the white ring; the rings are rough guides and can be off. '
              'Return ordered corner points in that direction, extending to both guide ends. Grid lines are indexed '
              'from 0 at upper left, column first. Each point is [column,row,fraction_right,fraction_down] '
              'from the top-left corner of that cell, fractions in [0,1). Use extra vertices for curves. '
              'Return only JSON with one key per image, e.g. {"T0000":[[2,3,0.4,0.2],[7,4,0.2,0.5]],"T0001":"unsure"}. '
              'Do not use tools or image generation.')
    answers = batches(root, jobs, prompt, size, workers, cap, query) if replay is None else replay
    from scipy.spatial import cKDTree
    offsets = [np.zeros(len(c['ps'])) for c in contours]
    weights = [np.zeros(len(c['ps'])) for c in contours]
    for tag, (ci, ids, origin, extent) in meta.items():
        q = decode(answers.get(tag), origin, cell, extent)
        if q is None:
            continue
        c = contours[ci]; p, normal = c['ps'][ids], c['nrm'][ids]
        sampled = np.concatenate([np.linspace(a,b,max(2, int(np.linalg.norm(a-b))+1)) for a,b in zip(q[:-1],q[1:])])
        _, near = cKDTree(sampled).query(p)
        delta = sampled[near] - p
        off = (delta * normal).sum(1)
        tangential = np.linalg.norm(delta - off[:,None]*normal, axis=1)
        weight = np.sin(np.linspace(0, np.pi, len(ids))) ** 2
        weight *= (tangential < 12*scale) & (np.abs(off) < 95*scale)
        offsets[ci][ids] += weight*off
        weights[ci][ids] += weight
    (root/'answers.json').write_text(json.dumps(answers, indent=2))
    return [(c['ps'] + c['nrm'] * (a/np.maximum(w, 1e-6))[:,None], w > 0.03)
            for c,a,w in zip(contours, offsets, weights)]
