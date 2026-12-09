"""GPT point picks through the ChatGPT login (`pipeline/codex_images.py`), on zoomed crops with coordinate ticks.

Every pick is one cached Codex session: images in, one JSON object out. The code never trusts a pick as it
stands: callers snap every point to the photo (paint or object edges) before using it.
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from pipeline import codex_images

from .ground import ticks

RULES = ('Read coordinates only from the tick labels drawn on the images (magenta lines with yellow numbers); '
         'never guess from the picture size. You may run python to zoom into the image files and measure. '
         'Answer with ONE JSON object and nothing else (no markdown fence).')


def crop_card(img, box, scale, step, out, unit=''):
    """Zoomed crop of `img` over box (x0, y0, x1, y1) in its own px, with ticks every `step` px; returns path."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    h, w = img.shape[:2]
    c = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0: c[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    z = cv.resize(c, None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC if scale > 1 else cv.INTER_AREA)
    ticks(z, x0, y0, scale, step, unit=unit)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(out), z, [cv.IMWRITE_JPEG_QUALITY, 93] if str(out).endswith('.jpg') else [])
    return Path(out)


def parse(text):
    """The first JSON object in a model answer."""
    text = re.sub(r'^```(?:json)?|```$', '', text.strip(), flags=re.M)
    i = text.find('{')
    while i >= 0:
        depth = 0
        for j in range(i, len(text)):
            depth += {'{': 1, '}': -1}.get(text[j], 0)
            if depth == 0:
                try: return json.loads(text[i:j + 1])
                except ValueError: break
        i = text.find('{', i + 1)
    raise ValueError('no JSON object in answer')


def ask(images, prompt, dest, timeout=900, retries=1):
    """One pick: returns (answer dict or None, receipt)."""
    dest = Path(dest)
    for attempt in range(retries + 1):
        rec = codex_images.call([Path(p) for p in images], prompt + '\n\n' + RULES, dest, vision=True, timeout=timeout)
        try:
            return parse(dest.read_text()), rec
        except (OSError, ValueError) as exc:
            rec = dict(rec, parse_error=str(exc))
            if dest.exists(): dest.rename(dest.with_suffix(f'.bad{attempt}.txt'))
    return None, rec


def ask_many(jobs, workers=5, timeout=900):
    """jobs: list of (key, images, prompt, dest). Returns {key: (answer, receipt)}."""
    def one(j):
        k, imgs, prompt, dest = j
        try: return k, ask(imgs, prompt, dest, timeout)
        except Exception as exc: return k, (None, dict(error=f'{type(exc).__name__}: {exc}'))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(one, jobs))
