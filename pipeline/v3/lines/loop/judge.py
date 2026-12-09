"""Region judge: an independent GPT (Codex ChatGPT login) compares photo, overlay and aerial.

Every card it sees lives in a temporary folder (the aerial panel is satellite pixels) and
only its structured answers are kept. Planted wrong regions are mixed in blind.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from ...judge.codex import Codex
from .site import tf

COLORS = dict(stall=(255, 255, 0), divider=(255, 0, 255), wedge=(0, 140, 255), stripe=(0, 200, 255), mark=(0, 255, 0))  # BGR
KINDS = ('row_shifted_along', 'row_shifted_across', 'row_rotated', 'wedge_shape', 'wedge_detached', 'wedge_type',
         'missing_line', 'extra_line', 'layout_mismatch', 'other')

QUESTION = '''You are checking a parking-line overlay on a drone photo. The attached card has three panels of
the SAME ground region, left to right:
 A. the untouched photo;
 B. the same photo with the proposed overlay: stall lines cyan, row dividers magenta, striped-wedge
    outlines orange with their stripes yellow-orange, other marks green;
 C. an overhead (aerial) image of the same ground warped into the photo's view. It is older, slightly
    misaligned and blurry: use it only for WHAT exists (rows, stall counts, wedge types, stripe direction)
    and for paint hidden under cars in the photo, never for exact position.
Tick labels on A and B are photo pixel coordinates. Judge ONLY the overlay inside the dashed white box
(the region "{label}"); other overlay lines near the edges belong to neighbours.

Four checks. Each is true only if you looked and it holds:
 1 lines_on_paint: every painted line visible in A inside the box has an overlay line lying on it (not
   beside it, not half a stall along from it). Compare line by line; a consistent offset is a failure.
 2 wedges: every striped wedge/zone in the box has the same shape as the painted one in A (same outline
   edges, same kind of shape) and its corners join the end of its row. True if the box has no wedge
   in A, B or C.
 3 matches_aerial: the overlay shows the rows, the number of stalls and the wedge kinds that C shows.
 4 nothing_extra: no overlay line sits on visibly bare pavement in A. A line over a car, truck, tree or
   shadow that C supports is fine.
Be strict: this overlay will guide repainting, so a wrong line is worse than a missing one. But do not
fail it for faded paint, for lines hidden under vehicles, or for anything outside the dashed box.

Answer with one JSON object only:
{{"verdict":"pass" or "fail","checks":{{"lines_on_paint":bool,"wedges":bool,"matches_aerial":bool,"nothing_extra":bool}},
 "failures":[{{"kind":one of {kinds},"photo_px":[x,y],"move_px":[dx,dy] or null,"what":"short reason"}}],
 "confidence":"high|medium|low"}}
"verdict" is "pass" only when all four checks are true. Every failure names its location in photo pixel
coordinates read from the ticks. "move_px" is how far the overlay there would have to move to sit on the
paint (null if moving would not fix it).'''


def draw(canvas, prims, hmat, offset=(0, 0), scale=1., width=2):
    """Antialiased overlay strokes of projected primitives onto a BGR canvas."""
    for p in prims:
        q = tf(hmat, p['pts'])
        if not np.isfinite(q).all(): continue
        q = np.rint(((q - offset) * scale) * 8).astype(np.int32)
        if np.abs(q).max() > 2 ** 28: continue
        col = COLORS[p['cls']]
        cv.polylines(canvas, [q], bool(p['closed']) and not p.get('open'), col, width if p['cls'] != 'stripe' else max(1, width - 1),
                     cv.LINE_AA, shift=3)


def region_box(prims, hmat, shape, margin=.18, min_side=260):
    q = np.vstack([tf(hmat, p['pts']) for p in prims]); q = q[np.isfinite(q).all(axis=1)]
    h, w = shape[:2]
    q = q[(q[:, 0] > -w) & (q[:, 0] < 2 * w) & (q[:, 1] > -h) & (q[:, 1] < 2 * h)]
    lo, hi = q.min(axis=0), q.max(axis=0)
    inner = [max(0, lo[0]), max(0, lo[1]), min(w, hi[0]), min(h, hi[1])]
    pad = np.maximum((hi - lo) * margin, 40); size = np.maximum(hi - lo + 2 * pad, min_side); c = (lo + hi) / 2
    box = [int(max(0, c[0] - size[0] / 2)), int(max(0, c[1] - size[1] / 2)), int(min(w, c[0] + size[0] / 2)), int(min(h, c[1] + size[1] / 2))]
    return box, [int(v) for v in inner]


def ticks(img, box, scale):
    x0, y0, x1, y1 = box; span = max(x1 - x0, y1 - y0)
    step = next(s for s in (20, 50, 100, 200, 500, 1000) if span / s <= 12)
    for x in range((x0 // step + 1) * step, x1, step):
        u = int((x - x0) * scale); cv.line(img, (u, 0), (u, 12), (255, 0, 255), 1)
        cv.putText(img, str(x), (u + 2, 24), cv.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 3); cv.putText(img, str(x), (u + 2, 24), cv.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1)
    for y in range((y0 // step + 1) * step, y1, step):
        v = int((y - y0) * scale); cv.line(img, (0, v), (12, v), (255, 255, 0), 1)
        cv.putText(img, str(y), (14, v + 4), cv.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 3); cv.putText(img, str(y), (14, v + 4), cv.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1)


def card(site, all_prims, hmats, box, inner, overhead=None, aerial_to_photo=None, target=900):
    """Three-panel card (photo | overlay | aerial warped to the photo view). Returns BGR image."""
    x0, y0, x1, y1 = box
    scale = float(np.clip(target / max(1, x1 - x0), .5, 4.))
    size = (int((x1 - x0) * scale), int((y1 - y0) * scale))
    a = cv.resize(site.base[y0:y1, x0:x1], size, interpolation=cv.INTER_CUBIC if scale > 1 else cv.INTER_AREA)
    b = a.copy()
    lay = np.zeros_like(b)
    for prims, hm in zip(all_prims, hmats):
        draw(lay, prims, hm, (x0, y0), scale, 2)
    lot = cv.resize(site.lot[y0:y1, x0:x1].astype(np.uint8), size, interpolation=cv.INTER_NEAREST) > 0
    m = (lay.sum(axis=2) > 0) & lot
    b[m] = lay[m]
    if overhead is not None:
        t = np.diag([scale, scale, 1.]) @ np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.]]) @ aerial_to_photo
        c = cv.warpPerspective(overhead, t, size, flags=cv.INTER_LINEAR)
    else:
        c = np.full_like(a, 60); cv.putText(c, 'no aerial', (20, 40), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    for img in (a, b):
        ticks(img, box, scale)
    r = [int((inner[0] - x0) * scale), int((inner[1] - y0) * scale), int((inner[2] - x0) * scale), int((inner[3] - y0) * scale)]
    for img in (a, b, c):
        for k in range(r[0], r[2], 16): cv.line(img, (k, r[1]), (min(k + 8, r[2]), r[1]), (255, 255, 255), 1); cv.line(img, (k, r[3]), (min(k + 8, r[2]), r[3]), (255, 255, 255), 1)
        for k in range(r[1], r[3], 16): cv.line(img, (r[0], k), (r[0], min(k + 8, r[3])), (255, 255, 255), 1); cv.line(img, (r[2], k), (r[2], min(k + 8, r[3])), (255, 255, 255), 1)
    for img, name in ((a, 'A photo'), (b, 'B overlay'), (c, 'C aerial')):
        cv.putText(img, name, (20, size[1] - 14), cv.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 4); cv.putText(img, name, (20, size[1] - 14), cv.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
    gap = np.full((size[1], 8, 3), 30, np.uint8)
    return np.hstack([a, gap, b, gap, c]), np.hstack([a, gap, b])


class Judge:
    def __init__(self, temp, limit=200, workers=4, effort='medium', timeout=300):
        self.temp = Path(temp); self.temp.mkdir(parents=True, exist_ok=True)
        self.codex = Codex(self.temp, vision_limit=limit, generation_limit=0, ephemeral=True,
                           reasoning_effort=effort, vision_timeout=timeout)
        self.workers = workers; self.calls = 0; self.errors = 0

    def ask(self, items):
        """items: list of dict(key, label, image(BGR)). Returns answers in order."""
        def one(it):
            folder = self.temp / it['key']; folder.mkdir(parents=True, exist_ok=True)
            path = folder / 'card.jpg'; cv.imwrite(str(path), it['image'], [cv.IMWRITE_JPEG_QUALITY, 90])
            value, receipt = self.codex.vision(folder, [path], QUESTION.format(label=it['label'], kinds=list(KINDS)))
            if not value or 'verdict' not in value:   # one retry in a fresh folder
                folder = self.temp / (it['key'] + '-retry'); folder.mkdir(parents=True, exist_ok=True)
                cv.imwrite(str(folder / 'card.jpg'), it['image'], [cv.IMWRITE_JPEG_QUALITY, 90])
                value, receipt = self.codex.vision(folder, [folder / 'card.jpg'], QUESTION.format(label=it['label'], kinds=list(KINDS)))
            ok = bool(value) and value.get('verdict') in ('pass', 'fail')
            return dict(answer=value if ok else None, error=None if ok else (receipt.get('error') or 'no verdict'))
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            out = list(pool.map(one, items))
        self.calls += len(items); self.errors += sum(o['answer'] is None for o in out)
        return out
