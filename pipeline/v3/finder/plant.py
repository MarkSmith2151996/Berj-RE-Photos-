"""Calibration: plant known faults and harmless edits into real finals and see what is found.

    python -m pipeline.v3.finder.plant --manifest M.json --base DIR --out DIR [--only NAME ...]
        [--settings S.json] [--wrap "run-capped 6G"] [--jobs 3] [--score-only]

For every practice photo (``set == "practice"`` in the manifest) whose base run exists in
``--base/<slug>`` (original vs real final), two new finals are made:

* ``planted.png``: the real final plus nine faults, each at a place picked from the photo's own
  inventories (never from coordinates): an erased lamp head, a cut pole, a removed post, brick
  pasted over a box, one changed letter, a smeared patch, an added glow, a removed car left
  behind (pasted back from the original) and a square tone seam.
* ``harmless.png``: the real final relit (gain and a gentle gradient), one parked car removed
  cleanly (filled from the ground next to it), and lit windows darkened.

Each is run through the finder (original vs planted, original vs harmless) with the same
settings. A planted fault counts as caught when a finding of an expected class lies on it; a
harmless edit counts as flagged when a finding that the base run did not have lies on it (or,
for the relight, anywhere). Results go to ``--out/calibration.json``.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from . import structure
from .batch import slug
from .common import box_iou, dilate, hsv, dump, grow_box, image, load, sha, unit, upx, write
from .scene import Pair
from .settings import load as load_settings

EXPECT = {
    'erased lamp head': {'lost'},
    'cut pole': {'lost'},
    'removed post': {'lost'},
    'brick over a box': {'invented'},
    'changed letter': {'invented'},
    'smeared patch': {'smeared'},
    'added glow': {'halo'},
    'car left behind': {'left_behind'},
    'square seam': {'left_behind', 'invented'},
}


# ------------------------------------------------------------------------------- place picking
class Places:
    """Keeps planted places apart (one fault never lands on another or on a base finding)."""

    def __init__(self, shape, u, taken: list[list[int]]):
        self.shape, self.u = shape, u
        self.taken = [list(b) for b in taken]

    def free(self, box, gap_units=12) -> bool:
        g = grow_box(box, gap_units * self.u, self.shape)
        return all(box_iou(g, t) == 0 and not _overlap(g, t) for t in self.taken)

    def take(self, box):
        self.taken.append([int(v) for v in box])


def _overlap(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _segment_box(seg, pad):
    x0, y0, x1, y1 = seg
    return [int(min(x0, x1) - pad), int(min(y0, y1) - pad), int(max(x0, x1) + pad), int(max(y0, y1) + pad)]


def _in_final(pair: Pair, box, need: float = 0.5) -> bool:
    """The thing at ``box`` is still in the final (medium detail lines up with the original)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    a = pair.band('O', 'medium')[y0:y1, x0:x1].ravel()
    b = pair.band('F', 'medium')[y0:y1, x0:x1].ravel()
    if a.size < 12:
        return False
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return d > 1e-9 and float((a * b).sum() / d) >= need


def _inpaint(F, mask, u):
    return cv.inpaint(F, mask.astype(np.uint8), max(3, int(3 * u)), cv.INPAINT_TELEA)


def _fill_across(F, box, u):
    """Fill a box row by row from just left and right of it (an upright thing is cut or taken
    away; nothing above or below it is carried into the gap), with the ground's own grain."""
    x0, y0, x1, y1 = box
    h, w = F.shape[:2]
    g = max(2, int(round(2 * u)))
    if x0 - g < 0 or x1 + g > w:
        return F
    out = F.copy()
    left = F[y0:y1, x0 - g:x0].astype(np.float32).mean(axis=1)
    right = F[y0:y1, x1:x1 + g].astype(np.float32).mean(axis=1)
    t = (np.arange(x1 - x0, dtype=np.float32) + 0.5) / max(1, x1 - x0)
    fill = left[:, None, :] * (1 - t)[None, :, None] + right[:, None, :] * t[None, :, None]
    side = np.concatenate([F[y0:y1, x0 - g:x0], F[y0:y1, x1:x1 + g]], axis=1).astype(np.float32)
    grain = float(np.std(side - side.mean(axis=1, keepdims=True)))
    rng = np.random.default_rng(x0 * 7919 + y0)
    fill += rng.normal(0, grain * 0.7, fill.shape[:2])[..., None]
    out[y0:y1, x0:x1] = np.clip(fill, 0, 255).astype(np.uint8)
    return out


def _brick(h, w, u, tone):
    """Procedural brick: courses of red-brown bricks with lighter mortar joints."""
    bh, bw = max(3, int(round(2.2 * u))), max(6, int(round(5.5 * u)))
    yy, xx = np.mgrid[0:h, 0:w]
    course = yy // bh
    off = (course % 2) * (bw // 2)
    mortar = ((yy % bh) == 0) | (((xx + off) % bw) == 0)
    base = np.array([62, 78, 150], np.float32) * tone
    out = np.empty((h, w, 3), np.float32)
    out[:] = base
    jitter = ((course * 7 + (xx + off) // bw * 13) % 9 - 4).astype(np.float32) * 3
    out += jitter[..., None]
    out[mortar] = np.array([170, 175, 180], np.float32) * tone
    return np.clip(out, 0, 255).astype(np.uint8)


def plant_faults(pair: Pair, zone: np.ndarray, base: dict, det_o: list[dict], words: list[dict]) -> tuple[np.ndarray, list[dict]]:
    u, s = pair.u, pair.s
    F = pair.F.copy()
    h, w = F.shape[:2]
    places = Places((h, w), u, [f['box'] for f in base['findings']])
    planted: list[dict] = []
    sky = pair.sky()
    pav = pair.pavement('F') | pair.pavement('O')
    objects = base['stats'].get('objects', [])
    obj_boxes = [o['box'] for o in objects]

    def clear_of_objects(box):
        g = grow_box(box, 4 * u, (h, w))
        return not any(_overlap(g, b) for b in obj_boxes)

    def add(kind, box, how):
        places.take(box)
        planted.append(dict(kind=kind, box=[int(v) for v in box], expect=sorted(EXPECT[kind]), how=how))

    # inventories from the original. Lit glass and lit walls are left out (the finder does not
    # read lost structure there, because relighting changes them on purpose), except around lamps.
    lit_off = pair.lit_areas() & ~pair.lamp_zone()
    word_boxes = [grow_box(wd['box'], 2 * u, (h, w)) for wd in words]
    lines = structure.edge_gaps(pair, 'O', zone, pair.blind())
    segs, thin, usable, paint = lines['seg_lines'], lines['seg_thin'], lines['seg_usable'], lines['seg_paint']
    d = segs[:, 2:] - segs[:, :2] if len(segs) else np.zeros((0, 2))
    length = np.hypot(d[:, 0], d[:, 1]) if len(segs) else np.zeros(0)
    upright = np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1]) + 1e-6)) < 20 if len(segs) else np.zeros(0, bool)
    order = np.argsort(-length) if len(segs) else []
    contrast = lines['seg_contrast']

    # 1. erased lamp head
    for lm in sorted(pair.lamps(), key=lambda m: -m['area']):
        b = lm['box']
        cx, cy = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
        if zone[cy, cx] or pav[cy, cx] or sky[cy, cx] or any(_overlap(b, wb) for wb in word_boxes):
            continue
        gb = grow_box(b, 4 * u, (h, w))
        if sky[gb[1]:gb[3], gb[0]:gb[2]].any():
            continue      # a lamp against the sky is cut off by the sky mask: only part of it is known
        size = max(b[2] - b[0], b[3] - b[1])
        # a lit lamp glows at dusk: the ring around it is brighter than the ring beyond (a white
        # speck of litter on the ground is bright but does not light its surroundings)
        r1, r2 = int(size + 3 * u), int(3 * size + 8 * u)
        X0, Y0, X1, Y1 = max(0, cx - r2), max(0, cy - r2), min(w, cx + r2), min(h, cy + r2)
        yy, xx = np.mgrid[Y0:Y1, X0:X1]
        dd = np.hypot(xx - cx, yy - cy)
        LOw = pair.LO[Y0:Y1, X0:X1]
        near_ring, far_ring = LOw[(dd >= size / 2 + 2 * u) & (dd < r1)], LOw[(dd >= r1 + 2 * u) & (dd < r2)]
        if not near_ring.size or not far_ring.size or float(np.median(near_ring) - np.median(far_ring)) < np.log(1.15):
            continue
        box = grow_box(b, 0.6 * size + 4 * u, (h, w))      # the whole head around the lit core
        if not places.free(box) or not _in_final(pair, box):
            continue
        m = np.zeros((h, w), bool)
        m[box[1]:box[3], box[0]:box[2]] = True
        F = _inpaint(F, m, u)
        add('erased lamp head', box, 'inpainted the whole lamp head (lit core plus housing) from its surroundings')
        break

    # 2. cut pole: the longest thin upright line; a band across its middle is filled in
    for i in order:
        if not (thin[i] and upright[i] and usable[i] and not paint[i] and length[i] >= 30 * u and contrast[i] >= 0.2):
            continue
        x0, y0, x1, y1 = segs[i]
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        box = [int(mx - 7 * u), int(my - 6 * u), int(mx + 7 * u) + 1, int(my + 6 * u)]
        if (zone[int(my), int(mx)] or lit_off[int(my), int(mx)] or any(_overlap(_segment_box(segs[i], 2 * u), wb) for wb in word_boxes)
                or not places.free(_segment_box(segs[i], 2 * u)) or not _in_final(pair, box)):
            continue
        F = _fill_across(F, box, u)
        add('cut pole', box, 'filled a 12-unit band across the middle of a thin upright line from its left and right sides')
        break

    # 3. removed post: a short thin upright line, filled in completely
    for i in order[::-1]:
        if not (thin[i] and upright[i] and usable[i] and not paint[i] and 10 * u <= length[i] <= 30 * u and contrast[i] >= 0.25):
            continue
        box = _segment_box(segs[i], 3 * u)
        cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        foot = int(max(segs[i][1], segs[i][3]) + 3 * u)
        standing = 0 <= foot < h and pav[foot, int((segs[i][0] + segs[i][2]) / 2)]   # it stands on open ground
        # and stands alone (a letter stroke has other strokes around it; a post only its own other edge)
        g8 = grow_box(box, 8 * u, (h, w))
        mids = (segs[:, :2] + segs[:, 2:]) / 2
        near = ((mids[:, 0] >= g8[0]) & (mids[:, 0] <= g8[2]) & (mids[:, 1] >= g8[1]) & (mids[:, 1] <= g8[3])
                & (length >= 5 * u))
        if int(near.sum()) - 1 > 1:
            continue      # a letter stroke or a siding groove has neighbours; a post has only its other edge
        # a post ends: no other upright line carries on above its top or below its foot (a groove
        # of siding or a long pole broken into pieces by the line finder does)
        top, bot = min(segs[i][1], segs[i][3]), max(segs[i][1], segs[i][3])
        mx_i = (segs[i][0] + segs[i][2]) / 2
        cont = (upright & (np.abs(mids[:, 0] - mx_i) <= 3 * u)
                & (((np.minimum(segs[:, 1], segs[:, 3]) >= bot - 2 * u) & (np.minimum(segs[:, 1], segs[:, 3]) <= bot + 10 * u))
                   | ((np.maximum(segs[:, 1], segs[:, 3]) <= top + 2 * u) & (np.maximum(segs[:, 1], segs[:, 3]) >= top - 10 * u))))
        cont[i] = False
        if cont.any():
            continue
        _, sat, _ = hsv(pair.O[box[1]:box[3], box[0]:box[2]])
        if float(sat.mean()) > 0.3:
            continue      # strongly coloured: a sign letter or logo, not a post
        if (not standing or zone[cy, cx] or sky[cy, cx] or lit_off[cy, cx] or any(_overlap(box, wb) for wb in word_boxes)
                or not places.free(box) or not _in_final(pair, box)):
            continue
        F = _fill_across(F, box, u)
        add('removed post', box, 'filled a whole short thin upright line from its left and right sides')
        break

    # 4. brick over a box: a compact object of the original (not ground, sky or paint)
    bl = [b for b in structure.blobs(pair, 'O') if b['sigma'] >= 4 * u and b['contrast'] >= 0.3]
    for b in sorted(bl, key=lambda b: -b['contrast'] * b['sigma']):
        x, y = b['x'], b['y']
        if zone[y, x] or pav[y, x] or sky[y, x] or lit_off[y, x]:
            continue
        r = max(8 * u, 2.2 * b['sigma'])
        box = [int(x - 1.3 * r), int(y - r), int(x + 1.3 * r), int(y + r)]
        if box[0] < 0 or box[1] < 0 or box[2] > w or box[3] > h or not places.free(box) or not clear_of_objects(box):
            continue
        if lit_off[box[1]:box[3], box[0]:box[2]].mean() > 0.2:
            continue      # not on lit glass (a box is an object, not a shop window)
        gb = grow_box(box, 4 * u, (h, w))
        if sky[gb[1]:gb[3], gb[0]:gb[2]].any() or any(_overlap(box, wb) for wb in word_boxes) or not _in_final(pair, box):
            continue
        ring = F[max(0, box[1] - int(4 * u)):box[3] + int(4 * u), max(0, box[0] - int(4 * u)):box[2] + int(4 * u)]
        tone = float(np.clip(np.median(ring) / 110.0, 0.5, 1.6))
        F[box[1]:box[3], box[0]:box[2]] = _brick(box[3] - box[1], box[2] - box[0], u, tone)
        add('brick over a box', box, 'pasted procedural brick over a compact object')
        break

    # 5. changed letter: the middle glyph of a word OCR reads in the final (the regions the
    # finder compares), redrawn as another letter
    from . import text as text_mod
    regions = [dict(box=wd['box'], text=wd['text'], conf=wd['conf']) for wd in sorted(words, key=lambda w_: -w_['conf'])
               if text_mod.real_word(pair, wd)]
    for wd in regions:
        bx = wd['box']
        cx, cy = (bx[0] + bx[2]) // 2, (bx[1] + bx[3]) // 2
        if zone[cy, cx] or not places.free(bx, 4):
            continue
        gc = text_mod.glyph_compare(pair, bx, 'F')
        if gc is None or len(gc['glyphs']) < 3 or gc['word'] < 0.6:
            continue
        gl = sorted(gc['glyphs'], key=lambda g_: g_['box'][0])[len(gc['glyphs']) // 2]
        g = list(gl['box'])
        if g[2] - g[0] < 3 or g[3] - g[1] < 5:
            continue
        g = [max(0, g[0] - 1), max(0, g[1] - 1), min(w, g[2] + 1), min(h, g[3] + 1)]
        patch = F[g[1]:g[3], g[0]:g[2]].astype(np.float32)
        lum = patch.mean(axis=2)
        border = np.concatenate([F[g[1]:g[3], max(0, g[0] - 2)].reshape(-1, 3), F[g[1]:g[3], min(w - 1, g[2] + 1)].reshape(-1, 3)])
        bg = np.median(border, axis=0)
        bg_l = float(bg.mean())
        ink_dark = abs(float(lum.min()) - bg_l) > abs(float(lum.max()) - bg_l)
        ink = patch.reshape(-1, 3)[np.argmin(lum) if ink_dark else np.argmax(lum)]
        F[g[1]:g[3], g[0]:g[2]] = bg.astype(np.uint8)
        new = 'X'
        scale = max(0.25, (g[3] - g[1]) / 24.0)
        th = max(1, int((g[3] - g[1]) / 7))
        (tw, tth), _ = cv.getTextSize(new, cv.FONT_HERSHEY_SIMPLEX, scale, th)
        org = (int(g[0] + (g[2] - g[0] - tw) / 2), int(g[3] - (g[3] - g[1] - tth) / 2))
        cv.putText(F, new, org, cv.FONT_HERSHEY_SIMPLEX, scale, tuple(int(v) for v in ink), th, cv.LINE_AA)
        what = f"of word {wd['text']!r}" if wd['text'] else 'of a lit sign'
        add('changed letter', g, f'replaced the middle letter {what} with {new!r}')
        break

    # 6. smeared patch: the most detailed structured place outside removals
    T = max(8, int(30 * u))
    e = pair.energy('O', 'medium') + pair.energy('O', 'fine')
    lit = pair.lit_areas()
    best, best_v = None, 0.0
    for y in range(0, h - T, T // 2):
        for x in range(0, w - T, T // 2):
            box = [x, y, x + T, y + T]
            if zone[y:y + T, x:x + T].mean() > 0.02 or sky[y:y + T, x:x + T].mean() > 0.1 or lit[y:y + T, x:x + T].mean() > 0.2:
                continue
            v = float(np.median(e[y:y + T, x:x + T]))
            if v > best_v and places.free(box) and clear_of_objects(box):
                best, best_v = box, v
    if best is not None:
        x0, y0, x1, y1 = best
        F[y0:y1, x0:x1] = cv.GaussianBlur(F[y0:y1, x0:x1], (0, 0), 3 * u)
        add('smeared patch', best, 'Gaussian blur of 3 units over a 30-unit square of the most detailed place')

    # 7. added glow: around a light, a lit sign or a sign word of the original
    # (Berj's halo class is glow around signs, letters and lights: the sources are the original's
    # isolated lamps, its lit sign groups and the word boxes)
    from . import halo as halo_mod
    srcs = [c['box'] for c in halo_mod.candidates(pair, words)]
    for b in srcs:
        cx, cy = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
        R = int(40 * u)
        box = [cx - R, cy - R, cx + R, cy + R]
        if box[0] < 0 or box[1] < 0 or box[2] > w or box[3] > h or zone[cy, cx] or sky[cy, cx] or pav[cy, cx]:
            continue
        if not places.free(grow_box(b, 4 * u, (h, w)), 30):
            continue
        src = np.zeros((2 * R, 2 * R), np.uint8)
        src[b[1] - box[1]:b[3] - box[1], b[0] - box[0]:b[2] - box[0]] = 1
        dist = cv.distanceTransform(1 - src, cv.DIST_L2, 5)
        glow = 0.45 * np.exp(-dist / (9 * u))
        lin = (F[box[1]:box[3], box[0]:box[2]].astype(np.float32) / 255) ** 2.2
        lin = lin + glow[..., None] * np.array([0.75, 0.9, 1.0], np.float32)
        F[box[1]:box[3], box[0]:box[2]] = (np.clip(lin, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        add('added glow', grow_box(b, 10 * u, (h, w)), 'added a warm glow falling off over 9 units around a source')
        break

    # 8. car left behind: a removed car pasted back from the original, matched to the final's light
    removed = [o for o in objects if o.get('status') == 'removed' and o['cls'] in ('car', 'truck') and o['source'] == 'original']
    poly = {f"o{i + 1}": r for i, r in enumerate(det_o)}
    for o in sorted(removed, key=lambda o: -o['area']):
        box = o['box']
        if o['area'] < (8 * u) ** 2 or not places.free(box, 6):
            continue
        r = poly.get(o['id'])
        if r is None:
            continue
        m = np.zeros((h, w), np.uint8)
        for p in (r['polygon'], *r.get('parts', [])):
            cv.fillPoly(m, [np.asarray(p, np.int32).reshape(-1, 2)], 1)
        ring = dilate(m > 0, upx(8, u)) & ~dilate(m > 0, upx(3, u))
        if ring.sum() < 30:
            continue
        gain = (np.median(F[ring].astype(np.float32), axis=0) + 1) / (np.median(pair.O[ring].astype(np.float32), axis=0) + 1)
        car = np.clip(pair.O.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        F[m > 0] = car[m > 0]
        add('car left behind', box, 'pasted a removed car back from the original, matched to the final by gain')
        break

    # 9. square seam: a square of open ground in the final made 15 percent brighter, hard edges
    S = int(40 * u)
    ground = pair.pavement('F') & ~zone & ~dilate(sky, upx(4, u))     # (white cloud is smooth and grey too)
    if S >= 8:
        frac = cv.boxFilter(ground.astype(np.float32), -1, (S, S))
        ys, xs = np.nonzero(frac >= 0.97)
        for k in np.argsort(-frac[ys, xs], kind='stable')[::max(1, len(ys) // 400)]:
            cy, cx = int(ys[k]), int(xs[k])
            box = [cx - S // 2, cy - S // 2, cx + S // 2, cy + S // 2]
            if box[0] < 0 or box[1] < 0 or box[2] > w or box[3] > h or not places.free(box) or not clear_of_objects(box):
                continue
            patch = F[box[1]:box[3], box[0]:box[2]].astype(np.float32) * 1.15
            F[box[1]:box[3], box[0]:box[2]] = np.clip(patch, 0, 255).astype(np.uint8)
            add('square seam', box, 'a 40-unit square of ground made 15 percent brighter with hard edges')
            break
    return F, planted


def harmless_edits(pair: Pair, zone: np.ndarray, base: dict, det_f: list[dict]) -> tuple[np.ndarray, list[dict]]:
    u = pair.u
    F = pair.F.copy()
    h, w = F.shape[:2]
    edits: list[dict] = []
    objects = base['stats'].get('objects', [])
    pav = pair.pavement('F')
    # a kept car is itself a (low) base finding; only other findings keep the edit away
    places = Places((h, w), u, [f['box'] for f in base['findings'] if f['cls'] != 'left_behind'])
    # clean removal of one parked car the final kept: fill from the ground beside it
    kept = [o for o in objects if o['status'] == 'kept' and o['cls'] == 'car' and o['source'] == 'original']
    poly_f = det_f
    for o in sorted(kept, key=lambda o: -o['area']):
        bx = o['box']
        bw, bh = bx[2] - bx[0], bx[3] - bx[1]
        if o['area'] < (8 * u) ** 2 or not places.free(bx, 4):
            continue
        # the outline from the final's detections that overlaps this car the most
        best = max(poly_f, key=lambda r: box_iou(r['box'], bx), default=None)
        if best is None or box_iou(best['box'], bx) < 0.3:
            continue
        m = np.zeros((h, w), np.uint8)
        for p in (best['polygon'], *best.get('parts', [])):
            cv.fillPoly(m, [np.asarray(p, np.int32).reshape(-1, 2)], 1)
        m = dilate(m > 0, upx(3, u))
        # fill from the surroundings, then give it the ground's own grain (a clean removal)
        filled = _inpaint(F, m, u).astype(np.float32)
        ring = dilate(m, upx(6, u)) & ~dilate(m, upx(2, u))
        hi = F.astype(np.float32) - cv.GaussianBlur(F.astype(np.float32), (0, 0), max(1.0, 1.5 * u))
        sd = hi[ring].std(axis=0) if ring.sum() > 30 else np.zeros(3, np.float32)
        grain = np.random.default_rng(int(m.sum())).normal(0, 1, F.shape[:2]).astype(np.float32)
        grain = cv.GaussianBlur(grain, (0, 0), max(0.5, 0.6 * u))
        grain /= grain.std() + 1e-6
        filled += grain[..., None] * sd[None, None, :]
        a = cv.GaussianBlur(m.astype(np.float32), (0, 0), max(1.0, 1.0 * u))[..., None]
        F = np.clip(F.astype(np.float32) * (1 - a) + filled * a, 0, 255).astype(np.uint8)
        places.take(bx)
        edits.append(dict(kind='car removed cleanly', box=[int(v) for v in grow_box(bx, 3 * u, (h, w))],
                          how='filled from its surroundings with the ground grain added back, feathered edge'))
        break
    # darker windows: lit glass of the original that the final already darkened, darker again
    drop = pair.LO - pair.LF
    lit = pair.lit_areas() & ~zone & (drop - np.median(drop) > np.log(1.5))
    lit = cv.morphologyEx(lit.astype(np.uint8), cv.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    n, lab, stats, _ = cv.connectedComponentsWithStats(lit.astype(np.uint8), connectivity=8)
    ground = pair.pavement('O') | pair.pavement('F')
    lamp_labels = set()
    for lm in pair.lamps():
        b = lm['box']
        lamp_labels |= set(np.unique(lab[b[1]:b[3], b[0]:b[2]]).tolist())
    # storefront glass: the largest window-shaped darkened areas (signs and lamps are smaller)
    big = [i for i in range(1, n) if stats[i][4] >= (10 * u) ** 2 and max(stats[i][2], stats[i][3]) <= 300 * u
           and stats[i][4] >= 0.4 * stats[i][2] * stats[i][3] and ground[lab == i].mean() < 0.2 and i not in lamp_labels]
    big = sorted(big, key=lambda i: -stats[i][4])[:8]
    if big:
        m = np.isin(lab, big)
        a = cv.GaussianBlur(m.astype(np.float32), (0, 0), max(0.7, 0.7 * u))[..., None]
        lin = (F.astype(np.float32) / 255) ** 2.2
        F = ((np.clip(lin * (1 - 0.4 * a), 0, 1)) ** (1 / 2.2) * 255).astype(np.uint8)
        for i in big:
            x, y, ww, hh, _ = stats[i]
            edits.append(dict(kind='windows darkened', box=[int(x), int(y), int(x + ww), int(y + hh)],
                              how='glass the final already darkened, 40 percent darker again in linear light'))
    # relight: gain plus a gentle left-to-right gradient, whole frame
    lin = (F.astype(np.float32) / 255) ** 2.2
    ramp = np.linspace(0.92, 1.12, w, dtype=np.float32)[None, :, None]
    F = (np.clip(lin * 1.08 * ramp, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    edits.append(dict(kind='relit', box=[0, 0, w, h], how='linear gain 1.08 times a 0.92-1.12 left-to-right ramp'))
    return F, edits


# --------------------------------------------------------------------------------- scoring
def same(f: dict, g: dict, u: float) -> bool:
    if f['cls'] != g['cls']:
        return False
    a = grow_box(f['box'], 4 * u, (10 ** 9, 10 ** 9))
    return _overlap(a, g['box'])


def on(f: dict, box, u: float) -> bool:
    return _overlap(grow_box(box, 2 * u, (10 ** 9, 10 ** 9)), f['box'])


def score_photo(base: dict, planted_doc: dict | None, planted: list[dict], harmless_doc: dict | None,
                edits: list[dict], u: float) -> dict:
    bf = base['findings']
    out = dict(planted=[], harmless=[])
    if planted_doc is not None:
        new = [f for f in planted_doc['findings'] if not any(same(f, g, u) for g in bf)]
        for p in planted:
            hits = [f for f in new if on(f, p['box'], u)]
            good = [f for f in hits if f['cls'] in p['expect']]
            out['planted'].append(dict(p, caught=bool(good), wrong_class=bool(hits) and not good,
                                       hits=[dict(id=f['id'], cls=f['cls'], kind=f['kind'], score=round(f['rank_score'], 3),
                                                  severity=f['severity'], measured=f['measured']) for f in hits]))
        out['planted_new_elsewhere'] = [dict(id=f['id'], cls=f['cls'], kind=f['kind'], box=f['box'], score=round(f['rank_score'], 3))
                                        for f in new if not any(on(f, p['box'], u) for p in planted)]
    if harmless_doc is not None:
        new = [f for f in harmless_doc['findings'] if not any(same(f, g, u) for g in bf)]
        local = [e for e in edits if e['kind'] != 'relit']
        for e in local:
            hits = [f for f in new if on(f, e['box'], u)]
            out['harmless'].append(dict(e, flagged=bool(hits), hits=[dict(id=f['id'], cls=f['cls'], kind=f['kind'],
                                                                          score=round(f['rank_score'], 3), severity=f['severity'],
                                                                          measured=f['measured']) for f in hits]))
        rest = [f for f in new if not any(on(f, e['box'], u) for e in local)]
        out['harmless'].append(dict(kind='relit', box=edits[-1]['box'] if edits else None, flagged=bool(rest),
                                    hits=[dict(id=f['id'], cls=f['cls'], kind=f['kind'], box=f['box'], score=round(f['rank_score'], 3),
                                               severity=f['severity'], measured=f['measured']) for f in rest]))
    return out


# ------------------------------------------------------------------------------------ main
def prepare(entry: dict, base_dir: Path, out: Path, s: dict, cache: Path) -> dict | None:
    from .wanted import detect
    base = load(base_dir / 'findings.json')
    dest = out / slug(entry['name'])
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'plan.json').exists() and (dest / 'planted.png').exists() and (dest / 'harmless.png').exists():
        return load(dest / 'plan.json')
    O = image(Path(entry['original']))
    final_file = Path(base['final_used']) if 'final_used' in base else Path(base['final'])
    if not base['registration']['method'].startswith('as is'):
        final_file = base_dir / 'work' / 'registered-final.png'
    F = image(final_file)
    valid = np.ones(O.shape[:2], bool)
    pair = Pair(O, F, valid, s)
    zone = image(base_dir / 'work' / 'removal-zone.png', cv.IMREAD_GRAYSCALE) > 0
    det_o = detect(Path(entry['original']), cache, int(s['detect_tile']))
    det_f = detect(final_file, cache, int(s['detect_tile']))
    from .run import ocr_cached
    words = ocr_cached(final_file, F, cache, s['text_conf'])
    Fp, planted = plant_faults(pair, zone, base, det_o, words)
    write(dest / 'planted.png', Fp)
    pair2 = Pair(O, F, valid, s)
    Fh, edits = harmless_edits(pair2, zone, base, det_f)
    write(dest / 'harmless.png', Fh)
    plan = dict(name=entry['name'], original=entry['original'], base=str(base_dir), planted=planted, harmless=edits, unit=unit(O.shape))
    dump(dest / 'plan.json', plan)
    return plan


def finder(original: str, final: Path, out: Path, a) -> int:
    cmd = [sys.executable, '-m', 'pipeline.v3.finder', '--original', original, '--final', str(final), '--out', str(out)]
    if a.cache:
        cmd += ['--cache', str(a.cache)]
    if a.settings:
        cmd += ['--settings', str(a.settings)]
    if a.wrap:
        cmd = shlex.split(a.wrap) + cmd
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'run.log').open('w') as fh:
        return subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)


def main() -> None:
    ap = argparse.ArgumentParser(prog='python -m pipeline.v3.finder.plant')
    ap.add_argument('--manifest', required=True, type=Path)
    ap.add_argument('--base', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--settings', type=Path)
    ap.add_argument('--cache', type=Path)
    ap.add_argument('--wrap')
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--tag', default='', help='suffix for the run folders (a settings trial)')
    ap.add_argument('--score-only', action='store_true')
    a = ap.parse_args()
    s = load_settings(a.settings)
    entries = [e for e in json.loads(a.manifest.read_text()) if e['set'] == 'practice']
    if a.only:
        entries = [e for e in entries if e['name'] in a.only]
    entries = [e for e in entries if (a.base / slug(e['name']) / 'findings.json').exists()]
    plans = [prepare(e, a.base / slug(e['name']), a.out, s, a.cache or a.out / 'cache') for e in entries]
    jobs = []
    for e, p in zip(entries, plans):
        dest = a.out / slug(e['name'])
        for kind in ('planted', 'harmless'):
            jobs.append((e['original'], dest / f'{kind}.png', dest / f'{kind}{a.tag}'))
    if not a.score_only:
        with ThreadPoolExecutor(max_workers=max(1, min(a.jobs, 3))) as ex:
            list(ex.map(lambda j: finder(j[0], j[1], j[2], a), jobs))
    results = []
    for e, p in zip(entries, plans):
        dest = a.out / slug(e['name'])
        base = load(a.base / slug(e['name']) / 'findings.json')
        pd = dest / f'planted{a.tag}' / 'findings.json'
        hd = dest / f'harmless{a.tag}' / 'findings.json'
        r = score_photo(base, load(pd) if pd.exists() else None, p['planted'], load(hd) if hd.exists() else None,
                        p['harmless'], p['unit'])
        results.append(dict(name=e['name'], **r))
    caught = [x for r in results for x in r['planted'] if x['caught']]
    total = [x for r in results for x in r['planted']]
    flagged = [x for r in results for x in r['harmless'] if x['flagged']]
    htotal = [x for r in results for x in r['harmless']]
    summary = dict(planted=len(total), caught=len(caught), harmless=len(htotal), harmless_flagged=len(flagged),
                   by_kind={k: [sum(1 for r in results for x in r['planted'] if x['kind'] == k and x['caught']),
                                sum(1 for r in results for x in r['planted'] if x['kind'] == k)] for k in EXPECT})
    dump(a.out / f'calibration{a.tag}.json', dict(settings=s, summary=summary, photos=results))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
