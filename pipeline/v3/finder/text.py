"""Text and logo regions: compare glyph shapes, not just what OCR reads.

Word boxes come from Tesseract (the system ``tesseract`` binary already on this machine) run on
the original and on the final (small photos read enlarged). Only words Tesseract finds are
compared; on aerial photos it reads few sign words, so most letters go unchecked. Inside each box both images are contrast-normalised (polarity
free, so dark-on-light and light-on-dark compare), aligned by a small shift search, and the
original's glyphs (connected components) are compared one by one with the final's. A glyph that
no longer matches while the rest of the word does is a changed letter; a word that no longer
matches at all is smeared text; a word the final shows where the original has no matching
glyphs is invented text. OCR strings are recorded as evidence only: OCR agreement never passes
a word on its own.
"""
from __future__ import annotations

import csv
import io
import subprocess
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np

from .common import blur, box_iou, box_overlap, box_area, clip_box, upx
from .scene import Pair


OCR_LONG_SIDE = 4096   # small photos are read enlarged to this long side (sign letters are tiny)


def ocr_words(bgr: np.ndarray, conf: float, timeout: int = 900) -> list[dict]:
    """Word boxes with confidence; empty if tesseract is missing or times out."""
    k = max(1.0, OCR_LONG_SIDE / max(bgr.shape[:2]))
    big = cv.resize(bgr, None, fx=k, fy=k, interpolation=cv.INTER_CUBIC) if k > 1.05 else bgr
    words = _ocr(big, conf, timeout)
    if big is not bgr:
        for wd in words:
            wd['box'] = [int(round(v / k)) for v in wd['box']]
        words = [wd for wd in words if wd['box'][2] - wd['box'][0] >= 4 and wd['box'][3] - wd['box'][1] >= 4]
    return words


def _ocr(bgr: np.ndarray, conf: float, timeout: int) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / 'in.png'
        cv.imwrite(str(p), bgr)
        try:
            run = subprocess.run(['tesseract', str(p), 'stdout', '--psm', '11', 'tsv'], capture_output=True,
                                 timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            return []
    words = []
    for row in csv.DictReader(io.StringIO(run.stdout.decode(errors='replace')), delimiter='\t'):
        try:
            c = float(row['conf'])
        except (KeyError, ValueError):
            continue
        txt = (row.get('text') or '').strip()
        alnum = sum(ch.isalnum() for ch in txt)
        if c < conf or alnum < 2:
            continue
        x, y, w, h = (int(row[k]) for k in ('left', 'top', 'width', 'height'))
        if w < 4 or h < 4:
            continue
        words.append(dict(text=txt, conf=c, box=[x, y, x + w, y + h]))
    return words


def norm(L: np.ndarray, h: float) -> np.ndarray:
    z = L - blur(L, max(2.0, 1.5 * h))
    return z / (z.std() + 1e-6)


def glyph_compare(pair: Pair, box, other: str = 'F') -> dict | None:
    """Per-glyph agreement of the original's word with the compared image's (or the reverse)."""
    u = pair.u
    x0, y0, x1, y1 = box
    hgt = y1 - y0
    pad = max(3, int(0.4 * hgt))
    shift = max(1, int(round(2 * u)))
    X0, Y0, X1, Y1 = clip_box([x0 - pad - shift, y0 - pad - shift, x1 + pad + shift, y1 + pad + shift], pair.LO.shape)
    src = pair.LO if other == 'F' else pair.LF
    dst = pair.LF if other == 'F' else pair.LO
    a = norm(src[Y0:Y1, X0:X1], hgt)
    b = norm(dst[Y0:Y1, X0:X1], hgt)
    if a.shape[0] < 6 or a.shape[1] < 6:
        return None
    # glyph polarity of the source: the minority side of Otsu on the normalised crop
    core = a[shift:-shift or None, shift:-shift or None]
    a8 = np.clip(core * 40 + 128, 0, 255).astype(np.uint8)
    t, _ = cv.threshold(a8, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    bright = a8 > t
    pol = 1 if bright.mean() < 0.5 else -1
    ga = (pol * core) > (pol * ((t - 128) / 40.0))
    best = (-2.0, 0, 0, 1)
    H, W = core.shape
    for dy in range(-shift, shift + 1):
        for dx in range(-shift, shift + 1):
            bb = b[shift + dy:shift + dy + H, shift + dx:shift + dx + W]
            for sgn in (1, -1):
                c = float((core * sgn * bb).mean())
                if c > best[0]:
                    best = (c, dx, dy, sgn)
    c, dx, dy, sgn = best
    bb = sgn * b[shift + dy:shift + dy + H, shift + dx:shift + dx + W]
    b8 = np.clip(pol * bb * 40 + 128, 0, 255).astype(np.uint8)
    tb, _ = cv.threshold(b8, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    gb = b8 > tb
    n, lab, stats, _ = cv.connectedComponentsWithStats(ga.astype(np.uint8), connectivity=8)
    glyphs = []
    k1 = np.ones((3, 3), np.uint8)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 6 or h < 0.25 * hgt or h > 1.6 * hgt:
            continue
        sl = (slice(max(0, y - 1), y + h + 1), slice(max(0, x - 1), x + w + 1))
        g = lab[sl] == i
        gd = cv.dilate(g.astype(np.uint8), k1) > 0
        fb = gb[sl]
        fd = cv.dilate(fb.astype(np.uint8), k1) > 0
        near = cv.dilate(g.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        cover = (g & fd).sum() / max(1, g.sum())
        extra = (fb & ~gd & near).sum() / max(1, g.sum())
        # shape agreement without slack: intersection over union of the glyph and the other
        # image's ink next to it (a different letter of the same size overlaps only in part)
        iou = (g & fb).sum() / max(1, (g | (fb & near)).sum())
        score = float(min(cover, 1.0 - min(1.0, extra), iou / 0.8))
        glyphs.append(dict(box=[int(X0 + shift + x), int(Y0 + shift + y), int(X0 + shift + x + w), int(Y0 + shift + y + h)],
                           score=score, cover=float(cover), extra=float(extra), area=int(area)))
    if not glyphs:
        return None
    word = float(np.average([g['score'] for g in glyphs], weights=[g['area'] for g in glyphs]))
    return dict(corr=c, shift=[dx, dy], polarity=sgn, word=word, glyphs=glyphs,
                worst=min(glyphs, key=lambda g: g['score']))


def real_word(pair: Pair, w: dict) -> bool:
    """A word worth comparing: at least three letters or digits, mostly letters or digits, and
    not read off the sky or foliage (OCR finds 'words' in branches against the sky)."""
    txt = w['text']
    alnum = sum(ch.isalnum() for ch in txt)
    if alnum < 3 or alnum < 0.75 * len(txt):
        return False
    x0, y0, x1, y1 = w['box']
    if x1 <= x0 or y1 <= y0 or float(pair.sky()[y0:y1, x0:x1].mean()) >= 0.2:
        return False
    # letters sit on a plain panel: the ring around the word is much smoother than the word
    # (OCR also 'reads' gravel, bark and foliage, whose surroundings are just as busy)
    e = pair.energy('O', 'fine')
    h, w_ = e.shape
    pad = max(2, int(0.5 * (y1 - y0)))
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(w_, x1 + pad), min(h, y1 + pad)
    ring = np.ones((Y1 - Y0, X1 - X0), bool)
    ring[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    inside = float(np.median(e[y0:y1, x0:x1]))
    return bool(ring.any()) and float(np.median(e[Y0:Y1, X0:X1][ring])) < 0.5 * inside


def changes(pair: Pair, words_o: list[dict], words_f: list[dict]) -> list[dict]:
    s = pair.s
    out = []
    words_o = [w for w in words_o if real_word(pair, w)]
    words_f = [w for w in words_f if real_word(pair, w)]
    for w in words_o:
        g = glyph_compare(pair, w['box'], 'F')
        if g is None:
            continue
        twin = max(words_f, key=lambda v: box_iou(v['box'], w['box']), default=None)
        twin = twin if twin is not None and box_iou(twin['box'], w['box']) > 0.3 else None
        rec = dict(box=w['box'], text_o=w['text'], text_f=twin['text'] if twin else None, conf=w['conf'], source=w.get('source', 'ocr'),
                   word=g['word'], worst=g['worst']['score'], worst_box=g['worst']['box'], corr=g['corr'],
                   glyphs=len(g['glyphs']))
        if len(g['glyphs']) < 3:
            continue
        if g['word'] < s['text_word_iou'] * 0.6:
            rec['kind'] = 'text smeared'
            out.append(rec)
        elif (len(g['glyphs']) >= 2 and g['worst']['score'] < s['text_glyph_iou'] and g['word'] >= s['text_word_iou']
              and g['worst']['score'] < np.median([x['score'] for x in g['glyphs']]) - s['text_glyph_drop']):
            rec['kind'] = 'letter changed'
            out.append(rec)
    for w in words_f:
        if any(box_overlap(w['box'], v['box']) > 0.3 * box_area(w['box']) for v in words_o):
            continue
        g = glyph_compare(pair, w['box'], 'O')
        if g is None:
            continue
        if len(g['glyphs']) < 3:
            continue
        if g['word'] < s['text_word_iou'] * 0.6:
            out.append(dict(box=w['box'], text_o=None, text_f=w['text'], conf=w['conf'], word=g['word'],
                            worst=g['worst']['score'], worst_box=g['worst']['box'], corr=g['corr'],
                            glyphs=len(g['glyphs']), kind='text invented'))
    return out
