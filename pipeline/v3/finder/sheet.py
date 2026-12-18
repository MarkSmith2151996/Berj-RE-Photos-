"""Ranked contact sheet and evidence crops (JPG, private output folder only).

Every finding gets a row: original | final | marked, as a native (1:1) crop and as a 4x zoom of
its centre. Rows are in rank order, so the most serious finding is first.
"""
from __future__ import annotations

from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .common import clip_box, image, load, unit, write

PANEL = 300
COLORS = dict(lost=(255, 64, 64), invented=(255, 160, 0), smeared=(64, 160, 255), halo=(255, 0, 255), left_behind=(0, 220, 0))


def font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def windows(box, shape, u: float) -> tuple[list[int], list[int]]:
    """Native window (finding plus context, at least 96 px) and the 4x window around its centre."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * 1.5
    side = max(side, 96)
    native = clip_box([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2], shape)
    z = PANEL / 4                        # shown at PANEL px: a true 4x zoom of the centre
    zoom = clip_box([cx - z / 2, cy - z / 2, cx + z / 2, cy + z / 2], shape)
    return native, zoom


def panel(img: np.ndarray, win, scale_to: int, mark=None, color=(255, 0, 0), nearest=False) -> np.ndarray:
    x0, y0, x1, y1 = win
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return np.zeros((scale_to, scale_to, 3), np.uint8)
    k = scale_to / max(crop.shape[:2])
    interp = cv.INTER_NEAREST if nearest else (cv.INTER_AREA if k < 1 else cv.INTER_CUBIC)
    out = cv.resize(crop, (max(1, round(crop.shape[1] * k)), max(1, round(crop.shape[0] * k))), interpolation=interp)
    canvas = np.full((scale_to, scale_to, 3), 24, np.uint8)
    canvas[:out.shape[0], :out.shape[1]] = out
    if mark is not None:
        mx0, my0, mx1, my1 = mark
        p0 = (int((mx0 - x0) * k), int((my0 - y0) * k))
        p1 = (int((mx1 - x0) * k), int((my1 - y0) * k))
        cv.rectangle(canvas, p0, p1, color[::-1], 2)
    return canvas


def crops(O: np.ndarray, F: np.ndarray, f: dict, u: float) -> dict:
    native, zoom = windows(f['box'], O.shape, u)
    col = COLORS.get(f['cls'], (255, 255, 255))
    nk = min(1.0, PANEL / max(native[2] - native[0], native[3] - native[1]))
    return dict(
        native=[panel(O, native, PANEL), panel(F, native, PANEL), panel(F, native, PANEL, f['box'], col)],
        zoom=[panel(O, zoom, PANEL, nearest=True), panel(F, zoom, PANEL, nearest=True), panel(F, zoom, PANEL, f['box'], col, True)],
        native_window=native, zoom_window=zoom, native_scale=round(nk, 3))


def label(f: dict) -> str:
    m = f.get('measured', {})
    keys = [k for k in ('ratio', 'contrast', 'matched', 'gap_units', 'tiles', 'glow_f', 'lamp_excess', 'structure_corr',
                        'busy', 'darker', 'sigma_units', 'word', 'worst', 'text_o', 'text_f') if k in m]
    meas = ', '.join(f'{k}={m[k]}' for k in keys[:5])
    rv = (f.get('review') or {}).get('verdict')
    return (f"#{f.get('rank', '?')} {f['id']}  {f['cls'].upper()}: {f['kind']}  [{f['severity']}]  score {f['rank_score']:.1f}  "
            f"first stage: {f.get('first_stage')}  box {f['box']}\n{f['check']}: {meas}" + (f"\nreviewer: {rv}" if rv else ''))


def overview(F: np.ndarray, findings: list[dict], width: int) -> np.ndarray:
    k = width / F.shape[1]
    small = cv.resize(F, (width, round(F.shape[0] * k)), interpolation=cv.INTER_AREA)
    im = Image.fromarray(small[..., ::-1])
    d = ImageDraw.Draw(im)
    fn = font(16)
    for f in findings[::-1]:
        b = [int(v * k) for v in f['box']]
        c = COLORS.get(f['cls'], (255, 255, 255))
        d.rectangle(b, outline=c, width=2)
        d.text((b[0] + 2, max(0, b[1] - 16)), str(f.get('rank')), fill=c, font=fn)
    return np.asarray(im)[..., ::-1]


def sheet(original: Path, out: Path, top: int | None = None, name: str = 'contact-sheet.jpg') -> Path:
    out = Path(out)
    doc = load(out / 'findings.json')
    s = doc['settings']
    top = int(top or s.get('sheet_top', 20))
    O = image(Path(original))
    reg = doc['registration']
    F = image(Path(doc['final']) if reg['method'].startswith('as is') else out / 'work/registered-final.png')
    u = unit(O.shape)
    findings = doc['findings'][:top]
    for i, f in enumerate(findings, 1):
        f['rank'] = i
    W = 6 * PANEL + 7 * 6
    head = overview(F, findings, W)
    rows = [head]
    fn = font(15)
    ev = out / 'evidence'
    for f in findings:
        c = crops(O, F, f, u)
        cap = Image.new('RGB', (W, 46), (16, 16, 16))
        ImageDraw.Draw(cap).multiline_text((6, 2), label(f), fill=(235, 235, 235), font=fn)
        strip = np.full((PANEL + 12, W, 3), 16, np.uint8)
        for j, p in enumerate(c['native'] + c['zoom']):
            x = 6 + j * (PANEL + 6)
            strip[6:6 + PANEL, x:x + PANEL] = p
        rows.append(np.asarray(cap)[..., ::-1])
        rows.append(strip)
        fid = f['id']
        write(ev / f'{fid}-native.jpg', np.hstack(c['native']), 90)
        write(ev / f'{fid}-4x.jpg', np.hstack(c['zoom']), 90)
    sheet_img = np.vstack(rows)
    dest = out / name
    write(dest, sheet_img, 85)
    return dest
