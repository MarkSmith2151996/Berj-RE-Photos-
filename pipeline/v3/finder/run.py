"""One photo: align, detect, read text, run every check, attribute each finding to a stage."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np

from . import text, wanted
from .align import align
from .analyze import analyze
from .common import blur, dump, image, load, log_lum, sha, write
from .scene import Pair
from .settings import load as load_settings


def ocr_cached(img_path: Path, img: np.ndarray, cache: Path, conf: float) -> list[dict]:
    key = sha(img_path)[:16] if img_path is not None else None
    out = cache / f'words2-{key}.json' if key else None     # words2: read at OCR_LONG_SIDE
    if out is not None and out.exists():
        return load(out)
    words = text.ocr_words(img, conf)
    if out is not None:
        dump(out, words)
    return words


def describe(L: np.ndarray, box, u: float) -> dict:
    """Local look of one place: band-pass structure inside it and its tone against a ring."""
    h, w = L.shape
    pad = int(12 * u) + 4
    X0, Y0 = max(0, int(box[0]) - pad), max(0, int(box[1]) - pad)
    X1, Y1 = min(w, int(box[2]) + pad), min(h, int(box[3]) + pad)
    win = L[Y0:Y1, X0:X1]
    bp = blur(win, 0.8 * u) - blur(win, 5.0 * u)
    g = int(2 * u) + 1
    x0, y0 = max(0, int(box[0]) - X0 - g), max(0, int(box[1]) - Y0 - g)
    x1, y1 = min(X1 - X0, int(box[2]) - X0 + g), min(Y1 - Y0, int(box[3]) - Y0 + g)
    inner = np.zeros(win.shape, bool)
    inner[y0:y1, x0:x1] = True
    ring = ~inner
    tone = float(np.mean(win[inner]) - np.median(win[ring])) if ring.any() else 0.0
    return dict(band=bp[inner].astype(np.float32), tone=tone)


def distance(a: dict, b: dict) -> float:
    x, y = a['band'] - a['band'].mean(), b['band'] - b['band'].mean()
    d = float(np.sqrt((x * x).sum() * (y * y).sum()))
    c = float((x * y).sum() / d) if d > 1e-9 else 1.0
    return (1.0 - c) + abs(a['tone'] - b['tone']) / 0.3


def run(original: Path, final: Path, out: Path, stages: list[tuple[str, Path]] | None = None,
        settings_path: Path | None = None, cache: Path | None = None) -> dict:
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s = load_settings(settings_path)
    cache = Path(cache) if cache else out / 'cache'
    work = out / 'work'
    O = image(original)
    F, valid, reg = align(original, final, work, s, 'final')
    final_file = Path(final) if reg['method'].startswith('as is') else work / 'registered-final.png'
    times = {'align': round(time.time() - t0, 1)}
    det_o = wanted.detect(Path(original), cache, s['detect_tile'])
    det_f = wanted.detect(final_file, cache, s['detect_tile'])
    times['detect'] = round(time.time() - t0 - sum(times.values()), 1)
    words_o = ocr_cached(Path(original), O, cache, s['text_conf'])
    words_f = ocr_cached(final_file, F, cache, s['text_conf'])
    times['ocr'] = round(time.time() - t0 - sum(times.values()), 1)
    pair = Pair(O, F, valid, s)
    res = analyze(pair, det_o, det_f, words_o, words_f)
    times['analyze'] = round(time.time() - t0 - sum(times.values()), 1)
    u = pair.u
    zone = res.pop('zone')
    write(work / 'removal-zone.png', (zone * 255).astype(np.uint8))
    del pair
    gc.collect()
    # stage attribution: at each finding's place, does the stage image look like the final there
    # (the fault is already in) or like the original (not yet)? A local comparison of structure
    # (band-pass correlation) and tone (the place against its surroundings) per finding.
    LO = log_lum(O, s['log_floor'])
    LF = log_lum(F, s['log_floor'])
    descs_o = [describe(LO, f['box'], u) for f in res['findings']]
    descs_f = [describe(LF, f['box'], u) for f in res['findings']]
    stage_rows = []
    for name, path in stages or []:
        try:
            S, sv, sreg = align(original, path, work, s, name)
        except Exception as exc:  # a stage that cannot be read is recorded, not fatal
            stage_rows.append(dict(stage=name, path=str(path), error=str(exc)))
            continue
        LS = log_lum(S, s['log_floor'])
        marks = []
        for f, do, df in zip(res['findings'], descs_o, descs_f):
            ds = describe(LS, f['box'], u)
            to_f, to_o = distance(ds, df), distance(ds, do)
            marks.append(dict(present=bool(to_f <= to_o), to_final=round(to_f, 3), to_original=round(to_o, 3)))
        stage_rows.append(dict(stage=name, path=str(path), registration=sreg, marks=marks))
        del S, LS
        gc.collect()
    for i, f in enumerate(res['findings']):
        seen = [dict(stage=row['stage'], **row['marks'][i]) for row in stage_rows if 'marks' in row]
        f['stages'] = seen
        first = next((x['stage'] for x in seen if x['present']), None)
        f['first_stage'] = first if first else ('final' if seen else None)
        for k in [k for k in f if k.startswith('_')]:
            f.pop(k)
    doc = dict(original=str(original), final=str(final), final_used=str(final_file), original_sha256=sha(Path(original)), final_sha256=sha(Path(final)),
               shape=list(O.shape[:2]), unit_px=round(u, 4), registration=reg, settings=s,
               stages=[dict(stage=r['stage'], path=r['path'], error=r.get('error'), registration=r.get('registration'))
                       for r in stage_rows],
               detections=dict(original=len(det_o), final=len(det_f)), words=dict(original=len(words_o), final=len(words_f)),
               intended=res['intended'], stats=res['stats'], findings=res['findings'],
               seconds=round(time.time() - t0, 1), times=dict(times, stages=round(time.time() - t0 - sum(times.values()), 1)))
    dump(out / 'findings.json', doc)
    dump(work / 'stage-findings.json', stage_rows)
    return doc
