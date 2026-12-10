"""Grade traces of the county aerial against ChatGPT's v22 Fraser trace.

    python -m pipeline.v3.lines.v22method.grade --overhead DIR --v22 DIR \
        --trace new=PATH --trace re054=PATH [--out DIR] [--pictures DIR] [--registration FILE] [--vectors-only]

v22 is always included as a trace. --out (default: a new temporary folder) and --pictures must be
outside the repository: they hold aerial-derived data and pictures.

scores.json, registration.json and the pictures show v22 (ids, stripe geometry, the warped overlay).
The tracer's codex session runs with the workspace-write sandbox, which limits writes, not reads: do
not write them next to a live tracer run (e.g. beside its --work folder) while it runs; grade after
the run or into a folder the session is not pointed at. Between rounds the tracer only gets
``score.scores_only`` (numbers, no ids, |angle| and |spacing %| differences only).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np

from . import pictures, register, score, v22

REPO = Path(__file__).resolve().parents[5]


def outside_repo(path: str | Path) -> Path:
    """Resolve a folder and refuse it when it lies inside the repository."""
    p = Path(path).resolve()
    if p == REPO or p.is_relative_to(REPO):
        raise SystemExit(f'{p} is inside the repository; aerial-derived output must stay outside it')
    return p


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def _parse_traces(items: list[str]) -> dict[str, Path]:
    out = {}
    for it in items:
        if '=' not in it:
            raise SystemExit(f'--trace wants label=PATH, got {it!r}')
        lab, path = it.split('=', 1)
        if lab == 'v22':
            raise SystemExit('v22 is always included; give other labels (new, re054, ...)')
        if not Path(path).exists():
            raise SystemExit(f'trace not found: {path}')
        out[lab] = Path(path)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog='python -m pipeline.v3.lines.v22method.grade', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--overhead', required=True, help='folder with overhead.png + overhead.json')
    ap.add_argument('--v22', required=True, help='v22 exact replay export folder')
    ap.add_argument('--trace', action='append', default=[], help='label=PATH (repeatable)')
    ap.add_argument('--out', help='output folder (outside the repo); default a new temp folder')
    ap.add_argument('--pictures', help='pictures folder (outside the repo); no pictures when omitted')
    ap.add_argument('--registration', help='reuse this registration.json instead of registering again')
    ap.add_argument('--vectors-only', action='store_true', help='pictures without aerial pixels (traces on grey)')
    args = ap.parse_args(argv)

    traces = _parse_traces(args.trace)
    out = outside_repo(args.out) if args.out else Path(tempfile.mkdtemp(prefix='v22grade-'))
    pics = outside_repo(args.pictures) if args.pictures else None
    out.mkdir(parents=True, exist_ok=True)

    aerial, meta = register.read_overhead(args.overhead)
    if args.registration:
        reg = register.load(args.registration)
        if reg.get('landmarks'):
            reg['landmarks_summary'] = register.summarise_landmarks(reg['landmarks'])
    else:
        reg = register.run(args.v22, args.overhead, aerial, meta)
    if 'independent_check' not in reg:
        src0 = cv.imread(str(Path(args.v22) / 'source.png'), cv.IMREAD_COLOR)
        reg['independent_check'] = register.independent_check(np.asarray(reg['H_v22_to_aerial']), src0, aerial,
                                                              float(meta['pixel_ft']))

    overlay, render_report = v22.render_overlay(args.v22, verify=True)
    reg['render_verify'] = render_report
    ctx = score.prepare(args.v22, args.overhead, reg, aerial, meta)
    x0, y0, x1, y1 = pictures.footprint_crop(ctx)
    warped = v22.warp_overlay(overlay, ctx['H'], x0, y0, x1 - x0, y1 - y0)
    reg['overlay_vs_vectors'] = v22.overlay_vs_vectors(warped[..., 3], x0, y0,
                                                       [f['seg'] for f in ctx['v22']['stall_lines']])
    del warped
    register.save(reg, out / 'registration.json')

    scores, feats = score.score_all(ctx, traces)
    scores['_meta']['registration'] = {k: reg.get(k) for k in ('inliers', 'scale_aerial_px_per_native_px', 'rotation_deg',
                                                             'reprojection', 'reprojection_note', 'held_out',
                                                             'independent_check', 'landmarks_summary', 'overlay_vs_vectors')}
    scores['_meta']['render_verify'] = {k: render_report.get(k) for k in ('different_decoded_pixels',
                                                                          'different_overlay_pixels', 'reference_source_match')}
    (out / 'scores.json').write_text(json.dumps(scores, indent=1, default=_json_default))

    if pics:
        src = cv.imread(str(Path(args.v22) / 'source.png'), cv.IMREAD_COLOR)
        written = pictures.all_pictures(ctx, feats, scores, pics, overlay, src, vectors_only=args.vectors_only)
        print('pictures:', *[str(p) for p in written], sep='\n  ')
    r = reg
    print(f"registration: {r['inliers']} inliers, scale {r['scale_aerial_px_per_native_px']:.4f} aerial px/native px, "
          f"rotation {r['rotation_deg']:.2f} deg, median {r['reprojection']['native_px']['median']:.2f} native px = "
          f"{r['reprojection']['aerial_px']['median']:.2f} aerial px = {r['reprojection']['ft']['median']:.2f} ft "
          f"(p90 {r['reprojection']['ft']['p90']:.2f} ft, on its own inliers); render.py verify diff "
          f"{render_report.get('different_overlay_pixels')} px")
    ho, ic = r.get('held_out') or {}, r.get('independent_check') or {}
    if ho.get('within'):
        print(f"  held out: {ho['within']} unused pairs within {register.HELD_OUT_PX:.0f} aerial px, median "
              f"{ho['aerial_px']['median']:.2f} p90 {ho['aerial_px']['p90']:.2f} aerial px")
    if ic.get('inliers'):
        e, d = ic['residual_of_H_aerial_px'], ic['H_vs_independent_H_over_screenshot_aerial_px']
        print(f"  independent detection: {ic['inliers']} inliers, H residual median {e['median']:.2f} p90 {e['p90']:.2f} "
              f"max {e['max']:.2f} aerial px; H vs independent H median {d['median']:.2f} p90 {d['p90']:.2f} "
              f"max {d['max']:.2f} aerial px")
    print('\n'.join(pictures.table_lines(scores)))
    print(f'wrote {out / "scores.json"} and {out / "registration.json"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
