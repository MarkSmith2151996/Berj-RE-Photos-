"""Grader pictures (JPG): registration check, full-lot triptych, per-handicap-group strips, score table.

All pictures are drawn in the aerial frame (north up). They contain aerial pixels, so they are only
ever written to the --pictures folder, which must be outside the repository. With ``vectors_only``
the traces are drawn on a plain grey ground instead (no aerial pixels: for shared folders).
"""
from __future__ import annotations

from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.ops import unary_union

from .. import views
from . import register, v22
from .score import CATEGORIES, _poly

JPG_QUALITY = 88
COL = dict(stall_lines=(60, 60, 255), yellow_wedges=(0, 200, 255), handicap_groups=(255, 140, 0),
           sign_zones=(230, 60, 230), footprint=(255, 255, 255))
PANEL_ORDER = ('new', 'v22', 're054')
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
MONO = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'


def _font(size: int, mono: bool = False):
    try:
        return ImageFont.truetype(MONO if mono else FONT, size)
    except OSError:
        return ImageFont.load_default()


def save_jpg(img: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(path), img, [cv.IMWRITE_JPEG_QUALITY, JPG_QUALITY])
    return path


def label(img: np.ndarray, text: str, size: int = 28) -> np.ndarray:
    """Write a label with a dark band at the top-left of a BGR image."""
    im = Image.fromarray(cv.cvtColor(img, cv.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    f = _font(size)
    x0, y0, x1, y1 = d.textbbox((10, 6), text, font=f)
    d.rectangle((0, 0, x1 + 12, y1 + 8), fill=(0, 0, 0))
    d.text((10, 6), text, font=f, fill=(255, 255, 255))
    return cv.cvtColor(np.asarray(im), cv.COLOR_RGB2BGR)


def _pts(p, x0: float, y0: float, s: float) -> np.ndarray:
    """Aerial px -> picture px, as fixed-point (shift 4) int32 for cv drawing."""
    q = (np.asarray(p, np.float64).reshape(-1, 2) - [x0, y0]) * s
    return np.round(q * 16).astype(np.int32)


def _poly_line(img, p, x0, y0, s, color, th, closed=False):
    cv.polylines(img, [_pts(p, x0, y0, s)], closed, color, th, cv.LINE_AA, 4)


def draw_features(img: np.ndarray, f: dict | None, x0: float, y0: float, s: float, th: int = 2,
                  only: tuple[str, ...] = CATEGORIES) -> np.ndarray:
    """Draw a trace's categories: stall lines, wedge outlines + stripes, handicap parts + stripes, sign zones."""
    if f is None:
        return img
    if 'stall_lines' in only:
        for x in f['stall_lines']:
            _poly_line(img, x['seg'], x0, y0, s, COL['stall_lines'], th)
    for cat in ('yellow_wedges', 'sign_zones'):
        if cat not in only:
            continue
        for z in f[cat]:
            for m in z['marks']:
                _poly_line(img, m, x0, y0, s, COL[cat], th)
            for st in z['stripes']:
                _poly_line(img, st, x0, y0, s, COL[cat], max(1, th - 1))
    if 'handicap_groups' in only:
        for g in f['handicap_groups']:
            for p in g['parts']:
                _poly_line(img, p['polygon'], x0, y0, s, COL['handicap_groups'], th, closed=True)
            for m in g.get('marks', []):
                _poly_line(img, m, x0, y0, s, COL['handicap_groups'], th)
            for st in g['stripes']:
                _poly_line(img, st, x0, y0, s, COL['handicap_groups'], max(1, th - 1))
    return img


def _muted(bgr: np.ndarray, k: float = .75) -> np.ndarray:
    """Aerial a little desaturated and darkened so coloured vectors stand out."""
    g = cv.cvtColor(cv.cvtColor(bgr, cv.COLOR_BGR2GRAY), cv.COLOR_GRAY2BGR)
    return cv.addWeighted(bgr, .55 * k, g, .45 * k, 0)


def footprint_crop(ctx: dict, margin_ft: float = 8.) -> tuple[int, int, int, int]:
    """Aerial pixel box (x0, y0, x1, y1) around the v22 footprint."""
    fp = ctx['footprint_ring']; m = margin_ft / ctx['ft']
    H, W = ctx['aerial'].shape[:2]
    x0, y0 = np.floor(fp.min(0) - m).astype(int); x1, y1 = np.ceil(fp.max(0) + m).astype(int)
    return max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))


def _ground(shape) -> np.ndarray:
    return np.full(tuple(shape[:2]) + (3,), 70, np.uint8)


def triptych(ctx: dict, feats: dict, path: Path, panel_h: int = 1800, vectors_only: bool = False) -> Path:
    """Full-lot top-down triptych: new | v22 | RE-054 on the same aerial crop of the v22 footprint."""
    x0, y0, x1, y1 = footprint_crop(ctx)
    s = panel_h / (y1 - y0)
    size = (int(round((x1 - x0) * s)), panel_h)
    base = _ground(size[::-1]) if vectors_only else _muted(cv.resize(ctx['aerial'][y0:y1, x0:x1], size, interpolation=cv.INTER_AREA))
    panels = []
    for lab in PANEL_ORDER:
        p = base.copy()
        _poly_line(p, np.vstack([ctx['footprint_ring'], ctx['footprint_ring'][:1]]), x0, y0, s, COL['footprint'], 1)
        f = feats.get(lab)
        draw_features(p, f, x0, y0, s, th=2)
        n = {c: len(f[c]) for c in CATEGORIES} if f else None
        txt = f'{lab}' + (f'  lines {n["stall_lines"]}  wedges {n["yellow_wedges"]}  hc groups {n["handicap_groups"]}  '
                          f'sign {n["sign_zones"]}' if n else '  (no trace given)')
        panels.append(label(p, txt, 26))
    sep = np.full((panel_h, 8, 3), 255, np.uint8)
    out = np.hstack(sum(([p, sep] for p in panels), [])[:-1])
    out = np.vstack([out, _legend(out.shape[1], vectors_only)])
    return save_jpg(out, path)


def _legend(width: int, vectors_only: bool = False) -> np.ndarray:
    bar = np.zeros((44, width, 3), np.uint8)
    x = 12
    for cat in CATEGORIES:
        cv.line(bar, (x, 22), (x + 40, 22), COL[cat], 4, cv.LINE_AA)
        bar = label_at(bar, cat.replace('_', ' '), (x + 50, 8))
        x += 300
    return label_at(bar, ('vectors only, aerial frame' if vectors_only else 'aerial frame') +
                    ', north up; white = v22 screenshot footprint', (x + 20, 8))


def label_at(img: np.ndarray, text: str, xy: tuple[int, int], size: int = 22, color=(255, 255, 255)) -> np.ndarray:
    im = Image.fromarray(cv.cvtColor(img, cv.COLOR_BGR2RGB))
    ImageDraw.Draw(im).text(xy, text, font=_font(size), fill=color)
    return cv.cvtColor(np.asarray(im), cv.COLOR_RGB2BGR)


def group_strips(ctx: dict, feats: dict, folder: Path, size_ft: float = 70., zoom: float = 3.,
                 vectors_only: bool = False) -> list[Path]:
    """Per handicap group (v22's plus any new-trace group overlapping none of them):
    saturation boost | B-R residual | new | v22 | RE-054, about 70 ft square at 3x
    (vectors only: new | v22 | RE-054 on grey)."""
    ft = ctx['ft']
    targets = [(g['id'], _union_centre(g)) for g in feats['v22']['handicap_groups']]
    if feats.get('new'):
        vu = [unary_union([_poly(p['polygon']) for p in g['parts']]) for g in feats['v22']['handicap_groups']]
        for g in feats['new']['handicap_groups']:
            u = unary_union([_poly(p['polygon']) for p in g['parts']])
            if not any(u.intersection(v).area > 0 for v in vu):
                targets.append((f"new-extra-{g['id']}", _union_centre(g)))
    out = []
    half = int(round(size_ft / ft / 2))
    H, W = ctx['aerial'].shape[:2]
    for gid, c in targets:
        cx, cy = int(round(c[0])), int(round(c[1]))
        x0, y0 = max(0, cx - half), max(0, cy - half)
        x1, y1 = min(W, cx + half), min(H, cy + half)
        crop = ctx['aerial'][y0:y1, x0:x1]
        big = cv.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv.INTER_CUBIC)
        pad = int(round(10 / ft))      # boost computed with some context around the crop, then cut
        px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
        wide = views.view(ctx['aerial'][py0:min(H, y1 + pad), px0:min(W, x1 + pad)], 'sat', ft)
        boost = wide[y0 - py0:y0 - py0 + crop.shape[0], x0 - px0:x0 - px0 + crop.shape[1]]
        resid = views.view(ctx['aerial'][py0:min(H, y1 + pad), px0:min(W, x1 + pad)], 'resid', ft)
        resid = resid[y0 - py0:y0 - py0 + crop.shape[0], x0 - px0:x0 - px0 + crop.shape[1]]
        panels = [] if vectors_only else [
            label(cv.resize(boost, None, fx=zoom, fy=zoom, interpolation=cv.INTER_CUBIC), f'{gid}: saturation boost, {size_ft:.0f} ft', 24),
            label(cv.resize(resid, None, fx=zoom, fy=zoom, interpolation=cv.INTER_CUBIC), 'B-R residual (blue paint)', 24)]
        for lab in PANEL_ORDER:
            p = _ground(big.shape) if vectors_only else big.copy()
            draw_features(p, feats.get(lab), x0, y0, zoom, th=3)
            name = (f'{gid}: {lab}' if vectors_only and lab == PANEL_ORDER[0] else lab)
            panels.append(label(p, name if feats.get(lab) else f'{name} (no trace given)', 24))
        sep = np.full((panels[0].shape[0], 6, 3), 255, np.uint8)
        img = np.hstack(sum(([p, sep] for p in panels), [])[:-1])
        out.append(save_jpg(img, folder / f'group_{gid}.jpg'))
    return out


def _union_centre(g: dict) -> np.ndarray:
    u = unary_union([_poly(p['polygon']) for p in g['parts']])
    return np.asarray(u.centroid.coords[0])


def score_table(scores: dict, path: Path) -> Path:
    """The score table as an image (PIL text)."""
    lines = table_lines(scores)
    f = _font(20, mono=True)
    w = max(f.getbbox(t)[2] for t in lines) + 40
    h = 30 * len(lines) + 40
    im = Image.new('RGB', (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    for i, t in enumerate(lines):
        d.text((20, 20 + 30 * i), t, font=f, fill=(0, 0, 0) if not t.startswith('==') else (0, 0, 160))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=JPG_QUALITY)
    return path


def _fmt(v, pct=False, nd=2):
    if v is None:
        return '-'
    return f'{100 * v:.0f}%' if pct else f'{v:.{nd}f}'


def _get(d: dict, path: str):
    for k in path.split('.'):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def table_lines(scores: dict) -> list[str]:
    """Compact text table: one block per category, one column per trace."""
    labels = [k for k in scores if not k.startswith('_')]
    head = f'{"":34s}' + ''.join(f'{lab:>14s}' for lab in labels)
    out = []
    for cat in CATEGORIES:
        out.append(f'== {cat} ' + '=' * 20)
        out.append(head)
        rows = [('count (in footprint)', lambda c: str(c['count'])),
                ('matched / missing / extra', lambda c: f"{c['matched']}/{c['missing']}/{c['extra']}"),
                ('extra outside v22 coverage', lambda c: str(c.get('extra_outside_coverage', '-'))),
                ('splits / merges', lambda c: f"{c.get('splits', '-')}/{c.get('merges', '-')}")]
        if cat == 'stall_lines':
            rows += [('matched within 1 ft and 5 deg', lambda c: str(c.get('matched_within_1ft_5deg', '-'))),
                     ('covered by v22 linework', lambda c: str(c.get('covered_by_v22_linework', '-'))),
                     ('lateral err ft med / p90', lambda c: f"{_fmt(c['lateral_err_ft']['median'])}/{_fmt(c['lateral_err_ft']['p90'])}"),
                     ('end err ft med / p90', lambda c: f"{_fmt(c['end_err_ft']['median'])}/{_fmt(c['end_err_ft']['p90'])}"),
                     ('pair end err ft med / p90', lambda c: f"{_fmt(c['pair_end_err_ft']['median'])}/{_fmt(c['pair_end_err_ft']['p90'])}")]
        else:
            rows += [('boundary err ft med / p90', lambda c: f"{_fmt(c['boundary_err_ft']['median'])}/{_fmt(c['boundary_err_ft']['p90'])}"),
                     ('union IoU', lambda c: _fmt(c['union_iou'])),
                     ('matched coverage IoU median', lambda c: _fmt(c['iou_matched']['median']))]
        if cat == 'handicap_groups':
            rows += [('stripes pass / fail / missing', lambda c: f"{c['stripe_pass']}/{c['stripe_fail']}/{c['stripes_missing_groups']}")]
        rows += [('outline on paint', lambda c: _fmt(_get(c, 'paint.outline_on_paint'), pct=True))]
        if cat != 'stall_lines':
            rows += [('stripes on paint best phase', lambda c: _fmt(_get(c, 'paint.stripe_on_paint'), pct=True)),
                     ('stripes on paint as drawn', lambda c: _fmt(_get(c, 'paint.as_drawn.stripe_on_paint'), pct=True)),
                     ('stripes on paint phase avg', lambda c: _fmt(_get(c, 'paint.stripe_on_paint_phase_avg'), pct=True))]
        rows += [('marks on paint' + (' best phase' if cat != 'stall_lines' else ''),
                  lambda c: _fmt(_get(c, 'paint.on_paint'), pct=True)),
                 ('paint explained' + (' best phase' if cat != 'stall_lines' else ''),
                  lambda c: _fmt(_get(c, 'paint.explained'), pct=True))]
        if cat != 'stall_lines':
            rows += [('paint explained as drawn', lambda c: _fmt(_get(c, 'paint.as_drawn.explained'), pct=True))]
        for name, fn in rows:
            out.append(f'{name:34s}' + ''.join(f'{fn(scores[lab][cat]):>14s}' for lab in labels))
        if cat == 'handicap_groups':
            rel = scores.get('_meta', {}).get('handicap_groups_reliability', {})
            for i, g in enumerate(scores['v22'][cat]['groups']):
                gid = g['v22_id']
                r = rel.get(gid, {})
                out.append(f'-- {gid}: faint blue {r.get("blue_px", "-")} px, contrast {_fmt(r.get("contrast"), nd=1)}x, '
                           f'visible {_fmt(r.get("visible_share"), pct=True)}, paint numbers '
                           f'{"reliable" if r.get("reliable") else "UNRELIABLE (null)"}')
                for name, key, nd, pct in (('group IoU', 'iou', 2, False), ('stripes in trace', 'trace_stripes', 0, False),
                                           ('angle diff deg', 'angle_diff_deg', 1, False),
                                           ('spacing diff %', 'spacing_diff_pct', 1, False),
                                           ('on paint', 'paint.on_paint', 0, True),
                                           ('explained', 'paint.explained', 0, True)):
                    vals = []
                    for lab in labels:
                        gg = scores[lab][cat]['groups'][i]
                        v = _get(gg, key)
                        vals.append(_fmt(v, pct=pct, nd=nd) if v is not None else '-')
                    out.append(f'{gid + " " + name:34s}' + ''.join(f'{v:>14s}' for v in vals))
    return out


def registration_pictures(ctx: dict, overlay_rgba: np.ndarray | None, source_bgr: np.ndarray, folder: Path,
                          block_ft: float = 30.) -> list[Path]:
    """(1) aerial + v22's own warped overlay + landmark residuals; (2) checkerboard aerial / warped screenshot;
    (3) four full-resolution zooms of the checkerboard."""
    H = ctx['H']; ft = ctx['ft']
    x0, y0, x1, y1 = footprint_crop(ctx)
    w, h = x1 - x0, y1 - y0
    aer = ctx['aerial'][y0:y1, x0:x1]
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.]])
    out = []
    s = 1800 / h
    if overlay_rgba is not None:
        ov = v22.warp_overlay(overlay_rgba, H, x0, y0, w, h)
        a = ov[..., 3:4]
        comp = (aer.astype(np.float32) * (1 - a) + ov[..., 2::-1] * 255. * a).astype(np.uint8)
        comp = cv.resize(comp, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
        min_score = ctx['reg'].get('landmarks_summary', {}).get('min_score', .4)
        for lm in ctx['reg'].get('landmarks', []):
            if 'projected_aerial_px' not in lm or 'dx_px' not in lm:
                continue
            p = (np.asarray(lm['projected_aerial_px']) - [x0, y0]) * s
            usable = lm['score'] >= min_score and not lm['at_search_edge']
            col = ((0, 255, 0) if lm['elevation_plane'] == 'ground' else (0, 160, 255)) if usable else (160, 160, 160)
            cv.circle(comp, tuple(np.round(p).astype(int)), 7, col, 2, cv.LINE_AA)
            if usable:
                q = p + np.array([lm['dx_px'], lm['dy_px']]) * s * 5     # residual arrow x5
                cv.arrowedLine(comp, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), col, 2,
                               cv.LINE_AA, 0, .2)
        r = ctx['reg']
        comp = label(comp, f"v22 render.py overlay warped onto aerial: {r['inliers']} inliers, "
                           f"median {r['reprojection']['ft']['median']:.2f} ft", 22)
        comp = label_at(comp, 'landmark residuals x5: green ground, orange roof, grey = correlation too weak',
                        (10, 40), 20)
        out.append(save_jpg(comp, folder / 'registration_overlay.jpg'))
    warped = cv.warpPerspective(source_bgr, T @ H, (w, h), flags=cv.INTER_LINEAR)
    inside = cv.warpPerspective(np.ones(source_bgr.shape[:2], np.uint8), T @ H, (w, h), flags=cv.INTER_NEAREST) > 0
    b = int(round(block_ft / ft))
    yy, xx = np.mgrid[0:h, 0:w]
    chk = (((xx // b) + (yy // b)) % 2 == 0) & inside
    checker = np.where(chk[..., None], warped, aer)
    small = cv.resize(checker, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    out.append(save_jpg(label(small, f'checkerboard {block_ft:.0f} ft: warped v22 screenshot / county aerial', 22),
                        folder / 'registration_checker.jpg'))
    zooms = []
    fp = ctx['footprint_ring']
    half = int(round(30 / ft))
    for t in (.3, .7):
        for u in (.3, .7):
            p = fp.min(0) + (fp.max(0) - fp.min(0)) * [t, u]
            cx, cy = int(p[0] - x0), int(p[1] - y0)
            z = checker[max(0, cy - half):cy + half, max(0, cx - half):cx + half]
            z = cv.resize(z, (4 * half, 4 * half), interpolation=cv.INTER_CUBIC)
            zooms.append(label(z, f'zoom 2x at aerial ({cx + x0}, {cy + y0})', 20))
    grid = np.vstack([np.hstack(zooms[:2]), np.hstack(zooms[2:])])
    out.append(save_jpg(grid, folder / 'registration_zooms.jpg'))
    return out


def all_pictures(ctx: dict, feats: dict, scores: dict, folder: str | Path, overlay_rgba: np.ndarray | None,
                 source_bgr: np.ndarray, vectors_only: bool = False) -> list[Path]:
    """Write every grader picture into ``folder`` (vectors only: no registration pictures and no
    aerial pixels anywhere)."""
    folder = Path(folder)
    paths = [] if vectors_only else registration_pictures(ctx, overlay_rgba, source_bgr, folder)
    paths.append(triptych(ctx, feats, folder / 'triptych.jpg', vectors_only=vectors_only))
    paths += group_strips(ctx, feats, folder, vectors_only=vectors_only)
    paths.append(score_table(scores, folder / 'scores.jpg'))
    return paths
