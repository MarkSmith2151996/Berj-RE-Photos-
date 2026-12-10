"""ChatGPT's v22 Fraser trace, read from its exact replay export and put into the aerial frame.

Categories (checked against the rendered overlay and the export README):

- stall_lines: strokes of class ``stall_separator`` and ``row_divider`` whose ``preview_presence`` is
  ``rendered`` (the red lines). The three cyan ``row_divider`` extensions inside the v2.2 patches are
  drawn by the patches and belong to their handicap group, not here.
- yellow_wedges: ``exclusion_area`` areas that a row lists in ``wedge_ends``; their marks are the
  area ring (identical to the rendered ``exclusion_boundary`` stroke) plus the rendered
  ``exclusion_stripe`` strokes that lie inside them.
- handicap_groups: the three ``render_recipe.v22_patches`` (shared-grid groups v22_left / v22_center /
  v22_right). Parts are the patch's component areas; stripes are regenerated from the patch's grid
  (angle, pitch, phase, origin, native frame) clipped to the union of the parts, exactly what
  ``render.py``'s ``grid_ink`` hatches; the other marks are the patch's finite strokes (their classes
  are kept: access_aisle_boundary, plus one row_divider piece and one stall_endline per patch, which
  v22 labels blue but which are row lines; the score's handicap paint mask therefore holds blue AND
  visible white paint, see score.py).
- sign_zones: rendered striped areas that no row lists (no wedge end, no accessible end): area_0005
  (exclusion_area, upper_building, paint looks pale cream/white) and areas 0012-0014. These three are
  class ``access_aisle_area`` (group right_building, drawn cyan like the v2.2 patches, paint colour
  'unknown', "building-side accessible markings appear pale") with no row: they are sign zones by
  the row rule, the same rule a trace's no-row access_aisle gets.
- not scored although rendered: the three ``other`` strokes 0084-0086 (upper_building_misc, yellow)
  and the accessible-symbol candidate symbol_0001 (cyan diagnostic ring at native (704, 239));
  ``native_features`` lists them under ``excluded_rendered``.

Everything is returned in full-resolution aerial pixels through ``H_v22_to_aerial``. Because the
map is projective, segment endpoints are mapped and straight lines stay straight.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np
from shapely.geometry import LineString, Polygon, shape
from shapely.ops import unary_union

from .register import apply_h

CATEGORIES = ('stall_lines', 'yellow_wedges', 'handicap_groups', 'sign_zones')
MAPPING = dict(
    stall_lines="strokes class stall_separator + row_divider with preview_presence 'rendered'",
    yellow_wedges='exclusion_area areas listed in rows[*].wedge_ends; marks = area ring + rendered exclusion_stripe strokes inside',
    handicap_groups='render_recipe.v22_patches (grid_0026/27/28, areas 0026-0034); stripes regenerated from the shared '
                    'native grid clipped to the parts union; other marks = the patch finite strokes (access_aisle_boundary '
                    'plus a row_divider piece and a stall_endline per patch; v22 labels them blue)',
    sign_zones='rendered stripe areas listed by no row (no wedge or accessible end): area_0005 (exclusion_area, '
               'upper_building) and areas 0012-0014, which are class access_aisle_area (right_building, drawn cyan, paint '
               "colour unknown/pale) with no row: sign zones by the row rule, as a trace's no-row access_aisle",
    not_scored='rendered but in no category: strokes 0084-0086 (class other, upper_building_misc, yellow) and '
               'symbol_0001 (accessible-symbol candidate, cyan ring at native (704, 239)); see excluded_rendered')
SCORED_STROKE_CLASSES = ('stall_separator', 'row_divider', 'exclusion_stripe', 'access_aisle_stripe',
                         'exclusion_boundary', 'access_aisle_boundary')
RENDER_SCALE = 3          # render.py's output is 3x native; render pixel index I sits at native I/3


def load_geometry(v22_dir: str | Path) -> dict:
    return json.loads((Path(v22_dir) / 'geometry.json').read_text())


def _ring(poly: Polygon) -> np.ndarray:
    return np.asarray(poly.exterior.coords, np.float64)


def hatch_segments(target, angle_deg: float, pitch: float, phase: float,
                   origin=(0., 0.)) -> list[np.ndarray]:
    """Stripe centre lines n.(p - origin) = phase + k*pitch clipped to ``target`` (shapely geometry).

    Direction d = (cos a, sin a) in image coordinates (y down), normal n = (-sin a, cos a).
    """
    if target.is_empty or not pitch or pitch <= 0:
        return []
    a = np.radians(angle_deg)
    d = np.array([np.cos(a), np.sin(a)]); n = np.array([-d[1], d[0]]); o = np.asarray(origin, np.float64)
    x0, y0, x1, y1 = target.bounds
    pts = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]]) - o
    t, u = pts @ n, pts @ d
    k0 = int(np.ceil((t.min() - phase) / pitch - 1e-10)); k1 = int(np.floor((t.max() - phase) / pitch + 1e-10))
    out = []
    for k in range(k0, k1 + 1):
        base = o + n * (phase + k * pitch)
        line = LineString([base + d * (u.min() - 1), base + d * (u.max() + 1)])
        part = line.intersection(target)
        for g in getattr(part, 'geoms', [part]):
            if g.geom_type == 'LineString' and g.length > 1e-6:
                c = np.asarray(g.coords, np.float64)
                out.append(np.array([c[0], c[-1]]))
    return out


def _part_kind(poly: Polygon) -> str:
    """'aisle' for a long thin band, otherwise 'triangle' (v22 does not name its part kinds)."""
    r = poly.minimum_rotated_rectangle
    c = np.asarray(r.exterior.coords)[:4]
    e = sorted([np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1])])
    return 'aisle' if e[1] >= 2.5 * max(e[0], 1e-9) else 'triangle'


def native_features(doc: dict) -> dict:
    """The four categories in native screenshot pixels (see module docstring)."""
    strokes = {s['id']: s for s in doc['strokes']}
    areas = {a['id']: a for a in doc['areas']}
    rows = doc['rows']
    notes = []

    stall = [dict(id=s['id'], row=s['row_id'], seg=np.asarray(s['geometry']['coordinates'], np.float64)[[0, -1]])
             for s in doc['strokes']
             if s['class'] in ('stall_separator', 'row_divider') and s['preview_presence'] == 'rendered']

    wedge_ids = [a for r in rows for ids in (r.get('wedge_ends') or {}).values() for a in ids]
    acc_ids = {a for r in rows for ids in (r.get('accessible_aisle_ends') or {}).values() for a in ids}
    rendered_stripes = [s for s in doc['strokes'] if s['preview_presence'] == 'rendered'
                        and s['class'] in ('exclusion_stripe', 'access_aisle_stripe')]
    boundaries = [s for s in doc['strokes'] if s['preview_presence'] == 'rendered'
                  and s['class'] in ('exclusion_boundary', 'access_aisle_boundary')]

    def zone(aid: str) -> dict:
        a = areas[aid]; poly = shape(a['geometry'])
        mine = [s for s in rendered_stripes if s['group_id'] == a['group_id']
                and poly.buffer(1.5).contains(LineString(s['geometry']['coordinates']).interpolate(.5, normalized=True))]
        ring = _ring(poly)
        same = [b for b in boundaries if b['group_id'] == a['group_id'] and len(b['geometry']['coordinates']) == len(ring)
                and np.allclose(np.asarray(b['geometry']['coordinates']), ring)]
        if not same:
            notes.append(f'{aid}: no rendered boundary stroke equals its ring; the ring is used as its outline')
        return dict(id=aid, row=a['row_id'], group=a['group_id'], polygon=ring,
                    stripes=[np.asarray(s['geometry']['coordinates'], np.float64)[[0, -1]] for s in mine],
                    marks=[ring], stripe_source='explicit (rendered strokes)')

    wedges = [zone(a) for a in wedge_ids if areas[a]['rendered_in_preview']]
    sign = [zone(a['id']) for a in doc['areas'] if a['rendered_in_preview'] and a['id'] not in wedge_ids
            and a['id'] not in acc_ids and a['row_id'] is None and a.get('area_role') == 'stripe_area']

    grids = {g['grid_id']: g for g in doc['hatch_grids']}
    groups = []
    for p in doc['render_recipe']['v22_patches']:
        g = grids[p['grid_id']]
        polys = [shape(areas[i]['geometry']) for i in p['component_zone_ids']]
        target = unary_union(polys)
        stripes = hatch_segments(target, g['angle_deg'], g['pitch_px'], g['phase_px'], g['origin'])
        marks = [np.asarray(strokes[i]['geometry']['coordinates'], np.float64) for i in p['finite_stroke_ids']]
        row = areas[p['component_zone_ids'][0]]['row_id']
        groups.append(dict(
            id=p['group_id'], row=row,
            parts=[dict(kind=_part_kind(pl), polygon=_ring(pl), zone_id=i) for pl, i in zip(polys, p['component_zone_ids'])],
            stripes=stripes, marks=marks, mark_classes=[strokes[i]['class'] for i in p['finite_stroke_ids']],
            mark_ids=list(p['finite_stroke_ids']),
            grid=dict(angle_deg=g['angle_deg'], pitch_px=g['pitch_px'], phase_px=g['phase_px'],
                      origin=g['origin'], frame='native'),
            stripe_source='regenerated from the shared native grid, clipped to the parts union'))
    excluded = [dict(id=s['id'], kind='stroke', cls=s['class'], group=s['group_id'], display_rgba=s.get('display_rgba'))
                for s in doc['strokes'] if s['preview_presence'] == 'rendered' and s['class'] not in SCORED_STROKE_CLASSES]
    excluded += [dict(id=c['id'], kind='symbol', cls=c.get('class'), at_native=c['geometry']['coordinates'])
                 for c in doc.get('symbol_candidates', []) if c.get('rendered_in_preview')]
    return dict(label='v22', stall_lines=stall, yellow_wedges=wedges, handicap_groups=groups, sign_zones=sign,
                notes=notes, excluded_rendered=excluded)


def to_aerial(native: dict, H: np.ndarray) -> dict:
    """Map every coordinate of ``native_features`` output through H (native -> aerial)."""
    H = np.asarray(H, np.float64)
    m = lambda a: apply_h(H, a)
    out = dict(label=native['label'], notes=list(native.get('notes', [])),
               excluded_rendered=list(native.get('excluded_rendered', [])))
    out['stall_lines'] = [dict(f, seg=m(f['seg'])) for f in native['stall_lines']]
    for cat in ('yellow_wedges', 'sign_zones'):
        out[cat] = [dict(z, polygon=m(z['polygon']), stripes=[m(s) for s in z['stripes']], marks=[m(k) for k in z['marks']])
                    for z in native[cat]]
    out['handicap_groups'] = [dict(g, parts=[dict(p, polygon=m(p['polygon'])) for p in g['parts']],
                                   stripes=[m(s) for s in g['stripes']], marks=[m(k) for k in g['marks']])
                              for g in native['handicap_groups']]
    return out


def load(v22_dir: str | Path, H: np.ndarray) -> dict:
    """v22's four categories in aerial pixels."""
    return to_aerial(native_features(load_geometry(v22_dir)), H)


def render_overlay(v22_dir: str | Path, verify: bool = True) -> tuple[np.ndarray, dict]:
    """Run v22's own render.py in a temporary copy of the export; returns (RGBA overlay 3x, its JSON report).

    With ``verify`` the renderer compares its output with the saved reference pixel by pixel and
    exits non-zero on any difference.
    """
    src = Path(v22_dir).resolve()
    with tempfile.TemporaryDirectory(prefix='v22render-') as tmp:
        work = Path(tmp) / 'export'
        shutil.copytree(src, work, ignore=shutil.ignore_patterns('reproduced_*.png', '__pycache__'))
        ov = work / 'overlay_replay.png'
        cmd = [sys.executable, 'render.py', '--overlay-output', str(ov), '--output', str(work / 'composite.png')]
        if verify:
            cmd.insert(2, '--verify')
        r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            raise RuntimeError(f'render.py failed ({r.returncode}): {r.stderr[-2000:]} {r.stdout[-2000:]}')
        report = json.loads(r.stdout[r.stdout.index('{'):])
        rgba = cv.cvtColor(cv.imread(str(ov), cv.IMREAD_UNCHANGED), cv.COLOR_BGRA2RGBA)
    return rgba, report


def render_to_aerial(H: np.ndarray) -> np.ndarray:
    """Map from render.py output pixels (3x native) to aerial pixels: native = render_px / 3."""
    return np.asarray(H, np.float64) @ np.diag([1. / RENDER_SCALE, 1. / RENDER_SCALE, 1.])


def warp_overlay(rgba: np.ndarray, H: np.ndarray, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """Warp the 3x RGBA overlay into the aerial crop [x0, x0+w) x [y0, y0+h); premultiplied alpha.

    Returns float32 RGBA in [0, 1] (straight alpha) of shape (h, w, 4).
    """
    M = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.]]) @ render_to_aerial(H)
    a = rgba[..., 3:4].astype(np.float32) / 255.
    pre = np.concatenate([rgba[..., :3].astype(np.float32) / 255. * a, a], axis=2)
    wp = cv.warpPerspective(pre, M, (w, h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0)
    al = wp[..., 3:4]
    rgb = np.where(al > 1e-6, wp[..., :3] / np.maximum(al, 1e-6), 0.)
    return np.concatenate([np.clip(rgb, 0, 1), np.clip(al, 0, 1)], axis=2).astype(np.float32)


def overlay_vs_vectors(alpha: np.ndarray, x0: int, y0: int, segs: list[np.ndarray], step_px: float = 2.,
                       reach_px: float = 4.) -> dict:
    """Check the warped raster overlay against the projected vectors.

    Along each segment, the overlay's alpha is sampled across the line (+-reach_px); the alpha-weighted
    centre gives the raster's offset from the vector. A wrong 3x / pixel-centre convention shows up as
    a consistent offset; a wrong registration would not (both come from the same H).
    """
    offs, cover = [], []
    ts = np.arange(-reach_px, reach_px + 1e-9, .25)
    al = np.ascontiguousarray(alpha, np.float32)
    for s in segs:
        a, b = s[0], s[-1]
        L = float(np.linalg.norm(b - a))
        if L < 4 * step_px:
            continue
        d = (b - a) / L; n = np.array([-d[1], d[0]])
        p = a[None, :] + np.arange(step_px, L - step_px, step_px)[:, None] * d[None, :]          # along the line
        q = p[:, None, :] + ts[None, :, None] * n[None, None, :] - [x0, y0]                       # across it
        v = cv.remap(al, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv.INTER_LINEAR, borderValue=0)
        cover += v.max(axis=1).tolist()
        w = v.sum(axis=1)
        k = w > 1e-3
        offs += list(n[None, :] * ((v[k] * ts[None, :]).sum(axis=1) / w[k])[:, None])
    o = np.array(offs).reshape(-1, 2)
    r = np.linalg.norm(o, axis=1)
    return dict(samples=len(cover), share_alpha_over_0_5=float(np.mean(np.array(cover) > .5)) if cover else None,
                offset_dx_px_median=float(np.median(o[:, 0])) if len(o) else None,
                offset_dy_px_median=float(np.median(o[:, 1])) if len(o) else None,
                abs_offset_px_median=float(np.median(r)) if len(r) else None,
                abs_offset_px_p90=float(np.percentile(r, 90)) if len(r) else None)
