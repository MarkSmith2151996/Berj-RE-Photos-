"""Score traces of the county aerial against ChatGPT's v22 trace, category by category.

Traces are read from the tracer's schema (``trace.json`` / ``trace_v22method.json``, RE-054's layout):
rows[{kind, divider, stall_lines}], zones[{type, row, end, outline, edges?, stripe_angle_deg,
stripe_spacing_px, color, stripes?}], groups[{id, row, parts[{kind, polygon, zone_id}], grid, stripes}].
How a trace's records become the four categories (the same rules for every trace, with or without
``groups``; ``classify_zone`` is the single rule):

- stall_lines: every row's stall_lines, plus the divider of ``double`` rows (a single row's divider
  is the curb-side join of the stall ends, not a painted line).
- zones are sorted by TYPE first: access_aisle -> handicap_groups when tied to a row, otherwise
  sign_zones (as v22's no-row access_aisle_area 0012-0014); end_triangle / small_v / band ->
  yellow_wedges; curb_zone -> sign_zones; arrow / ada_symbol / island / crosswalk / stop_bar -> never
  scored. Any other type (unrecognised) is decided by the row link and colour: tied to a row ->
  blue: handicap, else wedge; no row -> sign zone.
- handicap_groups: the trace's ``groups`` (striped parts only: a group's unstriped accessible-stall
  part is not a blue shape) plus the handicap zones that are in no group, clustered within 4 ft.

A zone's drawn marks are its outline edges (minus edges the trace marks ``painted: false``) and its
stripes. Every stripe family (one zone, or one group grid) is fitted the same way for EVERY trace,
v22 included: keeping its angle and pitch, the phase that best fits the category's paint mask is
searched; the headline paint numbers use that best phase. "As drawn" numbers use the trace's own
stripes (explicit stripes, or a grid's given phase); a family that has only angle + spacing has no
drawn phase and is generated at its best phase in both. When the phase-fit curve is flat (no stripe
signal in the paint) the best phase is not used: the family keeps its drawn stripes, or phase 0.

Paint masks (one per category, the same for every trace and for the phase fit): stall lines and
wedges 'any' (views.paint_masks); sign zones 'any' + faint blue; handicap groups faint blue + visible
white paint (bluepaint.detect: B-R against the local background, cars and shadows masked; handicap
mark samples under cars/shadows are not counted). Handicap paint numbers are also given per v22
group, each flagged unreliable when the group holds too little faint blue.

Lines match by mean lateral offset (2 ft), angle (10 deg) and overlap along the line (50% of the
shorter one); many-to-one is allowed and the 1 ft / 5 deg count is reported too. Trace lines that
lie along v22 linework (wedge/sign rings, handicap strokes; within 1 ft, same direction) count as
covered, not extra. Zones and groups match by coverage IoU (many-to-one, split/merge counted).
Extras are reported inside and outside v22's coverage (v22 features grown 10 ft) separately.

Only features whose midpoint/centroid lies inside the v22 screenshot's footprint are scored. All
lengths are reported in feet (overhead.json pixel_ft).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from .. import views
from . import bluepaint, register, v22
from .v22 import CATEGORIES, hatch_segments

NON_STRIPED = ('arrow', 'ada_symbol', 'island', 'crosswalk', 'stop_bar')
WEDGE_TYPES = ('end_triangle', 'small_v', 'band')
SIGN_TYPES = ('curb_zone',)
HANDICAP_TYPES = ('access_aisle',)
LINE_LATERAL_FT = 2.         # stall lines match when their mean lateral offset over the overlap is within this
                             # (under a quarter of the ~9 ft stall pitch, so a neighbouring line never matches) ...
LINE_ANGLE_DEG = 10.         # ... the directions within this ...
LINE_OVERLAP = .5            # ... and they overlap along the line by this share of the shorter one
STRICT_LATERAL_FT = 1.       # also reported: matches within 1 ft and 5 deg (the stricter view)
STRICT_ANGLE_DEG = 5.
LINEWORK_FT = 1.             # an unmatched trace line lying within 1 ft of v22 linework (same direction within
LINEWORK_COVER = .5          # LINE_ANGLE_DEG) over this share of its length is covered, not extra
ZONE_IOU = .1                # zones / groups match at this coverage IoU ...
ZONE_CENTROID_FT = 6.        # ... or (zones only) when overlapping with centroids this close
LINK_INSIDE = .5             # a zone/group mostly (this share) inside another one links them
COVERAGE_FT = 10.            # v22 coverage: v22 features grown by this; extras outside it reported apart
GROUP_CLUSTER_FT = 4.        # handicap zones in no group: this close form one handicap group
SAMPLE_FT = .25              # marks are sampled every quarter foot
ON_PAINT_FT = .5             # a mark sample is on paint within this distance of a paint pixel
EXPLAINED_FT = .75           # a paint pixel is explained within this distance of a drawn mark
REGION_FT = 2.               # evaluation region: all traces' features dilated by this
GROUP_REGION_FT = 4.         # per-group handicap paint region: the v22 group grown by this
PHASE_STEPS = 24             # phase search resolution (per stripe pitch)
PHASE_SIGMA_FT = .4          # paint softening used to score a stripe phase
FLAT_FIT_ABS = .02           # phase-fit curve is flat when its best value is below this ...
FLAT_FIT_REL = .25           # ... or (max - min) < this share of max
HC_MIN_BLUE_PX = 150         # a v22 group's handicap paint numbers need this much visible faint blue ...
HC_MIN_CONTRAST = 3.         # ... at this many times the density of the ring around it (2-8 ft out)
STRIPE_OK_DEG = 5.           # a matched group's stripes pass within this angle ...
STRIPE_OK_PCT = 10.          # ... and this spacing difference
MASK_FOR = dict(stall_lines='any', yellow_wedges='any', sign_zones='any_faint', handicap_groups='hc')
MASK_TEXT = dict(any="views.paint_masks 'any' (white | blue | yellow)",
                 any_faint="'any' | bluepaint faint blue",
                 hc='bluepaint faint blue | (white & not occluded); samples under cars/shadows are not counted')


# ----------------------------------------------------------------------------- geometry helpers

def _poly(ring) -> Polygon:
    p = Polygon(np.asarray(ring, np.float64))
    return p if p.is_valid else p.buffer(0)


def _seg_angle(s: np.ndarray) -> float:
    d = s[-1] - s[0]
    return math.degrees(math.atan2(d[1], d[0])) % 180.


def _angle_diff(a: float, b: float) -> float:
    """Signed a - b modulo 180, in [-90, 90)."""
    return (a - b + 90.) % 180. - 90.


def sample_polyline(pts, step: float) -> np.ndarray:
    """Points every ``step`` along a polyline (both ends included)."""
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    out = []
    for a, b in zip(p[:-1], p[1:]):
        L = float(np.linalg.norm(b - a))
        n = max(1, int(math.ceil(L / step)))
        t = np.linspace(0, 1, n + 1)[:-1]
        out.append(a + (b - a) * t[:, None])
    out.append(p[-1:])
    return np.concatenate(out)


def _edges(polyline) -> list[np.ndarray]:
    p = np.asarray(polyline, np.float64).reshape(-1, 2)
    return [p[k:k + 2] for k in range(len(p) - 1) if np.linalg.norm(p[k + 1] - p[k]) > 1e-9]


def _closed(ring) -> np.ndarray:
    r = np.asarray(ring, np.float64)
    return np.vstack([r, r[:1]])


def stripe_stats(stripe_sets: list[list[np.ndarray]]) -> dict:
    """Stripe angle (deg mod 180, length-weighted) and spacing (px, centre to centre) of stripe families.

    Each set is one family (one zone or one grid). Spacing is the median gap between neighbouring
    stripe offsets along the normal, per set (pieces of one line, within 1 px, are merged first);
    the result is the stripe-count-weighted median over the sets.
    """
    segs = [s for st in stripe_sets for s in st]
    if not segs:
        return dict(n=0, angle_deg=None, spacing_px=None)
    ang = np.radians([_seg_angle(s) for s in segs]) * 2
    w = np.array([np.linalg.norm(s[-1] - s[0]) for s in segs])
    a = math.degrees(math.atan2((w * np.sin(ang)).sum(), (w * np.cos(ang)).sum()) / 2) % 180.
    n = np.array([-math.sin(math.radians(a)), math.cos(math.radians(a))])
    gaps, weights = [], []
    for st in stripe_sets:
        if len(st) < 2:
            continue
        t = np.sort([float(((s[0] + s[-1]) / 2) @ n) for s in st])
        merged = [t[0]]
        for v in t[1:]:
            if v - merged[-1] > 1.:
                merged.append(v)
        if len(merged) >= 2:
            gaps.append(float(np.median(np.diff(merged))))
            weights.append(len(merged))
    sp = None
    if gaps:
        order = np.argsort(gaps); cw = np.cumsum(np.array(weights)[order])
        sp = float(np.array(gaps)[order][np.searchsorted(cw, cw[-1] / 2.)])
    return dict(n=len(segs), angle_deg=float(a), spacing_px=sp)


def _point_seg_dist(P: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a; L2 = float(ab @ ab)
    t = np.clip(((P - a) @ ab) / L2, 0, 1) if L2 > 0 else np.zeros(len(P))
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


# ----------------------------------------------------------------------------- aerial paint

class PaintField:
    """Paint masks of the aerial inside the v22 footprint, and lookups on them.

    Masks: views.paint_masks (white, blue, yellow, any) + bluepaint (faint_blue, occluded) + the
    per-category combinations any_faint and hc (see MASK_FOR / MASK_TEXT).
    """

    def __init__(self, aerial: np.ndarray, footprint: np.ndarray, pixel_ft: float, margin_ft: float = 10.):
        self.pixel_ft = float(pixel_ft)
        m = int(round(margin_ft / pixel_ft))
        x0, y0 = np.floor(footprint.min(0)).astype(int) - m
        x1, y1 = np.ceil(footprint.max(0)).astype(int) + m
        H, W = aerial.shape[:2]
        self.x0, self.y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(W, int(x1)), min(H, int(y1))
        self.crop = aerial[self.y0:y1, self.x0:x1]
        self.shape = self.crop.shape[:2]
        self.valid = np.zeros(self.shape, np.uint8)
        cv.fillPoly(self.valid, [np.round((footprint - [self.x0, self.y0]) * 16).astype(np.int32)], 1, cv.LINE_8, 4)
        self.valid = self.valid.astype(bool)
        masks = views.paint_masks(self.crop, pixel_ft, self.valid)
        bp = bluepaint.detect(self.crop, pixel_ft, self.valid)
        masks.update(faint_blue=bp['faint_blue'], occluded=bp['occluded'])
        self.blue_meta = dict(residual_cut=bp['residual_cut'], occluded_share=bp['occluded_share'])
        self._derive(masks)

    def _derive(self, masks: dict) -> None:
        m = dict(masks)
        z = np.zeros(self.shape, bool)
        m.setdefault('white', m['any'])
        m.setdefault('faint_blue', m.get('blue', z))
        m.setdefault('occluded', z)
        m['any_faint'] = m['any'] | m['faint_blue']
        m['hc'] = m['faint_blue'] | (m['white'] & ~m['occluded'])
        self.masks = {k: v.astype(bool) & self.valid for k, v in m.items()}
        self._dist, self._soft = {}, {}

    def dist(self, kind: str) -> np.ndarray:
        if kind not in self._dist:
            self._dist[kind] = cv.distanceTransform((~self.masks[kind]).astype(np.uint8), cv.DIST_L2, 5)
        return self._dist[kind]

    def soft(self, kind: str) -> np.ndarray:
        if kind not in self._soft:
            s = max(.5, PHASE_SIGMA_FT / self.pixel_ft)
            self._soft[kind] = cv.GaussianBlur(self.masks[kind].astype(np.float32), (0, 0), s)
        return self._soft[kind]

    @classmethod
    def from_masks(cls, masks: dict, pixel_ft: float, valid: np.ndarray | None = None, x0: int = 0, y0: int = 0):
        """A field from ready masks (dict with 'any' and 'blue' or 'faint_blue' boolean arrays; optional
        'white', 'occluded'); for tests and replays."""
        f = cls.__new__(cls)
        f.pixel_ft = float(pixel_ft); f.x0, f.y0 = x0, y0
        f.shape = masks['any'].shape[:2]
        f.valid = np.ones(f.shape, bool) if valid is None else valid.astype(bool)
        f.crop = None
        f.blue_meta = {}
        f._derive(masks)
        return f

    def lookup(self, arr: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nearest-pixel values of ``arr`` at aerial points; second array says which points were inside the footprint."""
        q = np.round(np.asarray(pts, np.float64) - [self.x0, self.y0]).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < self.shape[1]) & (q[:, 1] < self.shape[0])
        ok[ok] = self.valid[q[ok, 1], q[ok, 0]]
        v = np.zeros(len(q), arr.dtype)
        v[ok] = arr[q[ok, 1], q[ok, 0]]
        return v, ok

    def usable(self, pts: np.ndarray, kind: str, region: np.ndarray | None = None) -> np.ndarray:
        """Samples that count: inside the footprint (and region); for 'hc' also not under a car/shadow."""
        _, ok = self.lookup(self.valid, pts)
        if kind == 'hc':
            occ, _ = self.lookup(self.masks['occluded'], pts)
            ok &= ~occ
        if region is not None:
            r, _ = self.lookup(region, pts)
            ok &= r
        return ok

    def fit(self, segs: list[np.ndarray], kind: str) -> float:
        """Mean softened paint along segments (used to choose a stripe phase)."""
        if not segs:
            return 0.
        pts = np.concatenate([sample_polyline(s, SAMPLE_FT / self.pixel_ft) for s in segs])
        v, _ = self.lookup(self.soft(kind), pts)
        ok = self.usable(pts, kind)
        return float(v[ok].mean()) if ok.any() else 0.

    def on_counts(self, segs: list[np.ndarray], kind: str, region: np.ndarray | None = None) -> tuple[int, int]:
        """(samples on paint, samples that count) along segments."""
        if not segs:
            return 0, 0
        pts = np.concatenate([sample_polyline(s, SAMPLE_FT / self.pixel_ft) for s in segs])
        d, _ = self.lookup(self.dist(kind), pts)
        ok = self.usable(pts, kind, region)
        return int(np.sum(ok & (d * self.pixel_ft <= ON_PAINT_FT))), int(ok.sum())


def best_phase_stripes(poly, angle_deg: float, pitch_px: float, field: PaintField | None,
                       kind: str) -> tuple[list[np.ndarray], float | None, float | None]:
    """Stripes inside ``poly`` at the given angle/pitch, with the phase that best fits the aerial paint
    (no flatness check; ``fit_family`` adds it). Without a paint field the phase is 0.
    Returns (segments, phase_px, fit score)."""
    if not pitch_px or pitch_px <= 0 or poly.is_empty:
        return [], None, None
    if field is None:
        return hatch_segments(poly, angle_deg, pitch_px, 0.), 0., None
    best = None
    for ph in np.arange(PHASE_STEPS) * pitch_px / PHASE_STEPS:
        segs = hatch_segments(poly, angle_deg, pitch_px, float(ph))
        f = field.fit(segs, kind)
        if best is None or f > best[2]:
            best = (segs, float(ph), f)
    return best


def _family(clip, angle_deg, pitch_px, drawn=None, source='') -> dict:
    """One stripe family: clip geometry, angle and pitch (aerial px), and the trace's own stripes if any."""
    return dict(clip=clip, angle_deg=None if angle_deg is None else float(angle_deg),
                pitch_px=None if not pitch_px else float(pitch_px), drawn=drawn, source=source)


def _family_from_stripes(clip, segs: list[np.ndarray], source: str) -> dict:
    st = stripe_stats([segs])
    return _family(clip, st['angle_deg'], st['spacing_px'], drawn=list(segs), source=source)


def fit_family(fam: dict, field: PaintField | None, kind: str) -> dict:
    """Best-phase, as-drawn and phase-averaged stripes of one family (keeps its angle and pitch)."""
    a, p, clip, drawn = fam['angle_deg'], fam['pitch_px'], fam['clip'], fam['drawn']
    out = dict(fam)
    if a is None or not p or clip is None or clip.is_empty:
        out.update(stripes_best=list(drawn or []), stripes_drawn=list(drawn or []), phase_note='no pitch: as drawn',
                   flat=None, fit_min=None, fit_max=None, phase_avg_on=None, phase_avg_n=None)
        return out
    phases = np.arange(PHASE_STEPS) * p / PHASE_STEPS
    if field is None:
        best = drawn if drawn is not None else hatch_segments(clip, a, p, 0.)
        out.update(stripes_best=best, stripes_drawn=drawn if drawn is not None else best,
                   phase_note='no paint field: as drawn' if drawn is not None else 'no paint field: fixed phase 0',
                   flat=None, fit_min=None, fit_max=None, phase_avg_on=None, phase_avg_n=None)
        return out
    sets = [hatch_segments(clip, a, p, float(ph)) for ph in phases]
    fits = np.array([field.fit(s, kind) for s in sets])
    counts = np.array([field.on_counts(s, kind) for s in sets], np.float64)
    fmax, fmin = float(fits.max()), float(fits.min())
    flat = fmax < FLAT_FIT_ABS or (fmax - fmin) < FLAT_FIT_REL * fmax
    if flat:
        best = drawn if drawn is not None else sets[0]
        note = 'flat fit curve: as drawn' if drawn is not None else 'flat fit curve: fixed phase 0'
        ph = None if drawn is not None else 0.
    else:
        k = int(np.argmax(fits)); best = sets[k]; ph = float(phases[k])
        note = f'best phase {ph:.2f} px'
    out.update(stripes_best=best, stripes_drawn=drawn if drawn is not None else best, phase_best_px=ph,
               phase_note=note if drawn is not None else note + ' (no drawn phase: as drawn = generated)',
               flat=bool(flat), fit_min=fmin, fit_max=fmax,
               phase_avg_on=float(counts[:, 0].mean()), phase_avg_n=float(counts[:, 1].mean()))
    return out


def fit_stripes(feat: dict, field: PaintField | None) -> dict:
    """Fit every stripe family of a feature set with its category's mask; sets stripes (as drawn),
    stripes_best and stripe_sets on each zone/group. Records the fits in feat['phases']."""
    phases = []
    for cat in ('yellow_wedges', 'sign_zones', 'handicap_groups'):
        for x in feat.get(cat, []):
            fams = [fit_family(f, field, MASK_FOR[cat]) for f in x.get('families', [])]
            x['families'] = fams
            x['stripes'] = [s for f in fams for s in f['stripes_drawn']] if fams else list(x.get('stripes', []))
            x['stripes_best'] = [s for f in fams for s in f['stripes_best']] if fams else list(x['stripes'])
            x['stripe_sets'] = [f['stripes_drawn'] for f in fams] if fams else [x['stripes']]
            for f in fams:
                phases.append(dict(category=cat, id=x['id'], source=f['source'], note=f['phase_note'],
                                   fit_min=f['fit_min'], fit_max=f['fit_max'], flat=f['flat']))
    feat['phases'] = phases
    return feat


def add_families_from_stripes(feat: dict) -> dict:
    """Stripe families for features that only carry explicit stripes (v22): angle/pitch from the stripes."""
    for cat in ('yellow_wedges', 'sign_zones', 'handicap_groups'):
        for x in feat.get(cat, []):
            if 'families' in x or not x.get('stripes'):
                x.setdefault('families', [])
                continue
            clip = _group_union(x) if cat == 'handicap_groups' else _poly(x['polygon'])
            x['families'] = [_family_from_stripes(clip, x['stripes'], x.get('stripe_source', 'explicit'))]
    return feat


# ----------------------------------------------------------------------------- trace -> categories

def trace_to_overhead(trace: dict, meta: dict) -> tuple[np.ndarray, str]:
    """3x3 map from the trace's pixel frame to this overhead's (identity when the frames agree)."""
    ov = trace.get('overhead') or {}
    if 'to_feet' not in ov:
        return np.eye(3), 'trace has no overhead block; assumed to be in this overhead frame'
    A = np.asarray(ov['to_feet'], np.float64); B = np.asarray(meta['to_feet'], np.float64)
    if np.allclose(A, B, atol=1e-6, rtol=0):
        return np.eye(3), 'trace overhead.to_feet equals this overhead (within 1e-6): same pixel frame'
    return np.linalg.inv(B) @ A, 'trace overhead.to_feet differs: mapped through feet'


def classify_zone(z: dict) -> tuple[str | None, str]:
    """Category of one trace zone (type first, row link and colour only to break ties) and the rule used."""
    t, row, blue = z.get('type'), z.get('row'), z.get('color') == 'blue'
    if t in NON_STRIPED:
        return None, f'type {t}: not scored'
    if t in HANDICAP_TYPES:
        return ('handicap_groups', 'access_aisle tied to a row') if row else \
               ('sign_zones', 'access_aisle with no row (as v22 no-row access_aisle_area)')
    if t in WEDGE_TYPES:
        return 'yellow_wedges', f'type {t}'
    if t in SIGN_TYPES:
        return 'sign_zones', f'type {t}'
    if row:
        return ('handicap_groups', f'type {t}: blue, tied to a row') if blue else ('yellow_wedges', f'type {t}: tied to a row')
    return 'sign_zones', f'type {t}: no row'


CLASSIFICATION_RULE = ('type first: access_aisle -> handicap if tied to a row else sign zone; end_triangle/small_v/band '
                       '-> wedge; curb_zone -> sign zone; arrow/ada_symbol/island/crosswalk/stop_bar -> not scored; '
                       'other types: row + blue -> handicap, row -> wedge, no row -> sign zone. Zones listed in a group '
                       'are scored through that group; handicap zones in no group are clustered within '
                       f'{GROUP_CLUSTER_FT:.0f} ft into groups. Same rule with or without a groups key.')


def _cluster(polys: list[Polygon], gap_px: float) -> list[list[int]]:
    """Connected components of polygons closer than gap_px."""
    n = len(polys); lab = list(range(n))

    def root(i):
        while lab[i] != i:
            lab[i] = lab[lab[i]]; i = lab[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if polys[i].distance(polys[j]) <= gap_px:
                lab[root(i)] = root(j)
    out = {}
    for i in range(n):
        out.setdefault(root(i), []).append(i)
    return list(out.values())


def _zone_marks(z: dict, ring: np.ndarray) -> list[np.ndarray]:
    """Outline edges as polylines, leaving out edges the trace marks as not painted."""
    edges = z.get('edges')
    n = len(ring)
    closed = np.vstack([ring, ring[:1]])
    if not edges or len(edges) != n:
        return [closed]
    runs, cur = [], []
    for k in range(n):
        if edges[k].get('painted', True):
            if not cur:
                cur = [closed[k]]
            cur.append(closed[k + 1])
        elif cur:
            runs.append(np.array(cur)); cur = []
    if cur:
        runs.append(np.array(cur))
    return runs


def trace_features(trace: dict, label: str, M: np.ndarray | None = None, field: PaintField | None = None) -> dict:
    """A trace's four categories in aerial pixels (rules in the module docstring), stripes fitted."""
    M = np.eye(3) if M is None else np.asarray(M, np.float64)
    identity = np.allclose(M, np.eye(3))
    m = lambda a: register.apply_h(M, a)
    notes = []
    stall = []
    for r in trace.get('rows', []):
        for i, s in enumerate(r.get('stall_lines') or []):
            p = m(s)
            stall.append(dict(id=f"{r.get('id')}/s{i}", row=r.get('id'), seg=p[[0, -1]]))
        if r.get('kind') == 'double' and r.get('divider') and len(r['divider']) >= 2:
            stall.append(dict(id=f"{r.get('id')}/divider", row=r.get('id'), seg=m(r['divider'])[[0, -1]]))

    zones = {z['id']: z for z in trace.get('zones', []) if z.get('outline') and len(z['outline']) >= 3}
    in_group = {p.get('zone_id') for g in trace.get('groups') or [] for p in g.get('parts') or []}

    def families_for(z: dict, poly: Polygon, ring: np.ndarray) -> list[dict]:
        if z.get('stripes'):
            return [_family_from_stripes(poly, [m(s)[[0, -1]] for s in z['stripes']], 'explicit')]
        ang, sp = z.get('stripe_angle_deg'), z.get('stripe_spacing_px')
        if ang is None or not sp:
            return []
        a, s = _map_angle_spacing(M, ring.mean(0), float(ang), float(sp))
        return [_family(poly, a, s, None, 'angle+spacing, no phase')]

    def zone_rec(z: dict, cat: str, rule: str) -> dict:
        ring = m(z['outline']); poly = _poly(ring)
        fams = families_for(z, poly, ring)
        return dict(id=z['id'], row=z.get('row'), type=z.get('type'), color=z.get('color'), polygon=ring,
                    marks=_zone_marks(z, ring), families=fams, stripes=[], rule=rule,
                    stripe_source=fams[0]['source'] if fams else 'none (no stripe angle/spacing)')

    cats = dict(yellow_wedges=[], sign_zones=[], handicap_groups=[])
    rules = {}
    for z in zones.values():
        if z['id'] in in_group:
            rules[z['id']] = 'in a group'
            continue
        cat, rule = classify_zone(z)
        rules[z['id']] = f'{cat}: {rule}' if cat else rule
        if cat:
            cats[cat].append(zone_rec(z, cat, rule))

    groups = []
    for g in trace.get('groups') or []:
        parts = [dict(kind=p.get('kind'), polygon=m(p['polygon']), zone_id=p.get('zone_id'))
                 for p in g.get('parts') or [] if p.get('polygon') and len(p['polygon']) >= 3
                 and p.get('kind') != 'stall']      # the accessible stall itself is unpainted, not a blue shape
        union = unary_union([_poly(p['polygon']) for p in parts]) if parts else Polygon()
        gr = g.get('grid') or {}
        if g.get('stripes'):
            fams = [_family_from_stripes(union, [m(s)[[0, -1]] for s in g['stripes']], 'explicit')]
        elif gr.get('angle_deg') is not None and gr.get('pitch_px'):
            a, s = _map_angle_spacing(M, np.asarray(union.centroid.coords[0]) if not union.is_empty else np.zeros(2),
                                      float(gr['angle_deg']), float(gr['pitch_px']))
            if gr.get('phase_px') is not None and identity:
                fams = [_family(union, a, s, hatch_segments(union, a, s, float(gr['phase_px'])), 'grid with phase')]
            else:
                fams = [_family(union, a, s, None, 'grid, no phase' if identity else 'grid, phase dropped (frame mapped)')]
        else:
            fams = []
        groups.append(dict(id=g.get('id'), row=g.get('row'), parts=parts, families=fams, stripes=[],
                           marks=[_closed(p['polygon']) for p in parts], grid=g.get('grid'),
                           stripe_source=fams[0]['source'] if fams else 'none'))
    loose = cats.pop('handicap_groups')
    if loose:
        polys = [_poly(z['polygon']) for z in loose]
        gap = GROUP_CLUSTER_FT / (field.pixel_ft if field else 1.)
        if field is None:
            notes.append('no paint field: handicap clustering gap taken as 4 px')
        for idx in _cluster(polys, gap):
            zs = [loose[i] for i in idx]
            groups.append(dict(id='+'.join(z['id'] for z in zs), row=zs[0]['row'],
                               parts=[dict(kind='aisle' if z['type'] == 'access_aisle' else 'triangle',
                                           polygon=z['polygon'], zone_id=z['id']) for z in zs],
                               families=[f for z in zs for f in z['families']], stripes=[],
                               marks=[k for z in zs for k in z['marks']], grid=None,
                               stripe_source='; '.join(f"{z['id']}: {z['stripe_source']}" for z in zs)))
        notes.append(f'{len(loose)} handicap zone(s) in no group clustered within {GROUP_CLUSTER_FT:.0f} ft into groups')
    feat = dict(label=label, stall_lines=stall, yellow_wedges=cats['yellow_wedges'], handicap_groups=groups,
                sign_zones=cats['sign_zones'], notes=notes, classification=rules)
    return fit_stripes(feat, field)


def _map_angle_spacing(M: np.ndarray, at: np.ndarray, angle_deg: float, spacing: float) -> tuple[float, float]:
    """Angle (deg) and spacing (px) of a stripe family after mapping by M near point ``at`` (trace frame)."""
    if np.allclose(M, np.eye(3)):
        return angle_deg, spacing
    a = math.radians(angle_deg); d = np.array([math.cos(a), math.sin(a)]); n = np.array([-d[1], d[0]])
    p = register.apply_h(M, np.array([at, at + d * 10, at + n * spacing]))
    dd = p[1] - p[0]; ang = math.degrees(math.atan2(dd[1], dd[0])) % 180.
    nn = np.array([-math.sin(math.radians(ang)), math.cos(math.radians(ang))])
    return ang, abs(float((p[2] - p[0]) @ nn))


# ----------------------------------------------------------------------------- v22 coverage and linework

def _centroid(f: dict, cat: str) -> np.ndarray:
    if cat == 'stall_lines':
        return f['seg'].mean(0)
    if cat == 'handicap_groups':
        u = _group_union(f)
        return np.asarray(u.centroid.coords[0]) if not u.is_empty else np.array([np.nan, np.nan])
    return np.asarray(_poly(f['polygon']).centroid.coords[0])


def restrict(feat: dict, footprint: Polygon) -> dict:
    """Keep only features whose midpoint/centroid lies inside the footprint."""
    out = dict(feat)
    for cat in CATEGORIES:
        out[cat] = [f for f in feat[cat] if footprint.contains(Point(*_centroid(f, cat)))]
    return out


def v22_coverage(ref: dict, ft: float) -> Polygon:
    """Where v22 traced anything: its features grown by COVERAGE_FT."""
    r = COVERAGE_FT / ft
    geoms = [LineString(x['seg']).buffer(r) for x in ref['stall_lines']]
    geoms += [_poly(z['polygon']).buffer(r) for c in ('yellow_wedges', 'sign_zones') for z in ref[c]]
    geoms += [_group_union(g).buffer(r) for g in ref['handicap_groups']]
    return unary_union(geoms) if geoms else Polygon()


def v22_linework(ref: dict) -> list[tuple[str, np.ndarray]]:
    """v22's drawn line segments other than stripes: (kind, 2x2 segment)."""
    out = [('stall_line', x['seg'][[0, -1]]) for x in ref['stall_lines']]
    for c in ('yellow_wedges', 'sign_zones'):
        out += [(f'{c} ring', e) for z in ref[c] for e in _edges(_closed(z['polygon']))]
    for g in ref['handicap_groups']:
        out += [('handicap linework', e) for p in g['parts'] for e in _edges(_closed(p['polygon']))]
        out += [('handicap linework', e) for k in g.get('marks', []) for e in _edges(k)]
    return out


def linework_cover(seg: np.ndarray, linework: list[tuple[str, np.ndarray]], ft: float) -> tuple[float, str | None]:
    """Share of a line's length within LINEWORK_FT of v22 linework running the same way (within
    LINE_ANGLE_DEG), and the kind of linework that covers most of it."""
    pts = sample_polyline(seg, SAMPLE_FT / ft)
    a = _seg_angle(seg)
    hit = np.zeros(len(pts), bool); by = {}
    for kind, e in linework:
        if abs(_angle_diff(_seg_angle(e), a)) > LINE_ANGLE_DEG:
            continue
        h = _point_seg_dist(pts, e[0], e[-1]) * ft <= LINEWORK_FT
        if h.any():
            hit |= h; by[kind] = by.get(kind, 0) + int(h.sum())
    return float(hit.mean()), (max(by, key=by.get) if by else None)


# ----------------------------------------------------------------------------- matching

def _stats(v) -> dict:
    v = np.asarray(v, np.float64)
    return dict(median=float(np.median(v)) if len(v) else None, p90=float(np.percentile(v, 90)) if len(v) else None)


def line_pair(A: np.ndarray, B: np.ndarray) -> dict | None:
    """Trace line B in the frame of v22 line A (px): angle difference, overlap along A as a share of
    the shorter line, lateral offset over the overlap, and where B starts/ends relative to A's ends."""
    a0, a1 = A[0], A[-1]; LA = float(np.linalg.norm(a1 - a0)); LB = float(np.linalg.norm(B[-1] - B[0]))
    if LA < 1e-9 or LB < 1e-9:
        return None
    d = (a1 - a0) / LA; n = np.array([-d[1], d[0]])
    tb = (B[[0, -1]] - a0) @ d; nb = (B[[0, -1]] - a0) @ n
    if tb[0] > tb[1]:
        tb, nb = tb[::-1], nb[::-1]
    lo, hi = max(0., float(tb[0])), min(LA, float(tb[1]))
    ov = hi - lo
    if ov <= 0:
        lateral = math.inf
    else:
        span = float(tb[1] - tb[0])
        at = lambda t: float(nb[0] + (nb[1] - nb[0]) * ((t - tb[0]) / span if span > 1e-9 else 0.))
        u, v = at(lo), at(hi)                      # mean |offset| of B over the overlap (B may cross A)
        lateral = .5 * (abs(u) + abs(v)) if u * v >= 0 else (u * u + v * v) / (2. * (abs(u) + abs(v)))
    return dict(angle=abs(_angle_diff(_seg_angle(B), _seg_angle(A))), overlap=max(0., ov) / min(LA, LB),
                lateral=lateral, t0=float(tb[0]), t1=float(tb[1]), LA=LA, lo=lo, hi=hi)


def match_lines(ref: list[dict], tr: list[dict], ft: float) -> dict:
    """Compatible (v22, trace) line pairs: mean lateral offset <= LINE_LATERAL_FT, angle <= LINE_ANGLE_DEG,
    overlap >= LINE_OVERLAP of the shorter line. Many-to-one in both directions. Returns pairs (i, j, info)
    and the hits per side."""
    pairs = []
    ref_hits = {i: [] for i in range(len(ref))}; tr_hits = {j: [] for j in range(len(tr))}
    if not ref or not tr:
        return dict(pairs=pairs, ref_hits=ref_hits, tr_hits=tr_hits)
    bb = lambda s: (s.min(0) - LINE_LATERAL_FT / ft, s.max(0) + LINE_LATERAL_FT / ft)
    rb = [bb(x['seg']) for x in ref]; tb = [bb(x['seg']) for x in tr]
    for i, a in enumerate(ref):
        for j, b in enumerate(tr):
            if np.any(rb[i][1] < tb[j][0]) or np.any(tb[j][1] < rb[i][0]):
                continue
            info = line_pair(a['seg'], b['seg'])
            if info and info['angle'] <= LINE_ANGLE_DEG and info['overlap'] >= LINE_OVERLAP \
                    and info['lateral'] * ft <= LINE_LATERAL_FT:
                pairs.append((i, j, info)); ref_hits[i].append(j); tr_hits[j].append(i)
    return dict(pairs=pairs, ref_hits=ref_hits, tr_hits=tr_hits)


def score_lines(R: list[dict], T: list[dict], ft: float, ref_feat: dict | None = None,
                coverage: Polygon | None = None) -> dict:
    """Stall-line numbers: matched / missing / extra (inside v22 coverage) and errors over every match."""
    res = match_lines(R, T, ft)
    info = {(i, j): x for i, j, x in res['pairs']}
    per_ref = []
    for i, js in res['ref_hits'].items():
        if not js:
            continue
        xs = [info[i, j] for j in js]
        LA = xs[0]['LA']
        t0, t1 = min(x['t0'] for x in xs), max(x['t1'] for x in xs)
        iv = sorted((x['lo'], x['hi']) for x in xs); cov, cur = 0., None
        for lo, hi in iv:
            if cur is None or lo > cur[1]:
                cov += (cur[1] - cur[0]) if cur else 0.; cur = [lo, hi]
            else:
                cur[1] = max(cur[1], hi)
        cov += cur[1] - cur[0]
        w = np.array([x['hi'] - x['lo'] for x in xs])
        strict = any(x['lateral'] * ft <= STRICT_LATERAL_FT and x['angle'] <= STRICT_ANGLE_DEG for x in xs)
        per_ref.append(dict(i=i, strict=strict, lateral_ft=float(np.average([x['lateral'] for x in xs], weights=w)) * ft,
                            angle_deg=float(np.average([x['angle'] for x in xs], weights=w)),
                            end_err_ft=[abs(t0) * ft, abs(t1 - LA) * ft], covered_share=cov / LA))
    unmatched = [j for j, h in res['tr_hits'].items() if not h]
    lw = v22_linework(ref_feat) if ref_feat else []
    covered, by = [], {}
    for j in unmatched:
        share, kind = linework_cover(T[j]['seg'], lw, ft) if lw else (0., None)
        if share >= LINEWORK_COVER:
            covered.append(j); by[kind] = by.get(kind, 0) + 1
    rest = [j for j in unmatched if j not in covered]
    inside = [j for j in rest if coverage is None or coverage.contains(Point(*T[j]['seg'].mean(0)))]
    outside = [j for j in rest if j not in inside]
    matched = len(per_ref)
    out = dict(count=len(T), v22_count=len(R), matched=matched, missing=len(R) - matched,
               extra=len(inside), extra_outside_coverage=len(outside),
               matched_within_1ft_5deg=sum(p['strict'] for p in per_ref),
               trace_matched=sum(bool(h) for h in res['tr_hits'].values()),
               covered_by_v22_linework=len(covered), covered_by_kind=by,
               splits=sum(len(h) > 1 for h in res['ref_hits'].values()),
               merges=sum(len(h) > 1 for h in res['tr_hits'].values()),
               lateral_err_ft=_stats([p['lateral_ft'] for p in per_ref]),
               angle_err_deg=_stats([p['angle_deg'] for p in per_ref]),
               end_err_ft=_stats([e for p in per_ref for e in p['end_err_ft']]),
               pair_end_err_ft=_stats([abs(e) * ft for _, _, x in res['pairs'] for e in (x['t0'], x['t1'] - x['LA'])]),
               v22_length_covered=_stats([p['covered_share'] for p in per_ref]))
    out['_pairs'] = [(R[i]['id'], T[j]['id'], round(x['lateral'] * ft, 3), round(x['angle'], 2), round(x['overlap'], 3),
                      round(x['t0'] * ft, 2), round((x['t1'] - x['LA']) * ft, 2)) for i, j, x in res['pairs']]
    out['_missing_ids'] = [R[i]['id'] for i, h in res['ref_hits'].items() if not h]
    out['_extra_ids'] = [T[j]['id'] for j in inside]
    out['_extra_outside_coverage_ids'] = [T[j]['id'] for j in outside]
    out['_covered_ids'] = [T[j]['id'] for j in covered]
    return out


def boundary_distance(a, b, step: float) -> float:
    """Symmetric mean distance between two polygon boundaries (px)."""
    def one(p, q):
        pts = sample_polyline(np.asarray(p.exterior.coords), step) if p.geom_type == 'Polygon' else \
            np.concatenate([sample_polyline(np.asarray(g.exterior.coords), step) for g in p.geoms])
        return float(np.mean(shapely.distance(shapely.points(pts), q.boundary)))
    return .5 * (one(a, b) + one(b, a))


def _iou(a, b) -> float:
    u = a.union(b).area
    return float(a.intersection(b).area / u) if u > 0 else 0.


def match_areas(P: list, Q: list, ft: float, iou_min: float = ZONE_IOU, centroid_ft: float | None = ZONE_CENTROID_FT) -> dict:
    """Coverage matching of v22 shapes P with trace shapes Q (shapely), many-to-one both ways.

    (i, j) are linked when they overlap and either their IoU >= iou_min, or one lies mostly
    (LINK_INSIDE) inside the other, or (centroid rule, zones only) their centroids are within
    centroid_ft. A v22 shape is matched when the union of its linked trace shapes covers it with
    IoU >= iou_min (or a centroid link); a trace shape is matched when linked to a matched v22 shape.
    """
    n, k = len(P), len(Q)
    link = np.zeros((n, k), bool); close = np.zeros((n, k), bool)
    for i, a in enumerate(P):
        for j, b in enumerate(Q):
            inter = a.intersection(b).area if a.intersects(b) else 0.
            if inter <= 0:
                continue
            c = centroid_ft is not None and a.centroid.distance(b.centroid) * ft <= centroid_ft
            close[i, j] = c
            link[i, j] = (_iou(a, b) >= iou_min or inter >= LINK_INSIDE * b.area or inter >= LINK_INSIDE * a.area or c)
    cov_iou = np.zeros(n); matched = np.zeros(n, bool)
    for i in range(n):
        js = np.flatnonzero(link[i])
        if len(js):
            cov_iou[i] = _iou(P[i], unary_union([Q[j] for j in js]))
            matched[i] = cov_iou[i] >= iou_min or close[i, js].any()
    tr_matched = (link & matched[:, None]).any(0) if n else np.zeros(k, bool)
    step = SAMPLE_FT / ft
    bd = {i: boundary_distance(P[i], unary_union([Q[j] for j in np.flatnonzero(link[i])]), step) * ft
          for i in range(n) if matched[i]}
    return dict(link=link, cov_iou=cov_iou, matched=matched, tr_matched=tr_matched, boundary_ft=bd,
                splits=int(sum(matched[i] and (link[i] & tr_matched).sum() > 1 for i in range(n))),
                merges=int(sum(tr_matched[j] and (link[:, j] & matched).sum() > 1 for j in range(k))))


def _union(zs: list[dict], key='polygon'):
    return unary_union([_poly(z[key]) for z in zs]) if zs else Polygon()


def _group_union(g: dict):
    return unary_union([_poly(p['polygon']) for p in g['parts']]) if g['parts'] else Polygon()


def _area_counts(R, T, res, Tgeoms, coverage) -> dict:
    un = [j for j in range(len(T)) if not res['tr_matched'][j]]
    inside = [j for j in un if coverage is None or coverage.contains(Tgeoms[j].representative_point())]
    return dict(matched=int(res['matched'].sum()), missing=int((~res['matched']).sum()), extra=len(inside),
                extra_outside_coverage=len(un) - len(inside), splits=res['splits'], merges=res['merges'],
                _extra_ids=[T[j]['id'] for j in inside],
                _extra_outside_coverage_ids=[T[j]['id'] for j in un if j not in inside],
                _missing_ids=[R[i]['id'] for i in range(len(R)) if not res['matched'][i]])


# ----------------------------------------------------------------------------- paint

def marks_of(f: dict, cat: str) -> list[np.ndarray]:
    """Every drawn outline polyline of one feature (stripes apart)."""
    if cat == 'stall_lines':
        return [f['seg']]
    return list(f.get('marks', []))


def area_of(f: dict, cat: str) -> list[np.ndarray]:
    """Filled polygons of one feature (for the evaluation region)."""
    if cat == 'stall_lines':
        return []
    if cat == 'handicap_groups':
        return [p['polygon'] for p in f['parts']]
    return [f['polygon']]


def _raster(field: PaintField, polylines: list[np.ndarray], polys: list[np.ndarray] = ()) -> np.ndarray:
    m = np.zeros(field.shape, np.uint8)
    off = np.array([field.x0, field.y0])
    for p in polys:
        cv.fillPoly(m, [np.round((np.asarray(p) - off) * 16).astype(np.int32)], 1, cv.LINE_8, 4)
    for p in polylines:
        cv.polylines(m, [np.round((np.asarray(p) - off) * 16).astype(np.int32)], False, 1, 1, cv.LINE_8, 4)
    return m.astype(bool)


def region_masks(field: PaintField, feats: list[dict]) -> dict:
    """Per category: all given traces' features (outlines + filled areas) dilated by 2 ft, inside the footprint."""
    r = int(math.ceil(REGION_FT / field.pixel_ft))
    se = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    out = {}
    for cat in CATEGORIES:
        lines = [k for f in feats for x in f.get(cat, []) for k in marks_of(x, cat)]
        polys = [k for f in feats for x in f.get(cat, []) for k in area_of(x, cat)]
        m = _raster(field, lines, polys).astype(np.uint8)
        out[cat] = cv.dilate(m, se).astype(bool) & field.valid
    return out


def _explained(field: PaintField, lines: list[np.ndarray], paint: np.ndarray) -> float | None:
    if not paint.any():
        return None
    if not lines:
        return 0.
    dd = cv.distanceTransform((~_raster(field, lines)).astype(np.uint8), cv.DIST_L2, 5)
    return float((paint & (dd * field.pixel_ft <= EXPLAINED_FT)).sum() / paint.sum())


def _share(a: tuple[int, int]) -> float | None:
    return a[0] / a[1] if a[1] else None


def paint_shares(field: PaintField, f: dict, cat: str, region: np.ndarray) -> dict:
    """Share of marks on paint and share of paint (inside the region) explained by the marks.

    Best phase (headline) and as drawn are given apart, and outline and stripe samples apart. Mark
    samples outside the region are not counted (the region holds every trace's features, so this only
    matters for the per-group handicap regions)."""
    kind = MASK_FOR[cat]
    feats = f[cat]
    outl = [k for x in feats for k in marks_of(x, cat)]
    best = [s for x in feats for s in x.get('stripes_best', [])]
    drawn = [s for x in feats for s in x.get('stripes', [])]
    paint = field.masks[kind] & region
    o, sb, sd = (field.on_counts(outl, kind, region), field.on_counts(best, kind, region),
                 field.on_counts(drawn, kind, region))
    out = dict(mask=kind, paint_px=int(paint.sum()), mark_samples=o[1] + sb[1],
               outline_on_paint=_share(o), on_paint=_share((o[0] + sb[0], o[1] + sb[1])),
               explained=_explained(field, outl + best, paint))
    if cat != 'stall_lines':
        fams = [fa for x in feats for fa in x.get('families', [])]
        pa = [fa for fa in fams if fa.get('phase_avg_n')]
        out.update(stripe_on_paint=_share(sb), stripe_families=len(fams),
                   stripe_families_flat=sum(bool(fa.get('flat')) for fa in fams),
                   stripe_families_without_drawn_phase=sum(fa.get('drawn') is None for fa in fams),
                   stripe_on_paint_phase_avg=(sum(fa['phase_avg_on'] for fa in pa) / sum(fa['phase_avg_n'] for fa in pa))
                   if pa else None)
        out['as_drawn'] = dict(stripe_on_paint=_share(sd), on_paint=_share((o[0] + sd[0], o[1] + sd[1])),
                               explained=_explained(field, outl + drawn, paint))
    return out


def _group_region(field: PaintField, g: dict) -> np.ndarray:
    m = _raster(field, [], [p['polygon'] for p in g['parts']]).astype(np.uint8)
    r = int(math.ceil(GROUP_REGION_FT / field.pixel_ft))
    return cv.dilate(m, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool) & field.valid


def group_reliability(field: PaintField, g: dict) -> dict:
    """How much visible faint blue a v22 handicap group holds, against the ring 2-8 ft around it."""
    inside = _raster(field, [], [p['polygon'] for p in g['parts']])
    grow = lambda ft_: cv.dilate(inside.astype(np.uint8), cv.getStructuringElement(
        cv.MORPH_ELLIPSE, (2 * int(math.ceil(ft_ / field.pixel_ft)) + 1,) * 2)).astype(bool)
    ring = grow(8.) & ~grow(2.)
    vis = field.valid & ~field.masks['occluded']
    blue = field.masks['faint_blue']
    n_in, n_ring = int((inside & vis).sum()), int((ring & vis).sum())
    b_in = int((blue & inside & vis).sum())
    d_in = b_in / n_in if n_in else 0.
    d_ring = float((blue & ring & vis).sum()) / n_ring if n_ring else 0.
    contrast = d_in / max(d_ring, 1e-3)
    reliable = b_in >= HC_MIN_BLUE_PX and contrast >= HC_MIN_CONTRAST
    return dict(blue_px=b_in, visible_share=n_in / max(1, int(inside.sum())), density_in=d_in, density_ring=d_ring,
                contrast=contrast, reliable=bool(reliable),
                why=None if reliable else (f'fewer than {HC_MIN_BLUE_PX} visible faint-blue px' if b_in < HC_MIN_BLUE_PX
                                           else f'faint blue inside only {contrast:.1f}x the ring around it'))


# ----------------------------------------------------------------------------- per-category scoring

def score_category(cat: str, ref: dict, tr: dict, ft: float, field: PaintField | None, region,
                   coverage: Polygon | None = None, hc_ctx: dict | None = None) -> dict:
    """All numbers for one category of one trace against v22."""
    R, T = ref[cat], tr[cat]
    if cat == 'stall_lines':
        out = score_lines(R, T, ft, ref, coverage)
    elif cat in ('yellow_wedges', 'sign_zones'):
        P = [_poly(z['polygon']) for z in R]; Q = [_poly(z['polygon']) for z in T]
        res = match_areas(P, Q, ft)
        out = dict(count=len(T), v22_count=len(R), **_area_counts(R, T, res, Q, coverage),
                   boundary_err_ft=_stats(list(res['boundary_ft'].values())),
                   iou_matched=_stats([res['cov_iou'][i] for i in range(len(R)) if res['matched'][i]]),
                   union_iou=_iou(_union(R), _union(T)))
        out['_pairs'] = [(R[i]['id'], [T[j]['id'] for j in np.flatnonzero(res['link'][i])], round(float(res['cov_iou'][i]), 3),
                          round(res['boundary_ft'][i], 2)) for i in range(len(R)) if res['matched'][i]]
    else:
        UR = [_group_union(g) for g in R]; UT = [_group_union(g) for g in T]
        res = match_areas(UR, UT, ft, ZONE_IOU, None)
        per = []
        for i, g in enumerate(R):
            js = [int(j) for j in np.flatnonzero(res['link'][i])]
            rs = stripe_stats(g.get('stripe_sets') or [g['stripes']])
            rec = dict(v22_id=g['id'], row=g.get('row'), trace_ids=[T[j]['id'] for j in js], matched=bool(res['matched'][i]),
                       iou=float(res['cov_iou'][i]), v22_angle_deg=rs['angle_deg'],
                       v22_spacing_ft=rs['spacing_px'] * ft if rs['spacing_px'] else None)
            if res['matched'][i]:
                ts = stripe_stats([s for j in js for s in (T[j].get('stripe_sets') or [T[j]['stripes']])])
                rec.update(boundary_err_ft=res['boundary_ft'][i], trace_stripes=ts['n'],
                           stripes_missing=int(ts['angle_deg'] is None or not ts['spacing_px']),
                           trace_angle_deg=ts['angle_deg'],
                           trace_spacing_ft=ts['spacing_px'] * ft if ts['spacing_px'] else None)
                if ts['angle_deg'] is not None and rs['angle_deg'] is not None:
                    rec['angle_diff_deg'] = abs(_angle_diff(ts['angle_deg'], rs['angle_deg']))
                if rec.get('trace_spacing_ft') and rec.get('v22_spacing_ft'):
                    rec['spacing_diff_ft'] = rec['trace_spacing_ft'] - rec['v22_spacing_ft']
                    rec['spacing_diff_pct'] = 100. * rec['spacing_diff_ft'] / rec['v22_spacing_ft']
                    rec['spacing_diff_abs_pct'] = abs(rec['spacing_diff_pct'])
                rec['stripes_pass'] = int(not rec['stripes_missing'] and rec.get('angle_diff_deg', 1e9) <= STRIPE_OK_DEG
                                          and rec.get('spacing_diff_abs_pct', 1e9) <= STRIPE_OK_PCT)
            per.append(rec)
        m = [p for p in per if p['matched']]
        out = dict(count=len(T), v22_count=len(R), **_area_counts(R, T, res, UT, coverage),
                   union_iou=_iou(unary_union(UR) if UR else Polygon(), unary_union(UT) if UT else Polygon()),
                   boundary_err_ft=_stats([p['boundary_err_ft'] for p in m]),
                   iou_matched=_stats([p['iou'] for p in m]),
                   stripes_missing_groups=sum(p['stripes_missing'] for p in m),
                   stripe_pass=sum(p['stripes_pass'] for p in m),
                   stripe_fail=len(R) - sum(p['stripes_pass'] for p in m),
                   angle_diff_deg=_stats([p['angle_diff_deg'] for p in m if 'angle_diff_deg' in p]),
                   spacing_diff_abs_pct=_stats([p['spacing_diff_abs_pct'] for p in m if 'spacing_diff_abs_pct' in p]),
                   groups=per)
        if field is not None and hc_ctx:
            for p, g in zip(per, R):
                rel = hc_ctx['reliability'][g['id']]
                ps = paint_shares(field, tr, cat, hc_ctx['regions'][g['id']])
                p['paint'] = dict(ps, reliable=rel['reliable'])
                if not rel['reliable']:
                    p['paint'].update(on_paint=None, explained=None, stripe_on_paint=None, outline_on_paint=None,
                                      unreliable_because=rel['why'])
            if hc_ctx['region_all'] is not None:
                out['paint'] = paint_shares(field, tr, cat, hc_ctx['region_all'])
                out['paint'].update(groups_used=len(hc_ctx['reliable_ids']), _groups_used_ids=hc_ctx['reliable_ids'])
            else:
                out['paint'] = dict(mask=MASK_FOR[cat], on_paint=None, explained=None,
                                    note='no v22 group holds a usable faint-blue signal')
            return out
    if field is not None:
        out['paint'] = paint_shares(field, tr, cat, region[cat])
    return out


# ----------------------------------------------------------------------------- whole run

def load_trace(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def prepare(v22_dir: str | Path, overhead_dir: str | Path, registration: str | Path | dict | None = None,
            aerial: np.ndarray | None = None, meta: dict | None = None) -> dict:
    """Aerial, registration, footprint, v22 features and the paint field: everything traces are scored against."""
    if aerial is None or meta is None:
        aerial, meta = register.read_overhead(overhead_dir)
    if registration is None:
        reg = register.run(v22_dir, overhead_dir, aerial, meta)
    elif isinstance(registration, dict):
        reg = registration
    else:
        reg = register.load(registration)
    H = np.asarray(reg['H_v22_to_aerial'], np.float64)
    fp_ring = register.footprint(H, tuple(reg['source_size']))
    ft = float(meta['pixel_ft'])
    field = PaintField(aerial, fp_ring, ft)
    ref = fit_stripes(add_families_from_stripes(v22.load(v22_dir, H)), field)
    return dict(aerial=aerial, meta=meta, reg=reg, H=H, footprint=_poly(fp_ring), footprint_ring=fp_ring,
                ft=ft, field=field, v22=ref)


def handicap_context(field: PaintField, ref: dict) -> dict:
    """Per v22 group: paint region and reliability; the union region of the reliable groups."""
    regions = {g['id']: _group_region(field, g) for g in ref['handicap_groups']}
    rel = {g['id']: group_reliability(field, g) for g in ref['handicap_groups']}
    ok = [k for k, r in rel.items() if r['reliable']]
    allr = None
    for k in ok:
        allr = regions[k] if allr is None else (allr | regions[k])
    return dict(regions=regions, reliability=rel, reliable_ids=ok, region_all=allr)


def score_all(ctx: dict, traces: dict[str, str | Path | dict]) -> tuple[dict, dict]:
    """Score v22 plus the named traces. Returns (scores, features-by-label)."""
    feats = {'v22': restrict(ctx['v22'], ctx['footprint'])}
    frame_notes = {}
    for label, t in traces.items():
        tr = load_trace(t) if not isinstance(t, dict) else t
        M, note = trace_to_overhead(tr, ctx['meta'])
        frame_notes[label] = note
        feats[label] = restrict(trace_features(tr, label, M, ctx['field']), ctx['footprint'])
    region = region_masks(ctx['field'], list(feats.values()))
    coverage = v22_coverage(feats['v22'], ctx['ft'])
    hc = handicap_context(ctx['field'], feats['v22'])
    scores = {}
    for label, f in feats.items():
        scores[label] = {cat: score_category(cat, feats['v22'], f, ctx['ft'], ctx['field'], region, coverage, hc)
                         for cat in CATEGORIES}
        scores[label]['_notes'] = list(f.get('notes', [])) + ([frame_notes[label]] if label in frame_notes else [])
        scores[label]['_stripe_phases'] = f.get('phases', [])
        if 'classification' in f:
            scores[label]['_classification'] = f['classification']
    scores['_meta'] = dict(
        traces=list(feats), pixel_ft=ctx['ft'],
        evaluation_region='per category: union of the features of ALL scored traces (' + ', '.join(feats) +
                          f') dilated by {REGION_FT} ft, inside the v22 footprint; paint-explained shares depend on this set. '
                          f'Handicap: per v22 group, the group grown by {GROUP_REGION_FT} ft (trace-independent); the '
                          'category numbers use the reliable groups only',
        classification=CLASSIFICATION_RULE,
        line_matching=f'mean lateral offset over the overlap <= {LINE_LATERAL_FT} ft, angle <= {LINE_ANGLE_DEG} deg, '
                      f'overlap >= {LINE_OVERLAP:.0%} of the shorter line; many-to-one both ways (splits/merges counted); '
                      f'matched_within_1ft_5deg counts the v22 lines matched within {STRICT_LATERAL_FT} ft and '
                      f'{STRICT_ANGLE_DEG} deg; a trace line in no pair that lies within {LINEWORK_FT} ft of v22 linework '
                      f'(wedge/sign rings, handicap strokes and part rings, v22 lines; same direction) over >= '
                      f'{LINEWORK_COVER:.0%} of its length is covered, not extra; end_err_ft is per matched v22 line '
                      'against the union extent of its trace lines, pair_end_err_ft per pair',
        area_matching=f'coverage IoU >= {ZONE_IOU} of the v22 shape with the union of its linked trace shapes (zones '
                      f'also: overlapping and centroids within {ZONE_CENTROID_FT} ft); linked = overlapping and IoU >= '
                      f'{ZONE_IOU} or one {LINK_INSIDE:.0%} inside the other; handicap groups by IoU only',
        extras=f'extra = unmatched trace features inside v22 coverage (v22 features grown {COVERAGE_FT} ft); '
               'extra_outside_coverage reported apart',
        stripes='every stripe family of every trace (v22 included) is re-phased to its best phase on the category mask, '
                'keeping its angle and pitch: paint.* are best phase, paint.as_drawn.* the trace\'s own stripes '
                '(families with only angle+spacing are generated at best phase in both); stripe_on_paint_phase_avg is '
                f'the mean over all {PHASE_STEPS} phases. A flat fit curve (max < {FLAT_FIT_ABS} or max-min < '
                f'{FLAT_FIT_REL:.0%} of max) keeps the drawn stripes, or phase 0, instead of a best phase',
        paint_masks={cat: f'{MASK_FOR[cat]}: {MASK_TEXT[MASK_FOR[cat]]}' for cat in CATEGORIES},
        handicap_reliability=f'a v22 group\'s handicap paint numbers are null unless it holds >= {HC_MIN_BLUE_PX} '
                             f'visible faint-blue px at >= {HC_MIN_CONTRAST}x the density of the ring 2-8 ft around it',
        handicap_groups_reliability=hc['reliability'],
        faint_blue=ctx['field'].blue_meta,
        thresholds=dict(line_lateral_ft=LINE_LATERAL_FT, line_angle_deg=LINE_ANGLE_DEG, line_overlap=LINE_OVERLAP,
                        strict_lateral_ft=STRICT_LATERAL_FT, strict_angle_deg=STRICT_ANGLE_DEG,
                        linework_ft=LINEWORK_FT, linework_cover=LINEWORK_COVER, zone_iou=ZONE_IOU, zone_centroid_ft=ZONE_CENTROID_FT,
                        link_inside=LINK_INSIDE, coverage_ft=COVERAGE_FT, sample_ft=SAMPLE_FT, on_paint_ft=ON_PAINT_FT,
                        explained_ft=EXPLAINED_FT, region_ft=REGION_FT, group_region_ft=GROUP_REGION_FT,
                        group_cluster_ft=GROUP_CLUSTER_FT, flat_fit_abs=FLAT_FIT_ABS, flat_fit_rel=FLAT_FIT_REL,
                        hc_min_blue_px=HC_MIN_BLUE_PX, hc_min_contrast=HC_MIN_CONTRAST,
                        stripe_ok_deg=STRIPE_OK_DEG, stripe_ok_pct=STRIPE_OK_PCT),
        v22_categories={cat: [x['id'] for x in feats['v22'][cat]] for cat in CATEGORIES},
        v22_mapping=v22.MAPPING,
        v22_excluded_rendered=ctx['v22'].get('excluded_rendered', []))
    return scores, feats


NOT_FOR_TRACER = ('trace_ids', 'v22_id', 'row', 'v22_angle_deg', 'v22_spacing_ft', 'trace_angle_deg',
                  'trace_spacing_ft', 'spacing_diff_ft', 'spacing_diff_pct', 'covered_by_kind')
GROUP_KEYS_FOR_TRACER = ('matched', 'iou', 'boundary_err_ft', 'angle_diff_deg', 'spacing_diff_abs_pct',
                         'trace_stripes', 'stripes_missing', 'stripes_pass', 'paint')
# ids, signed differences and absolute stripe geometry stay with the grader: with the trace's own
# stripes a signed spacing difference would give back v22's exact pitch. Only |angle diff| and
# |spacing diff %| per group go to the tracer.


def _numbers(d):
    """Strip ids, pairs and coordinates, keep numbers (recursively)."""
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            if k.startswith('_') or k in NOT_FOR_TRACER:
                continue
            if k == 'groups' and isinstance(v, list):
                v = [{kk: g[kk] for kk in GROUP_KEYS_FOR_TRACER if kk in g} for g in v]
            n = _numbers(v)
            if n is not None:
                out[k] = n
        return out
    if isinstance(d, list):
        out = [_numbers(v) for v in d]
        return [v for v in out if v is not None]
    if isinstance(d, (bool, np.bool_)):
        return bool(d)
    if isinstance(d, (int, float, np.integer, np.floating)):
        return round(float(d), 4)
    return None


def scores_only(trace_path: str | Path, overhead_dir: str | Path, v22_dir: str | Path,
                registration: str | Path | dict | None = None) -> dict:
    """Plain numbers per category for one trace (no geometry, no coordinates, no ids, no signed
    stripe differences).

    This is what the tracer may be shown between rounds. The evaluation region for the
    paint-explained share is this trace's and v22's features only.
    """
    ctx = prepare(v22_dir, overhead_dir, registration)
    scores, _ = score_all(ctx, {'trace': trace_path})
    return {cat: _numbers(scores['trace'][cat]) for cat in CATEGORIES}
