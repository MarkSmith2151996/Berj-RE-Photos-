"""`python -m pipeline.v3.lines loop`: trace, place, judge each region, fix, repeat."""
import argparse
import copy
import json
import math
import random
import shutil
import signal
import sys
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np
from shapely.geometry import LineString, Point, Polygon

from . import rules
from .judge import Judge, card, draw, region_box
from .place import Placer, sample, sim
from .site import Site, tf

SLOPE_STEP, SLOPE_MAX = .04, 3      # stall-slope sweep on the photo: steps of 0.04 (about 2 degrees), 3 steps each way (about 7 degrees)
ROUNDS = 5
RETYPE_IOU = .45      # a wedge may change type only to a shape that still overlaps what was traced


def jsonable(o):
    if isinstance(o, dict): return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)): return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)): return o.item()
    if isinstance(o, Path): return str(o)
    return o


class State:
    """The whole placement: rule model, photo-wide map and one rigid delta per group."""

    def __init__(self, model, hg):
        self.model = model; self.hg = hg; self.delta = {}; self.drop = set(); self.log = []

    def clone(self):
        s = State(copy.deepcopy(self.model), self.hg.copy())
        s.delta = {k: v.copy() for k, v in self.delta.items()}; s.drop = set(self.drop); s.log = list(self.log)
        return s

    def groups(self):
        """group id -> primitives in feet, after that group's rigid delta."""
        out = {}
        for p in rules.primitives(self.model, self.drop):
            d = self.delta.get(p['group'])
            out.setdefault(p['group'], []).append(p if d is None else dict(p, pts=tf(d, p['pts']), **({'ring': tf(d, p['ring'])} if 'ring' in p else {})))
        return out

    def row_axis(self, g):
        m = self.model['rows'].get(g)
        return (m['u'], m['pitch']) if m else (np.array([1., 0.]), 9.)


def regions_of(state):
    """Region = a row with its wedges; a free zone joins the nearest row within 60 ft, else stands alone."""
    groups = state.groups(); rows = [g for g in groups if g in state.model['rows']]
    cent = {g: np.vstack([p['pts'] for p in ps]).mean(axis=0) for g, ps in groups.items()}
    out = {g: [g] for g in rows}
    for g in groups:
        if g in out: continue
        near = min(rows, key=lambda r: np.linalg.norm(cent[r] - cent[g]), default=None)
        if near is not None and np.linalg.norm(cent[near] - cent[g]) < 150: out[near].append(g)
        else: out[g] = [g]
    return out


def numeric(placer, state, members, groups, min_share):
    """Deterministic checks a pass also needs."""
    prims = [p for g in members for p in groups.get(g, [])]
    on = tot = 0
    for p in prims:
        if p['cls'] not in ('stall', 'divider', 'wedge'): continue
        pts, _ = sample([p], .75)
        q = tf(state.hg, pts); v = placer.visible(q)
        if v.sum() < 10: continue
        tot += 1; on += float((placer.dist(q[v]) <= placer.tol).mean()) >= .5
    share = on / tot if tot >= 3 else None
    loose = []
    for z in state.model['zones']:
        if z['id'] in state.drop or 'undrawn' in z or z.get('params') is None or z.get('row') not in members: continue
        m = state.model['rows'][z['row']]
        ring, _ = rules.construct(m, z['type'], z['params'])
        if ring is None: continue
        lo, hi = rules.span(m)
        nodes = np.array([rules.node(m, i, s_) for i in range(lo - 4, hi + 5) for s_ in ('a', '0', 'b')])
        at_node = [np.linalg.norm(nodes - v, axis=1).min() < .3 for v in ring]      # nodes carry their snapped shift
        joined = sum(at_node)
        on_line = sum(a or min(abs(v[1]), abs(v[1] - m['wa']), abs(v[1] + m['wb'])) < .05 for a, v in zip(at_node, ring))
        if (joined < 1 and z['type'] != 'access_aisle') or on_line < 2: loose.append(z['id'])      # an aisle's edges need not be lattice lines
    polys = []
    for g in members:
        for p in groups.get(g, []):
            if p['cls'] == 'wedge' and (p['closed'] or 'ring' in p):      # a zone drawn as painted runs keeps its ring on the first run
                try: polys.append((p['id'], Polygon(p.get('ring', p['pts'])).buffer(0)))
                except Exception: pass
    overlaps = [(a, b) for i, (a, pa) in enumerate(polys) for b, pb in polys[i + 1:] if pa.intersection(pb).area > 4.]
    ok = (share is None or share >= min_share) and not loose and not overlaps
    return dict(line_share=None if share is None else round(share, 3), lines_measured=tot, loose_wedges=loose,
                overlaps=overlaps, ok=bool(ok))


# ---- planted wrong regions -------------------------------------------------
def plant(state, members, groups, kind):
    """A deliberately wrong copy of one region's primitives, or None when the fault would not show."""
    row = next((g for g in members if g in state.model['rows']), None)
    prims = [dict(p) for g in members for p in groups.get(g, [])]
    if kind == 'half_stall_shift' and row:
        m = state.model['rows'][row]; d = m['u'] * m['pitch'] * .5
        return [dict(p, pts=p['pts'] + d) if p['group'] == row else p for p in prims]
    wedges = [p for p in prims if p['cls'] == 'wedge' and p['closed'] and len(p['pts']) >= 3]
    if kind == 'missing_wedge_edge' and wedges:
        w = max(wedges, key=lambda p: Polygon(p['pts']).area)
        r = np.asarray(w['pts']); e = np.linalg.norm(np.roll(r, -1, axis=0) - r, axis=1); k = int(np.argmax(e))
        opened = np.roll(r, -(k + 1), axis=0)      # polyline that leaves the longest edge undrawn
        return [dict(p, pts=opened, closed=False, open=True) if p is w else p for p in prims]
    if kind == 'swapped_wedge_type' and row:
        m = state.model['rows'][row]
        for z in state.model['zones']:
            if z.get('row') != row or z.get('params') is None or z['id'] in state.drop: continue
            end = z.get('end', 'end'); sides = ('a' if m['wa'] > 0 else '') + ('b' if m['wb'] > 0 else '')
            shape = z.get('shape', z['type'])
            other = ('small_v', dict(end=end, side=sides[0])) if shape == 'band' else ('band', dict(end=end, sides=sides, depth=m['pitch'] * 1.5))
            ring, _ = rules.construct(m, *other)
            if ring is None: continue
            d = state.delta.get(row); ring = rules.pt(m, ring); ring = ring if d is None else tf(d, ring)
            fake = dict(z, type=other[0], ring=ring, params=None, row=None, extra=[])
            out = [p for p in prims if not p['id'].startswith(z['id'])]
            out.append(dict(id=z['id'], group=row, cls='wedge', pts=ring, closed=True, color=z['color']))
            out += [dict(id=f"{z['id']}/h{k}", group=row, cls='stripe', pts=s, closed=False, color=z['color'])
                    for k, s in enumerate(rules.stripes(fake))]
            return out
    return None


# ---- fixer: structural moves only -------------------------------------------
def moves(state, members, failures, placer):
    """Candidate structural moves for one region: (name, new_state)."""
    kinds = {f.get('kind') for f in failures} or {'other'}
    every = bool(kinds & {'layout_mismatch', 'other'}) or not kinds
    out = []
    row = next((g for g in members if g in state.model['rows']), None)
    def shifted(name, group, vec=None, rot=0.):
        s = state.clone(); d = s.delta.get(group, np.eye(3))
        c = np.vstack([p['pts'] for p in state.groups()[group]]).mean(axis=0)
        cs, sn = math.cos(rot), math.sin(rot)
        r = np.array([[cs, -sn, c[0] - cs * c[0] + sn * c[1]], [sn, cs, c[1] - sn * c[0] - cs * c[1]], [0, 0, 1.]])
        t = np.eye(3)
        if vec is not None: t[:2, 2] = vec
        s.delta[group] = t @ r @ d
        for g in members:      # wedges and free zones in the region move with their row
            if g != group and g not in s.model['rows']: s.delta[g] = t @ r @ s.delta.get(g, np.eye(3))
        out.append((name, s))
    if row:
        m = state.model['rows'][row]; u, n, p = m['u'], m['n'], m['pitch']
        if every or kinds & {'row_shifted_along', 'missing_line', 'extra_line', 'wedge_detached'}:
            for k in (-1, -.5, -.25, .25, .5, 1): shifted(f'shift row {k:+} stall along', row, u * p * k)
        if every or kinds & {'row_shifted_across', 'missing_line'}:
            for k in (-2, -1, 1, 2): shifted(f'shift row {k:+} ft across', row, n * k)
        if every or 'row_rotated' in kinds:
            for k in (-1., -.5, .5, 1.): shifted(f'rotate row {k:+} deg', row, None, math.radians(k))
        # judge-directed move: photo px -> feet through the local map
        for f in failures:
            mv, at = f.get('move_px'), f.get('photo_px')
            if mv and at and len(mv) == 2 and len(at) == 2 and 2 < np.hypot(*mv) < .12 * placer.w:
                hi = np.linalg.inv(state.hg)
                vec = tf(hi, [[at[0] + mv[0], at[1] + mv[1]]])[0] - tf(hi, [at])[0]
                if np.isfinite(vec).all() and np.linalg.norm(vec) < 2.5 * p: shifted('judge-directed shift', row, vec)
        if every or kinds & {'missing_line', 'extra_line', 'wedge_detached', 'wedge_shape', 'layout_mismatch'}:
            for name, du0, dc in (('trim one stall at start', 1, -1), ('trim one stall at end', 0, -1),
                                  ('extend one stall at start', 1, 1), ('extend one stall at end', 0, 1)):
                if rules.count(m) + dc < 2 or any(r_ and r_[1] - r_[0] + dc < 0 for r_ in (m['ia'], m['ib'])): continue
                s = state.clone(); mm = s.model['rows'][row]
                for r_ in (mm['ia'], mm['ib']):
                    if r_: r_[0 if du0 else 1] += (-dc if du0 else dc)
                out.append((name, s))
        if every or kinds & {'wedge_shape', 'wedge_type', 'wedge_detached'}:
            for z in state.model['zones']:
                if z.get('row') != row or z['id'] in state.drop or z.get('params') is None: continue
                now = rules.to_row(m, z['ring']) if z.get('ring') is not None else None     # the wedge as first built from the trace
                for typ, params in z.get('alternatives', []):
                    if (typ, params) == (z['type'], z['params']): continue
                    # the overhead trace decides what the wedge is: a new type must still cover the traced
                    # wedge, and only a wedge complaint from the judge opens this move
                    if not kinds & {'wedge_shape', 'wedge_type', 'wedge_detached'} or z['declared'] not in rules.ROW_TYPES[:3]: continue
                    alt, _ = rules.construct(m, typ, params)
                    if now is None or alt is None or rules._iou(alt, now) < RETYPE_IOU: continue
                    s = state.clone(); zz = next(q for q in s.model['zones'] if q['id'] == z['id'])
                    zz['type'], zz['params'], zz['shape'] = typ, dict(params), typ
                    out.append((f"wedge {z['id']} -> {typ} {params}", s))
                if z['type'] == 'snapped':
                    for k in (-1, 1):
                        s = state.clone(); zz = next(q for q in s.model['zones'] if q['id'] == z['id'])
                        for q in zz['params']['verts']:
                            if q['kind'] == 'node': q['i'] += k
                            elif q['kind'] == 'line': q['u'] += k * p
                            else: q['uv'][0] += k * p
                        out.append((f"slide wedge {z['id']} {k:+} stall", s))
    else:
        g = members[0]
        for k in (-2, -1, 1, 2):
            shifted(f'shift zone {k:+} ft east', g, np.array([k, 0.])); shifted(f'shift zone {k:+} ft north', g, np.array([0., k]))
    return out


def region_score(placer, state, members):
    groups = state.groups()
    prims = [p for g in members for p in groups.get(g, [])]
    return placer.row_score(state.hg, prims) if prims else dict(score=-1)


def tune_row(placer, state, g):
    """Stall slope and half depths from the photo's paint (the row stays one regular lattice)."""
    m = state.model['rows'][g]
    def score(mm):
        trial = dict(rows={g: mm}, zones=[])
        d = state.delta.get(g)
        ps = [p if d is None else dict(p, pts=tf(d, p['pts'])) for p in rules.primitives(trial)]
        r = placer.row_score(state.hg, ps)
        return r['score'] if r['visible'] >= 40 else None
    base = score(m)
    if base is None: return None
    best = (base, m, 0)
    same = abs(m['ka'] - m['kb']) < .05
    da = (.88, .94, 1., 1.06, 1.12) if m['wa'] > 0 else (1.,)          # each half that exists gets its own depth
    db = (.88, .94, 1., 1.06, 1.12) if m['wb'] > 0 else (1.,)
    def sweep(ks):
        nonlocal best
        for k in ks:
            dk = k * SLOPE_STEP
            for fa in da:
                for fb in db:
                    mm = dict(m, ka=m['ka'] + dk, kb=m['kb'] + (dk if same else -dk), wa=m['wa'] * fa, wb=m['wb'] * fb)
                    sc = score(mm)
                    if sc is not None and sc > best[0] + 1e-9: best = (sc, mm, k)
    # The overhead sees the stall angle directly, so the photo may only correct it by a few degrees. A best slope at
    # the edge of the sweep is reported (`slope_at_limit`): it means the ground-to-photo map is off around this row.
    sweep(range(-SLOPE_MAX, SLOPE_MAX + 1))
    if best[0] < base + .02: return None
    mm = best[1]
    rep = dict(score=[round(base, 3), round(best[0], 3)], stall_angle_deg=[round(m['stall_angle_deg'], 1), round(float(np.degrees(np.arctan2(1, mm['ka']))), 1)],
               depth_ft=[[round(m['wa'], 1), round(m['wb'], 1)], [round(mm['wa'], 1), round(mm['wb'], 1)]],
               slope_at_limit=abs(best[2]) == SLOPE_MAX)
    mm['stall_angle_deg'] = rep['stall_angle_deg'][1]
    state.model['rows'][g] = mm
    return rep


def snap_corners(placer, state, g, radius=8., accept=.7, gain=.15):
    """Move each wedge corner of row `g` to the painted corner it belongs to in the photo.

    A corner is where painted edges meet, so a candidate position is scored by the paint found along
    the edges that leave it (the two wedge edges, and the stall line or divider that ends there).
    A corner that is a row node moves the node, so the stall line and divider end move with it; a
    free corner moves alone. Nothing moves without clear paint support (a blank beats a wrong line).
    `g` may also be a free zone (type 'free', no row): its corners move the same way, in overhead feet.
    Only painted edges count: an edge that follows a curb, pad or building has no paint to find.
    """
    row = state.model['rows'].get(g); m = row or rules.FRAME
    d = state.delta.get(g); hm = state.hg if d is None else state.hg @ d
    inv = np.linalg.inv(hm); tol = placer.tol; reach = radius * tol
    targets = {}; free = []
    for z in state.model['zones']:
        if z.get('params') is None or 'undrawn' in z or z['id'] in state.drop: continue
        if not (z.get('row') == g and z['type'] == 'snapped' if row else z['id'] == g and z['type'] == 'free'): continue
        verts = z['params']['verts']; ring = rules.snapped_ring(m, verts)
        if ring is None: continue
        if not row: free.append(z)
        for k, q in enumerate(verts):
            key = ('node', q['i'], q['s']) if q['kind'] == 'node' else ('free', z['id'], k) if q['kind'] == 'free' and not q.get('arc') else None      # points along a fitted arc are not corners
            if key is None: continue
            t = targets.setdefault(key, dict(at=np.asarray(ring[k], float), rays=[], q=q))
            if verts[k - 1].get('painted', True): t['rays'].append(ring[k - 1])          # edge k-1 ends here
            if q.get('painted', True): t['rays'].append(ring[(k + 1) % len(ring)])        # edge k leaves here
    lo, hi = rules.span(m) if row else (0, -1)
    for key, t in targets.items():
        if key[0] != 'node': continue
        i, s = key[1], key[2]
        half = m['ia'] if s == 'a' else m['ib'] if s == 'b' else None
        if half and half[0] <= i <= half[1]: t['rays'].append(rules.node(m, i, '0'))            # the stall line that ends here
        if s == '0' and m['kind'] == 'double':
            t['rays'] += [rules.node(m, j, '0') for j in (i - 1, i + 1) if lo <= j <= hi]       # the divider through it
    grid = np.arange(-reach, reach + 1e-6, 2.); off = np.array([[x, y] for x in grid for y in grid if x * x + y * y <= reach * reach])
    off = off[np.argsort(np.linalg.norm(off, axis=1))]
    moved = []; before = []; after = []
    for key, t in targets.items():
        p0 = tf(hm, rules.pt(m, t['at']))[0]; ends = tf(hm, rules.pt(m, np.array(t['rays'], float)))
        if not np.isfinite(p0).all() or not placer.visible(p0[None])[0]: continue
        keep = [e for e in ends if np.isfinite(e).all() and np.linalg.norm(e - p0) > 4 * tol]
        dirs = [(e - p0) / np.linalg.norm(e - p0) for e in keep]
        if len(dirs) < 2 or max(abs(float(a[0] * b[1] - a[1] * b[0])) for a in dirs for b in dirs) < .34: continue   # no corner: edges nearly in line
        def score(c):
            """(share of edge samples on paint, their mean distance to paint in px) around a corner at c."""
            share, far = [], []
            for e in keep:
                v = e - c; n = np.linalg.norm(v); length = min(.6 * n, 18 * tol)
                q = c + (v / n) * np.arange(tol, length, 1.5)[:, None]; vis = placer.visible(q)
                if vis.sum() >= 6:
                    dq = placer.dist(q[vis]); share.append(float((dq <= tol).mean())); far.append(float(dq.mean()))
            return (float(np.mean(share)), float(np.mean(far))) if len(share) >= 2 else None
        base = score(p0)
        if base is None: continue
        # the share says whether paint is there; the mean distance picks the exact spot; a small cost keeps short moves
        rank = lambda sc, o: sc[0] - .1 * sc[1] / tol - .05 * np.linalg.norm(o) / reach
        best = (rank(base, 0.), base[0], p0)
        for o in off[1:]:
            sc = score(p0 + o)
            if sc is not None and rank(sc, o) > best[0] + 1e-9: best = (rank(sc, o), sc[0], p0 + o)
        before.append(base[0])
        if best[1] < accept or best[1] - base[0] < gain:
            after.append(base[0]); continue
        base = base[0]; best = (best[1], best[2])
        uv = rules.to_row(m, tf(inv, best[1][None]))[0]
        if np.linalg.norm(uv - t['at']) > .6 * m['pitch']:          # further than that is a different node: the fixer's slide
            after.append(base); continue
        if key[0] == 'node':            # the lines that end at this node move with it: none of them may lose its paint
            i, s = key[1], key[2]; d = uv - t['at']
            ends = [x for x in ('a', 'b') if (m['ia'] if x == 'a' else m['ib']) and (m['ia'] if x == 'a' else m['ib'])[0] <= i <= (m['ia'] if x == 'a' else m['ib'])[1]]
            pairs = [(rules.node(m, i, '0'), rules.node(m, i, s))] if s in ends else [(rules.node(m, i, x), rules.node(m, i, '0')) for x in ends] if s == '0' else []
            def share(a, b):
                q = tf(hm, rules.pt(m, np.linspace(a, b, 40))); vis = placer.visible(q)
                return float((placer.dist(q[vis]) <= tol).mean()) if vis.sum() >= 8 else None
            lost = False
            for a, b in pairs:
                was, now = share(a, b), share(a, np.asarray(b) + d)
                if was is not None and now is not None and now < was - .05: lost = True
            if lost:
                after.append(base); continue
        if key[0] == 'node':
            cur = m.get('shift', {}).get(f'{key[1]}{key[2]}', [0., 0.])
            m.setdefault('shift', {})[f'{key[1]}{key[2]}'] = [float(cur[0] + uv[0] - t['at'][0]), float(cur[1] + uv[1] - t['at'][1])]
        else:
            t['q']['uv'] = [float(uv[0]), float(uv[1])]
        after.append(best[0]); moved.append(dict(corner=list(key), px=round(float(np.linalg.norm(best[1] - p0)), 1), paint=[round(base, 2), round(best[0], 2)]))
    for z in free:      # a free zone's ring is its vertices: keep the copy other readers use (marks) in step
        z['ring'] = rules.snapped_ring(m, z['params']['verts'])
    if not before: return None
    return dict(corners=len(before), moved=len(moved), paint_before=round(float(np.mean(before)), 3), paint_after=round(float(np.mean(after)), 3), moves=moved)


def stripe_score(placer, hm, segs, paint):
    """(precision, recall, F, visible samples) of stripe segments (feet) against the photo.

    Precision is the share of visible stripe samples on paint; recall the share of the zone's own
    painted pixels (`paint`: photo px inside its outline, `Placer.paint_inside`) within tolerance of a
    stripe. The F-score ranks: stripes that leave painted stripes unexplained lose, so fewer stripes no
    longer win where the photo shows more. Under 30 painted pixels recall is None and precision ranks.
    """
    pts, _ = sample([dict(cls='stripe', pts=sg, closed=False) for sg in segs], .5, ('stripe',))
    on, n = placer.on_paint(hm, pts)
    if len(paint) < 30: return on, None, on, n
    lo = paint.min(axis=0) - 1; size = paint.max(axis=0) - lo + 2
    near = np.zeros((size[1], size[0]), np.uint8); w = 2 * int(round(placer.tol)) + 1
    for sg in segs:
        q = tf(hm, sg)
        if np.isfinite(q).all() and np.abs(q).max() < 1e6: cv.polylines(near, [np.rint(q - lo).astype(np.int32)], False, 1, w)
    rec = float(near[paint[:, 1] - lo[1], paint[:, 0] - lo[0]].mean())
    return on, rec, (2 * on * rec / (on + rec) if on + rec > 0 else 0.), n


def tune_stripes(placer, state, z):
    """Angle, spacing and phase of one zone's stripes from the photo; kept only with visible support.

    Candidates are ranked by how much of the zone's visible paint they explain both ways (`stripe_score`),
    not by the share of stripe length on paint alone, which rewarded fewer stripes.
    """
    if 'undrawn' in z or z.get('stripes') is False or z['id'] in state.drop: return None
    g = z.get('row') or z['id']
    ring = rules.zone_ring(state.model, z)[0]
    if ring is None: return None
    d = state.delta.get(g); hm = state.hg if d is None else state.hg @ d
    # the sweep is centred on the traced angle and spacing, not on the last tuned ones: re-tuning after each fixer
    # move would otherwise walk the spacing by x1.25 (or the angle by 8 degrees) per round
    tr = z.get('stripe_traced') or {}
    base_dir = tr['dir'] if tr.get('dir') is not None else z.get('stripe_dir'); sp0 = tr.get('spacing') or z.get('stripe_spacing') or 2.5
    if base_dir is None: return None
    paint = placer.paint_inside(hm, ring)
    a0 = float(np.arctan2(base_dir[1], base_dir[0])); best = None
    for da in np.radians([-8, -4, 0, 4, 8]):
        for fs in (.8, .9, 1., 1.1, 1.25):
            for ph in np.linspace(0, 1, 8, endpoint=False):
                zz = dict(z, ring=ring, stripe_dir=np.array([np.cos(a0 + da), np.sin(a0 + da)]), stripe_spacing=sp0 * fs, stripe_phase=ph * sp0 * fs)
                segs = rules.stripes(zz)
                if not segs: continue
                on, rec, f, n = stripe_score(placer, hm, segs, paint)
                if n < 20: continue
                rank = f - .01 * (abs(da) > 0) - .01 * (fs != 1.)
                if best is None or rank > best[0]: best = (rank, on, n, zz, rec, f, len(segs))
    if best is None or best[1] < .35: return None
    zz = best[3]
    z['stripe_dir'], z['stripe_spacing'], z['stripe_phase'] = zz['stripe_dir'], zz['stripe_spacing'], zz['stripe_phase']
    return dict(on_paint=round(best[1], 3), recall=None if best[4] is None else round(best[4], 3), f=round(best[5], 3),
                visible=best[2], paint_px=int(len(paint)), spacing_ft=round(zz['stripe_spacing'], 2), stripes=best[6])


ZONE_ANCHOR_FT = 40.        # a zone with a matched ground point this close is pinned by it; any other zone gets its own local fit
LOCAL_FIT_FT, LOCAL_FIT_STEP = 4., .5      # the local fit: shifts up to 4 ft each way in half-foot steps
LOT_CLIP = .2               # a zone that would lose more than this share of its area to the lot outline goes to the point rebuild


def local_fit(placer, state, z, reach=LOCAL_FIT_FT, step=LOCAL_FIT_STEP, gain=.05, groups=None):
    """Shift search of one zone's drawn lines (outline and stripes) against photo paint.

    Applied only to a zone that is its own group; a zone tied to a row moves with its row (the row's own
    fit and corner snap), so for it the search is reported, not applied.
    """
    g = z.get('row') or z['id']; rep = dict(group=g, applied=False)
    prims = [p for p in (groups or state.groups()).get(g, []) if p['id'] == z['id'] or p['id'].startswith(z['id'] + '/')]
    pts, _ = sample(prims, .5, ('wedge', 'stripe', 'mark'))
    if len(pts) < 10: return dict(rep, reason='nothing drawn to fit')
    base, n = placer.on_paint(state.hg, pts)
    if n < 20: return dict(rep, visible=n, reason='too little visible pavement to fit')
    grid = np.arange(-reach, reach + 1e-6, step); off = np.array([[x, y] for x in grid for y in grid if x * x + y * y <= reach * reach])
    off = off[np.argsort(np.linalg.norm(off, axis=1), kind='stable')]
    best = (base, base, np.zeros(2))
    for o in off[1:]:
        on, nv = placer.on_paint(state.hg, pts + o)
        if nv < max(20, .7 * n): continue          # a shift off the visible pavement proves nothing
        rank = on - .02 * np.linalg.norm(o) / reach
        if rank > best[0] + 1e-9: best = (rank, on, o)
    rep.update(on_paint=[round(base, 3), round(best[1], 3)], shift_ft=[round(float(v), 2) for v in best[2]], visible=n)
    if best[1] < .35 or best[1] - base < gain: return dict(rep, reason='no clearly better position on the photo paint')
    if g != z['id']: return dict(rep, reason=f'tied to row {g}: it moves with its row, the shift is reported only')
    t = np.eye(3); t[:2, 2] = best[2]; state.delta[g] = t @ state.delta.get(g, np.eye(3))
    return dict(rep, applied=True)


def zone_fits(placer, state, anchors_ft, names, radius=ZONE_ANCHOR_FT):
    """Every drawn zone is pinned by a matched ground point within `radius` ft or gets its own local fit.

    Sets `match` on each zone ({'anchors': n, 'names': [...]} or {'local_fit': {...}}) and returns them by id.
    """
    out = {}; groups = state.groups()      # a local fit moves only its own zone's group, so one drawing serves them all
    for z in state.model['zones']:
        if 'undrawn' in z or z['id'] in state.drop or (z.get('row') or z['id']) in state.drop: continue
        ring = z['path'] if 'path' in z else rules.zone_ring(state.model, z)[0]
        if ring is None or len(ring) < 2: continue
        ring = np.asarray(ring, float); line = LineString(np.r_[ring, ring[:1]] if 'path' not in z else ring)
        near = [n for n, a in zip(names, anchors_ft) if line.distance(Point(a)) <= radius]
        z['match'] = dict(anchors=len(near), names=near[:8]) if near else dict(local_fit=local_fit(placer, state, z, groups=groups))
        out[z['id']] = z['match']
    return out


def lot_cut(lot, ring_px):
    """Share of a photo polygon's in-frame area that lies outside the lot mask; None when under 50 px of it is in frame."""
    q = np.asarray(ring_px, float).reshape(-1, 2); h, w = lot.shape[:2]
    if len(q) < 3 or not np.isfinite(q).all() or np.abs(q).max() > 1e6: return None
    lo = np.maximum(np.floor(q.min(axis=0)).astype(int), 0); hi = np.minimum(np.ceil(q.max(axis=0)).astype(int) + 1, [w, h])
    if (hi - lo).min() < 2: return None
    mask = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8); cv.fillPoly(mask, [np.rint(q - lo).astype(np.int32)], 1)
    if mask.sum() < 50: return None
    return float(1 - lot[lo[1]:hi[1], lo[0]:hi[0]][mask > 0].mean())


def flag_lot_clips(lot, state, limit=LOT_CLIP):
    """Zones the lot outline would cut by more than `limit` of their area: `lot_clip` set and sent to the point rebuild.

    The drawing still stops at the lot outline; the cut is reported instead of silent. Below the limit nothing changes.
    """
    out = {}
    for z in state.model['zones']:
        g = z.get('row') or z['id']
        if 'undrawn' in z or 'path' in z or z['id'] in state.drop or g in state.drop: continue
        ring = rules.zone_ring(state.model, z)[0]
        cut = None if ring is None else lot_cut(lot, tf(state.hg @ state.delta.get(g, np.eye(3)), ring))
        if cut is not None and cut > limit:
            z['lot_clip'] = round(cut, 3); out[z['id']] = z['lot_clip']
            rules.flag_rebuild(z, f'lot outline cuts {cut:.0%}', replace='lot outline cuts')
        else:
            z.pop('lot_clip', None); rules.flag_rebuild(z, replace='lot outline cuts')
    return out


# ---- main --------------------------------------------------------------------
def fit(site, trace, placer, out, log):
    model = rules.build(trace)
    prims = rules.primitives(model)
    if not prims:
        raise RuntimeError('trace produced nothing drawable')
    tfm = trace['overhead']['to_feet']
    good = [m for m in trace.get('matches', []) if len(m.get('aerial_px', [])) == 2 and len(m.get('photo_px', [])) == 2]
    mft = rules._ft(tfm, [m['aerial_px'] for m in good]) if good else np.zeros((0, 2))
    mpx = np.array([m['photo_px'] for m in good], float).reshape(-1, 2)
    seeds = placer.seed(mft, mpx, site.cam) if len(good) >= 3 else []
    if not seeds:
        log('no usable photo/aerial matches: seeding blind from paint correlation')
        seeds = placer.seed_blind(prims, site.cam)
    if not seeds:
        raise RuntimeError('could not seed the fit: no matches and too little visible paint')
    fits = []
    for mirror, seed, inl in seeds:
        f = placer.global_fit(prims, site.cam, seed, mirror, mft, mpx, inl)
        if inl is None: inl = np.zeros(len(good), bool)
        f['inliers'] = [good[i]['name'] for i in np.flatnonzero(inl)]; f['inlier_mask'] = inl
        fits.append(f); log(f"orientation mirror={mirror}: on-paint {f['on_paint']:.3f} over {f['visible']} samples, "
                            f"{int(inl.sum())}/{len(good)} matches, match px {f['match_px']}")
    best = max(fits, key=lambda f: (round(f['on_paint'], 3), len(f['inliers'])))
    state = State(model, best['h'])
    anchors_ft = mft[best['inlier_mask']]; anchors_px = mpx[best['inlier_mask']]; anchor_names = list(best['inliers'])
    report = dict(orientation=[dict(mirror=f['mirror'], on_paint=f['on_paint'], visible=f['visible'], inliers=f['inliers'],
                                    match_px=f['match_px'], scale=f['scale'], delta=f['delta']) for f in fits],
                  chosen_mirror=best['mirror'], camera=best['cam'], sim=best['sim'], ground_to_photo=best['h'],
                  anchors=[dict(name=n, feet=a) for n, a in zip(best['inliers'], anchors_ft)], rows={})
    def fit_rows():
        state.delta = {}; report['rows'] = {}
        for g, ps in state.groups().items():
            u, pitch = state.row_axis(g); allp = np.vstack([p['pts'] for p in ps])
            near = None
            if len(anchors_ft):   # the row's own anchors: matched ground points within a stall of its paint
                k = np.array([np.linalg.norm(allp - a, axis=1).min() < 1.5 * pitch for a in anchors_ft])
                near = (anchors_ft[k], anchors_px[k])
            d, rep = placer.fit_row(state.hg, ps, allp.mean(axis=0), u, pitch, anchors=near)
            if rep.get('refined'): state.delta[g] = d
            report['rows'][g] = rep
    fit_rows()
    # camera from the photo's own paint: pair drawn lines with painted lines, re-solve, refit rows
    cam, m = best['cam'], best['sim']; report['camera_refine'] = []
    fit_pts, _ = sample(rules.primitives(model), 1.5)
    quality = placer.on_paint(state.hg, fit_pts)[0]
    # 1. matched ground points alone: a free plane map, kept only if it puts more of the layout on paint
    if len(anchors_ft) >= 6:
        hm, _ = cv.findHomography(anchors_ft, anchors_px, cv.LMEDS)
        if hm is not None:
            e = np.linalg.norm(tf(hm, anchors_ft) - anchors_px, axis=1); keep = e < max(12., 3 * np.median(e))
            q2 = placer.on_paint(hm, fit_pts)[0]
            ok = bool(q2 > quality and keep.sum() >= 6)
            log(f"plane map from {int(keep.sum())}/{len(e)} matched points (median {np.median(e):.1f} px): photo-wide on-paint {quality:.3f} -> {q2:.3f} {'accepted' if ok else 'rejected'}")
            report['camera_refine'].append(dict(step='matched points', inliers=int(keep.sum()), median_px=float(np.median(e)),
                                                on_paint_before=round(quality, 3), on_paint_after=round(q2, 3), accepted=ok))
            if ok:
                dropped = [n for n, k in zip(best['inliers'], keep) if not k]
                if dropped: log(f'  matched points set aside (off the pavement plane or misread): {dropped}')
                anchors_ft, anchors_px = anchors_ft[keep], anchors_px[keep]; anchor_names = [n for n, k in zip(anchor_names, keep) if k]
                state.hg, quality = hm, q2
                fit_rows()
    # 2. the photo's own paint: pair drawn lines with painted lines, re-solve the map, refit rows
    for it in range(4):
        # only rows that already sit on their paint vote: a misplaced row would pair with the wrong lines
        trusted = {g for g, r in report['rows'].items() if g in model['rows'] and r.get('on_paint', 0) >= .6 and r.get('visible', 0) >= 60}
        base = [p for p in rules.primitives(model) if p['group'] in trusted]
        seg, obs = placer.snap_lines(lambda g: state.hg @ state.delta.get(g, np.eye(3)), base)
        if len(seg) < 12 or len(trusted) < 3:
            log(f'paint refine {it + 1}: only {len(seg)} paired lines in {len(trusted)} trusted rows, keeping the map'); break
        h2, rep = placer.map_from_lines(state.hg, seg, obs, anchors_ft, anchors_px)
        q2 = placer.on_paint(h2, fit_pts)[0]
        rep.update(step='paired paint lines', on_paint_before=round(quality, 3), on_paint_after=round(q2, 3), accepted=bool(q2 > quality + .005))
        log(f"paint refine {it + 1}: {rep['lines']} paired lines, residual median {rep['median_px']:.1f} px, p90 {rep['p90_px']:.1f} px, "
            f"photo-wide on-paint {quality:.3f} -> {q2:.3f} {'accepted' if rep['accepted'] else 'rejected'}")
        report['camera_refine'].append(rep)
        if not rep['accepted']: break
        state.hg, quality = h2, q2
        fit_rows()
    report['photo_wide_on_paint'] = round(quality, 3)
    # 3. the photo decides shape details the overhead is too coarse for: stall slope and depth per row
    for g in list(model['rows']):
        rep = tune_row(placer, state, g)
        if rep: report['rows'][g]['tuned'] = rep
    # marks and zones with too little paint of their own follow the nearest fitted row (before their corners and
    # stripes are tuned, so those are found on the map they are drawn with)
    groups = state.groups(); rows_fit = [g for g in groups if g in model['rows']]
    cent = {g: np.vstack([p['pts'] for p in ps]).mean(axis=0) for g, ps in groups.items()}
    for g in groups:
        if g in model['rows'] or g in state.delta or not rows_fit: continue
        near = min(rows_fit, key=lambda r: np.linalg.norm(cent[r] - cent[g]))
        if near in state.delta and np.linalg.norm(cent[near] - cent[g]) < 150:
            state.delta[g] = state.delta[near].copy(); report['rows'].setdefault(g, {})['follows'] = near
    # every zone: a matched ground point nearby, or its own local fit on the photo paint
    report['zones'] = zone_fits(placer, state, anchors_ft, anchor_names)
    own = [k for k, v in report['zones'].items() if 'local_fit' in v]
    log(f"zones: {len(report['zones']) - len(own)} pinned by a matched point within {ZONE_ANCHOR_FT:.0f} ft, {len(own)} on a local fit "
        f"({sum(report['zones'][k]['local_fit'].get('applied', False) for k in own)} moved)")
    # 4. wedge corners go to the painted corners; shared stall-line and divider ends move with them; free zones' corners too
    free = [z['id'] for z in model['zones'] if z.get('type') == 'free']
    report['corners'] = {g: r for g in list(model['rows']) + free if (r := snap_corners(placer, state, g))}
    tried = sum(r['corners'] for r in report['corners'].values()); moved = sum(r['moved'] for r in report['corners'].values())
    log(f'corner snap: {moved} of {tried} visible wedge corners moved to a painted corner')
    # 5. stripes inside each wedge: one angle, one spacing, phase set on the photo's own stripes
    report['stripes'] = {z['id']: r for z in model['zones'] if (r := tune_stripes(placer, state, z))}
    report.update(camera=cam, sim=m, ground_to_photo=state.hg)
    report['lot_clip'] = flag_lot_clips(site.lot, state)
    if report['lot_clip']: log(f"lot outline cuts more than {LOT_CLIP:.0%} of zones {report['lot_clip']}: flagged for the point rebuild")
    for g, rep in report['rows'].items():
        if g in model['rows']:
            log(f"row {g}: on-paint {rep['on_paint']} coverage {rep['coverage']} refined={rep.get('refined')} {rep.get('reason', '')}")
    return state, report


def replay_moves(placer, state, record, log=print):
    """Re-apply the fixer moves an earlier run recorded in its loop.json, in the same order, with no judge call.

    Placing is deterministic, so the same trace and the same moves give the same layout the earlier
    run ended with. A recorded move that can no longer be made is logged and skipped.
    """
    regions = regions_of(state); done = missed = 0
    history = {r: v.get('history', []) for r, v in record.get('regions', {}).items()}
    for rnd in sorted({h['round'] for hs in history.values() for h in hs}):
        for r in list(regions):
            h = next((h for h in history.get(r, []) if h['round'] == rnd), None)
            fix = (h or {}).get('fix')
            if not fix or fix.startswith('none') or r not in regions: continue
            ans = h.get('judge') or {}
            fails = [] if ans.get('verdict') == 'pass' else list(ans.get('failures', []))
            if not (h.get('numeric') or {}).get('ok', True): fails.append(dict(kind='other', what='numeric check failed'))
            cands = [(nm, s) for nm, s in moves(state, regions[r], fails, placer) if nm == fix] or \
                    [(nm, s) for nm, s in moves(state, regions[r], fails + [dict(kind='other')], placer) if nm == fix]
            if not cands:
                missed += 1; log(f'replay round {rnd} {r}: move "{fix}" is not available any more, skipped'); continue
            state = max(cands, key=lambda c: region_score(placer, c[1], regions[r])['score'])[1]
            row = next((g for g in regions[r] if g in state.model['rows']), None)
            if row:
                state.model['rows'][row].pop('shift', None); snap_corners(placer, state, row)
            for z in state.model['zones']:
                if z.get('type') == 'free' and z['id'] in regions[r]: snap_corners(placer, state, z['id'])
            for z in state.model['zones']:
                if (z.get('row') or z['id']) in regions[r]: tune_stripes(placer, state, z)
            state.log.append(dict(round=rnd, region=r, move=fix, replayed=True)); done += 1
        regions = regions_of(state)
    log(f'replay: {done} recorded moves re-applied, {missed} skipped')
    return state


def zone_report(z):
    """One zone's entry in loop.json: what it was built as, its fit, and whether it waits for the point rebuild."""
    return dict(id=z['id'], type=z.get('shape', z['type']), declared=z['declared'], row=z.get('row'), rule=z.get('rule'), iou=z.get('iou'),
                params=z.get('params'), edges=z.get('edges'), rebuild=z.get('rebuild'), rebuild_reason=z.get('rebuild_reason'),
                lot_clip=z.get('lot_clip'), match=z.get('match'), note=z.get('note'), **({'undrawn': z['undrawn']} if 'undrawn' in z else {}))


def write_marks(site, state, out):
    """The drawn lines as their own transparent layer (`lines.png`, photo frame) and every mark in photo pixels (`marks.json`)."""
    from ..finish import marks as mk
    ms = mk.from_state(state)
    for m in ms:      # visible: most of the mark lies on pavement the photo can see
        q, _ = mk.sample(m, 4.); qi = np.rint(q).astype(int); h, w = site.lot.shape
        ok = (qi[:, 0] >= 0) & (qi[:, 1] >= 0) & (qi[:, 0] < w) & (qi[:, 1] < h)
        m['visible'] = bool(len(q) and ok.any() and site.valid[qi[ok, 1], qi[ok, 0]].sum() >= .5 * len(q))
    cv.imwrite(str(out / 'lines.png'), mk.layer(ms, site.base.shape, site.lot), [cv.IMWRITE_PNG_COMPRESSION, 3])
    mk.save(out / 'marks.json', ms, photo=str(site.photo), size=[site.base.shape[1], site.base.shape[0]],
            note='positions come from the overhead trace and the row fit; nothing here is measured line by line')
    return ms


def render(site, state, path, width=None, only=None):
    """Draw the layout on the working image. `only` keeps just those groups; every other region stays blank."""
    width = width or max(2, round(site.base.shape[1] / 1320))
    lay = np.zeros_like(site.base)
    draw(lay, [p for g, ps in state.groups().items() if only is None or g in only for p in ps], state.hg, width=width)
    m = (lay.sum(axis=2) > 0) & site.lot
    out = site.base.copy(); out[m] = lay[m]
    cv.imwrite(str(path), out, [cv.IMWRITE_JPEG_QUALITY, 93])
    return out


def vector_view(state, path, ft_px=.25):
    """Blank-background view of the rule-built layout in overhead feet: no satellite pixels."""
    prims = [p for ps in state.groups().values() for p in ps]
    pts = np.vstack([p['pts'] for p in prims]); lo = pts.min(axis=0) - 15; hi = pts.max(axis=0) + 15
    size = np.ceil((hi - lo) / ft_px).astype(int)
    img = np.full((size[1], size[0], 3), 255, np.uint8)
    m = np.array([[1 / ft_px, 0, -lo[0] / ft_px], [0, -1 / ft_px, hi[1] / ft_px], [0, 0, 1.]])
    col = dict(stall=(40, 40, 220), divider=(200, 0, 200), wedge=(0, 140, 255), stripe=(0, 190, 255), mark=(0, 150, 0))
    for p in prims:
        cv.polylines(img, [np.rint(tf(m, p['pts'])).astype(np.int32)], bool(p['closed']), col[p['cls']], 2 if p['cls'] != 'stripe' else 1, cv.LINE_AA)
    for g, ps in state.groups().items():
        c = tf(m, [np.vstack([p['pts'] for p in ps]).mean(axis=0)])[0]
        cv.putText(img, g, (int(c[0]), int(c[1])), cv.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 2)
    cv.imwrite(str(path), img)


def loop(site, trace, out, temp, *, rounds=ROUNDS, vision_limit=200, workers=4, min_share=.5, seed=0, log=print, only=None, replay=None):
    placer = Placer(site)
    state, placement = fit(site, trace, placer, out, log)
    if replay:
        state = replay_moves(placer, state, replay, log)
    over = cv.imread(str(Path(temp) / 'overhead.png')) if (Path(temp) / 'overhead.png').exists() else None
    a2f = np.asarray(trace['overhead']['to_feet'], float)
    judge = Judge(Path(temp) / 'judge', limit=vision_limit, workers=workers) if vision_limit > 0 else None
    rng = random.Random(seed)
    regions = regions_of(state)
    status = {r: dict(verdict='unjudged', rounds=0, history=[]) for r in regions}
    planted_log = []; crops = out / 'regions'; crops.mkdir(parents=True, exist_ok=True)
    kinds = ['half_stall_shift', 'missing_wedge_edge', 'swapped_wedge_type']
    for rnd in range(1, rounds + 1):
        todo = [r for r in regions if status[r]['verdict'] != 'pass' and not status[r].get('stuck') and (only is None or r in only)]
        if not todo or judge is None: break
        groups = state.groups(); everything = [p for ps in groups.values() for p in ps]
        items = []; meta = {}
        def add(key, region, prims_override=None, planted=None):
            members = regions[region]
            mine = prims_override if prims_override is not None else [p for g in members for p in groups.get(g, [])]
            box, inner = region_box(mine, state.hg, site.base.shape)
            others = [p for p in everything if p['group'] not in members]
            full, public = card(site, [others + mine], [state.hg], box, inner, over, state.hg @ a2f)
            items.append(dict(key=key, label=region, image=full)); meta[key] = dict(region=region, planted=planted, box=box, public=public)
        for r in todo: add(f'r{rnd}-{rng.randrange(10 ** 6):06d}', r)
        # planted wrong regions, blind, at least 3 per round and one of each kind where the lot allows
        cand = [r for r in regions if placement['rows'].get(r, {}).get('visible', 0) >= 60]
        rng.shuffle(cand); want = max(3, math.ceil(len(todo) / 3)); made = 0
        for i, r in enumerate(cand * 3):
            if made >= want: break
            kind = kinds[(i + rnd) % 3]
            bad = plant(state, regions[r], groups, kind)
            if bad is None: continue
            if any(m['planted'] and m['planted']['kind'] == kind and m['region'] == r for m in meta.values()): continue
            add(f'r{rnd}-{rng.randrange(10 ** 6):06d}', r, bad, dict(kind=kind)); made += 1
        order = list(range(len(items))); rng.shuffle(order)
        answers = [None] * len(items)
        for i, a in zip(order, judge.ask([items[i] for i in order])): answers[i] = a
        plants = [(it, a) for it, a in zip(items, answers) if meta[it['key']]['planted']]
        caught = [a['answer'] is not None and a['answer']['verdict'] == 'fail' for _, a in plants]
        counted = bool(plants) and all(caught)
        for (it, a), c in zip(plants, caught):
            planted_log.append(dict(round=rnd, region=meta[it['key']]['region'], kind=meta[it['key']]['planted']['kind'], caught=bool(c),
                                    answer=a['answer'], error=a['error']))
            cv.imwrite(str(crops / f"planted-r{rnd}-{meta[it['key']]['region']}-{meta[it['key']]['planted']['kind']}.jpg"), meta[it['key']]['public'], [cv.IMWRITE_JPEG_QUALITY, 88])
        log(f"round {rnd}: {len(todo)} regions, planted {sum(caught)}/{len(plants)} caught, round {'counts' if counted else 'does NOT count'}")
        # A pass has to be earned on its own region: the judge must also fail every planted error made on
        # that same region. Controls on other regions only show the judge is not lenient in general.
        twins = {}; first = len(items)
        if counted:
            for it, a in zip(items[:first], answers):
                mt = meta[it['key']]
                if mt['planted'] or a['answer'] is None or a['answer']['verdict'] != 'pass': continue
                if not numeric(placer, state, regions[mt['region']], groups, min_share)['ok']: continue      # fails anyway
                twins[mt['region']] = []
                for kind in kinds:
                    bad = plant(state, regions[mt['region']], groups, kind)
                    if bad is not None: add(f'r{rnd}-{rng.randrange(10 ** 6):06d}', mt['region'], bad, dict(kind=kind))
            for it, a in zip(items[first:], judge.ask(items[first:]) if len(items) > first else []):
                mt = meta[it['key']]; c = a['answer'] is not None and a['answer']['verdict'] == 'fail'
                twins[mt['region']].append(dict(kind=mt['planted']['kind'], caught=bool(c)))
                planted_log.append(dict(round=rnd, region=mt['region'], kind=mt['planted']['kind'], caught=bool(c), same_region=True,
                                        answer=a['answer'], error=a['error']))
                cv.imwrite(str(crops / f"planted-r{rnd}-{mt['region']}-{mt['planted']['kind']}-same-region.jpg"), mt['public'], [cv.IMWRITE_JPEG_QUALITY, 88])
        changed = False
        for it, a in zip(items[:first], answers):
            mt = meta[it['key']]
            if mt['planted']: continue
            r = mt['region']; st = status[r]; st['rounds'] = rnd
            num = numeric(placer, state, regions[r], groups, min_share)
            ans = a['answer']
            cv.imwrite(str(crops / f'{r}-round{rnd}.jpg'), mt['public'], [cv.IMWRITE_JPEG_QUALITY, 88])
            entry = dict(round=rnd, judge=ans, judge_error=a['error'], numeric=num, counted=counted, box=mt['box'],
                         crop=f'regions/{r}-round{rnd}.jpg')
            st['history'].append(entry)
            judged_pass = ans is not None and ans['verdict'] == 'pass'
            if judged_pass and num['ok'] and counted:
                tw = entry['same_region_controls'] = twins.get(r, [])
                if all(t['caught'] for t in tw) and num['line_share'] is None:
                    # the numeric check has to hold, and with fewer than three measurable lines there is nothing to hold
                    st['verdict'] = 'unmeasured'; st['stuck'] = True
                    entry['fix'] = 'none: the judge passed the region, but too few of its lines are visible to measure'
                    log(f"  {r}: judge passed, NOT counted as a pass: only {num['lines_measured']} lines are visible enough to measure")
                elif all(t['caught'] for t in tw):
                    st['verdict'] = 'pass'
                    log(f"  {r}: PASS ({len(tw)} planted errors on this region, all failed)" if tw else f'  {r}: PASS (no planted error can be made on this region)')
                else:
                    st['verdict'] = 'unconfirmed'
                    entry['fix'] = 'none: the judge passed the region but also passed a planted error on it'
                    log(f"  {r}: pass NOT confirmed: planted {[t['kind'] for t in tw if not t['caught']]} on this region also passed")
                continue
            st['verdict'] = 'fail' if ans is not None else 'judge_error'
            fails = (ans or {}).get('failures', []) if not judged_pass else []
            if not num['ok']:
                fails = fails + [dict(kind='other', what='numeric check failed')]
            if judged_pass and num['ok'] and not counted:
                entry['fix'] = 'none: judge passed but the round did not count (a planted error slipped through)'; continue
            # fixer
            base = region_score(placer, state, regions[r])['score']
            tried = {h.get('fix') for h in st['history']}
            best = None
            for name, s in moves(state, regions[r], fails, placer):
                if name in tried: continue
                sc = region_score(placer, s, regions[r])['score']
                bonus = .01 if name == 'judge-directed shift' else 0.
                if best is None or sc + bonus > best[0]: best = (sc + bonus, sc, name, s)
            if best and (best[1] > base + .01 or (best[2] == 'judge-directed shift' and best[1] > base - .02)):
                state = best[3]; changed = True
                row = next((g for g in regions[r] if g in state.model['rows']), None)
                if row:      # the row or its wedges moved: corner snaps are found again from the new position
                    state.model['rows'][row].pop('shift', None); snap_corners(placer, state, row)
                for z in state.model['zones']:
                    if z.get('type') == 'free' and z['id'] in regions[r]: snap_corners(placer, state, z['id'])
                for z in state.model['zones']:
                    if (z.get('row') or z['id']) in regions[r]: tune_stripes(placer, state, z)
                entry['fix'] = best[2]; entry['score'] = [round(base, 4), round(best[1], 4)]
                state.log.append(dict(round=rnd, region=r, move=best[2], score=[base, best[1]]))
                log(f"  {r}: FAIL -> {best[2]} (score {base:.3f} -> {best[1]:.3f}); {[f.get('what') for f in fails][:2]}")
            else:
                entry['fix'] = 'none: no structural move improved the numeric score'; st['stuck'] = True   # unchanged: not re-judged
                log(f"  {r}: FAIL, no move helps; {[f.get('what') for f in fails][:2]}")
        regions = regions_of(state)
        if not changed and counted:
            log('no region changed; stopping early'); break
    groups = state.groups()
    final = {r: dict(status[r], numeric=numeric(placer, state, regions[r], groups, min_share), members=regions[r],
                     score=region_score(placer, state, regions[r])) for r in regions if r in status}
    clipped = flag_lot_clips(site.lot, state)      # on the final positions: the fixer may have moved zones since the fit
    if clipped: log(f'lot outline cuts more than {LOT_CLIP:.0%} of zones {clipped}: flagged for the point rebuild, not silently cut')
    render(site, state, out / 'overlay.jpg')
    write_marks(site, state, out)
    img = cv.imread(str(out / 'overlay.jpg')); f = 2048 / img.shape[1]
    cv.imwrite(str(out / 'overlay_2048.jpg'), cv.resize(img, None, fx=f, fy=f, interpolation=cv.INTER_AREA), [cv.IMWRITE_JPEG_QUALITY, 90])
    vector_view(state, out / 'layout_vectors.png')
    kept = {g for r, v in final.items() if v['verdict'] == 'pass' for g in regions[r]}
    render(site, state, out / 'overlay_passed.jpg', only=kept)      # a blank patch beats a wrong line: only regions that passed are drawn here
    npl = len(planted_log); ncaught = sum(p['caught'] for p in planted_log)
    result = dict(photo=site.photo, regions=final, planted=planted_log,
                  planted_catch_rate=None if not npl else round(ncaught / npl, 3), planted_total=npl, planted_caught=ncaught,
                  same_region_controls=dict(total=sum(bool(p.get('same_region')) for p in planted_log),
                                            caught=sum(bool(p.get('same_region')) and p['caught'] for p in planted_log)),
                  passed=sum(v['verdict'] == 'pass' for v in final.values()), total=len(final),
                  unmeasured=sorted(r for r, v in final.items() if v['verdict'] == 'unmeasured'),
                  judge_calls=judge.calls if judge else 0, judge_errors=judge.errors if judge else 0,
                  placement=placement, moves=state.log, paint=site.paint_stats,
                  undrawn=[dict(id=z['id'], type=z['declared'], reason=z['undrawn']) for z in state.model['zones'] if 'undrawn' in z],
                  retyped=[dict(id=z['id'], declared=z['declared'], built=z.get('shape')) for z in state.model['zones'] if z.get('shape') and z.get('shape') != z['declared']],
                  problems=state.model['problems'],
                  rebuild=[dict(id=z['id'], reason=z['rebuild_reason']) for z in state.model['zones'] if z.get('rebuild')],
                  lot_clip=clipped,
                  rows={k: {a: b for a, b in m.items() if a not in ('o', 'u', 'n')} for k, m in state.model['rows'].items()},
                  zones=[zone_report(z) for z in state.model['zones']])
    (out / 'loop.json').write_text(json.dumps(jsonable(result), indent=1))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m pipeline.v3.lines loop', description=__doc__)
    p.add_argument('--photo', type=Path, required=True, help='the original photo (its EXIF/XMP is the camera prior)')
    p.add_argument('--out', type=Path, required=True, help='private output folder (outside the repository)')
    p.add_argument('--daylight', type=Path, help='same-frame working image to judge and draw on (default: the photo)')
    p.add_argument('--lot', type=Path, help='reviewed lot mask; built automatically when omitted')
    p.add_argument('--cars', type=Path, help='vehicle/fixture mask; built automatically when omitted')
    p.add_argument('--trace', type=Path, help='reuse a saved trace.json instead of capturing and tracing again')
    p.add_argument('--overhead', type=Path, help='temp folder with overhead.png/overhead.json to reuse (never inside the repo)')
    p.add_argument('--county-directory', default=None)
    p.add_argument('--center', nargs=2, type=float, metavar=('LAT', 'LON'), help='camera position when the photo carries no GPS')
    p.add_argument('--rounds', type=int, default=ROUNDS)
    p.add_argument('--vision-limit', type=int, default=200, help='judge call cap; 0 places and renders without judging')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--min-line-share', type=float, default=.5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--regions', help='comma-separated region names to judge and fix (default: all)')
    p.add_argument('--replay', type=Path, help="an earlier run's loop.json: re-apply its recorded fixer moves and redraw that run "
                   'exactly (also uses the stripe rule it used); combine with --trace and --vision-limit 0')
    a = p.parse_args(argv)
    repo = Path(__file__).resolve().parents[4]
    out = a.out.resolve()
    if out.is_relative_to(repo):
        p.error('--out must be outside the repository (client photos stay private)')
    out.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(4)
    lines = []
    def log(msg):
        print(msg, flush=True); lines.append(msg); (out / 'loop.log').write_text('\n'.join(lines) + '\n')
    site = Site(a.photo, out, a.daylight, a.lot, a.cars).load()
    if a.center:
        site.cam['lat'], site.cam['lon'] = a.center
    log(f'camera prior: {site.cam}'); log(f'paint thresholds: {site.paint_stats}')
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))      # a stopped run still deletes its overhead pixels
    own_temp = a.overhead is None
    temp = Path(tempfile.mkdtemp(prefix='lines-loop-')) if own_temp else a.overhead.resolve()
    if temp.is_relative_to(repo):
        p.error('--overhead must be outside the repository')
    try:
        if a.trace and a.vision_limit == 0 and not (temp / 'overhead.png').exists():
            log('no overhead captured: the trace is saved and judging is off, so placing and drawing need none')
        elif not (temp / 'overhead.png').exists():
            from . import aerial
            meta = aerial.capture(site, temp, a.county_directory or aerial.COUNTY)
            log(f"overhead: {meta['source']} {meta['size']} px at {meta['pixel_ft']:.3f} ft/px; errors {meta['errors']}")
        if a.trace:
            trace = json.loads(a.trace.read_text())
            if a.trace.resolve() != (out / 'trace.json').resolve(): shutil.copyfile(a.trace, out / 'trace.json')
        else:
            from . import trace as tracer
            trace = tracer.run(site, temp, out)
            log(f"trace: {len(trace.get('rows', []))} rows, {len(trace.get('zones', []))} zones, {len(trace.get('matches', []))} matches")
        if a.lot is None:      # no reviewed lot mask: the trace session's outline replaces the colour-only guess
            changed = site.refine_lot(trace.get('lot_photo'))
            if changed:
                log(f'lot mask: traced outline covers {changed[1]:.0%} of the frame (colour-only guess covered {changed[0]:.0%}); paint thresholds: {site.paint_stats}')
            else:
                log('lot mask: no usable outline from the trace session; the colour-only guess is kept (it also covers streets and walls)')
        record = json.loads(a.replay.read_text()) if a.replay else None
        if record: rules.LARGEST_PIECE_ONLY = True
        result = loop(site, trace, out, temp, rounds=a.rounds, vision_limit=a.vision_limit, workers=a.workers,
                      min_share=a.min_line_share, seed=a.seed, log=log, only=set(a.regions.split(',')) if a.regions else None,
                      replay=record)
        log(f"done: {result['passed']}/{result['total']} regions pass; planted caught {result['planted_caught']}/{result['planted_total']}")
    finally:
        for folder in ([temp] if own_temp else [temp / 'judge']):
            shutil.rmtree(folder, ignore_errors=True)   # overhead pixels never outlive the run
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
