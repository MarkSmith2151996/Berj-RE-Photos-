"""Opt-in source-paint retention shared by placement and the natural painter."""
from collections import Counter
from hashlib import sha256

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from .onetoone.paint import Photo, length, unit, walk

GLYPHS = {'arrow', 'symbol', 'other', 'fill'}
ANGLE = 20.
REACH = .6
MAX_GAP = 12.
SEEN_TAGS = {'both', 'drone-only'}
UNPROVEN = 'from the aerial, not proven by the photo'
WHY = dict(conditional='bare ground in the photo, no paint', grass='grass', building='building', curb='kept edge or curb',
           wheel_stop='wheel stop', base='base of a standing object')
UNREAD = 'cannot be read in the photo, and nothing near it supports it'
STRIP = 'strip between two surfaces: an edge or curb, not a marking'


def runs(labels):
    """Half-open runs of a constant label, including empty/false labels."""
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return ((a, b, labels[a]) for a, b in zip(edges[:-1], edges[1:]) if a < b)


def piece(p, lo, hi):
    d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.r_[lo, d[(d > lo) & (d < hi)], hi]
    return np.column_stack([np.interp(t, d, a) for a in p.T])


def pixels(mask, xy, outside=0):
    h, w = mask.shape
    inside = np.isfinite(xy).all(1) & (xy >= -.5).all(1) & (xy < [w-.5, h-.5]).all(1)
    x, y = np.rint(xy[inside]).astype(int).T
    out = np.full(len(xy), outside, dtype=mask.dtype)
    out[inside] = mask[y, x]
    return out, inside


def cut(id_, p, camera, reason, stage, visible=False):
    return dict(id=id_, stage=stage, reason=reason, length_ft=length(p),
                ground_ft=p.tolist(), photo_px=camera.to_photo(p).tolist(), visible_boundary_error=bool(visible))


def cut_report(rows):
    lengths = Counter()
    for row in rows:
        lengths[row['reason']] += row['length_ft']
    return dict(pieces=len(rows), count_by_reason=dict(Counter(r['reason'] for r in rows)),
                ft_by_reason=dict(lengths), visible_boundary_errors=sum(r['visible_boundary_error'] for r in rows),
                cuts=rows)


def path_of(m):
    return np.asarray(m['ground_ft'], float)


def stroke(m):
    return m['kind'] not in GLYPHS and length(path_of(m)) > 0


class DirectionIndex:
    """Near and parallel, not merely intersecting. Index is unoriented and colour agnostic."""

    def __init__(self, paths):
        samples = [walk(p, 0) for p in paths if length(p) > 0]
        self.tree = cKDTree(np.vstack([s[1] for s in samples])) if samples else None
        self.normals = np.vstack([s[2] for s in samples]) if samples else None

    def covered(self, q, v, distance=REACH, angle=ANGLE):
        if self.tree is None:
            return np.zeros(len(q), bool)
        limit = np.cos(np.radians(angle))
        return np.fromiter((bool(js) and np.any(np.abs(self.normals[js] @ n) >= limit)
                            for js, n in zip(self.tree.query_ball_point(q, distance), v)), bool, len(q))


class GroundDecision:
    """Known ground, plus narrow corridors authorized only by each stroke's own photo paint.

    Pad and hard mask are distinct: positive paint can cross a pad edge but never a known obstruction.
    Object/wire mattes affect evidence and final compositing, not the layout behind a removable object.
    """

    def __init__(self, photo, camera, lot, cls=None, objects=None, wires=None, hard=None):
        from ..slab.common import CODE

        self.camera = camera
        self.lot = lot > 0
        arrays = (cls, objects, wires, hard)
        if photo.shape[:2] != self.lot.shape or any(m is not None and m.shape != self.lot.shape for m in arrays):
            raise ValueError('line keep: masks and original must share the same native photo frame')
        blank = np.zeros_like(self.lot)
        self.pad = (cls == CODE['ground_fixture']) if cls is not None else blank
        self.hard = (hard > 0) if hard is not None else blank
        self.objects = (objects > 0) if objects is not None else blank
        self.wires = (wires > 0) if wires is not None else blank
        vehicle = (cls == CODE['vehicle']) if cls is not None else blank
        self.open = ~(self.hard | self.objects | self.wires | vehicle)
        cls_ground = np.isin(cls, [CODE[k] for k in ('pavement', 'vehicle', 'shadow', 'temporary', 'paint',
                                                    'crack', 'patch', 'stain', 'wire')]) if cls is not None else blank
        self.base = (self.lot | cls_ground) & ~self.pad & ~self.hard
        # A handoff that names its ground says where evidence is needed and why a pixel is closed. Any other map: as before.
        from ..front.handoff import GROUND
        self.codes = {v: k for k, v in GROUND.items()}
        self.named = cls is not None and bool(np.isin(cls, list(GROUND.values())).any())
        self.support, self.unproven, self.cls = {}, [], cls
        if self.named:
            self.unsure = (cls == GROUND['conditional']) | (vehicle & ~self.lot)
            self.base &= ~self.unsure
            # Placement may read paint on uncertain ground, but the ground receipt starts from the certain lot: the painter
            # takes its light from the lot it is given, and a pale walk in it would darken every line.
            self.lot = certain_lot(self.lot, cls)
            self.shade = cls == CODE['shadow']
            self.tone = cv.cvtColor(cv.blur(photo, (3, 3)), cv.COLOR_BGR2LAB)
        self.allowed = self.base.copy()
        # Estimate noise only on trusted open ground; then permit evidence across the old outline.
        self.reader = Photo(photo, camera.h, (self.base & self.open).astype(np.uint8))
        self.reader.mask = self.open.astype(np.uint8)

    def evidence(self, p, color=None, radius=.4, joined=False):
        """``joined``: ``p`` carries on from a mark already accepted, so it is not judged again as a curb."""
        colors = ('blue', 'yellow') if color not in ('blue', 'yellow', 'white') else (color,)
        reads = [self.reader.scan(p, c, radius, .65) for c in colors]
        x = max(reads, key=lambda r: float(np.sum(r['seen'] * r['z'])))
        q, v = x['q'], x['v']
        tol = np.maximum(1/6, self.reader.footprint(q, v))
        paint_at = q + x['offset'][:, None] * v
        seen = (x['seen'] & (np.abs(x['offset']) <= tol) & pixels(self.open, self.camera.to_photo(q))[0]
                & pixels(self.open, self.camera.to_photo(paint_at))[0])
        if self.named and seen.any() and not joined:
            x['strip'] = self.strip(paint_at, v, seen)
            seen = seen & ~x['strip']
        return x, seen

    def strip(self, q, v, seen):
        """Samples on uncertain ground that belong to an edge: a marking lies on ground that carries on at both sides, so a
        stroke with two different surfaces beside it for most of its seen length is a curb, a stop or a seam."""
        unsure = pixels(self.unsure, self.camera.to_photo(q))[0]
        if not (seen & unsure).any():
            return np.zeros(len(q), bool)
        off = np.maximum(.65, 2.5*self.reader.footprint(q, v))[:, None]*v
        sides = [self.camera.to_photo(q+k*off) for k in (-1, 1)]
        closed = [pixels(self.hard, xy, outside=True)[0] for xy in sides]
        tone = [np.column_stack([pixels(self.tone[..., i], xy)[0] for i in range(3)]).astype(float) for xy in sides]
        two = closed[0] | closed[1] | (np.linalg.norm(tone[0]-tone[1], axis=1) > 28)
        known = seen & (closed[0] | closed[1] | (pixels(self.open, sides[0])[0] & pixels(self.open, sides[1])[0]))   # not a car's side
        return unsure & bool(known.any() and two[known].mean() > .5)

    def authorize(self, p):
        """Rasterize a narrow metric stripe corridor, not a blanket pavement expansion."""
        _, q, v, _, _ = walk(p, 0.)
        g = np.vstack([p[0], q, p[-1]])
        n = np.vstack([v[0], v, v[-1]])
        sides = self.camera.to_photo(np.vstack([g + .25*n, (g - .25*n)[::-1]]))
        if not np.isfinite(sides).all():
            return
        h, w = self.base.shape
        low = np.maximum(np.floor(sides.min(0)).astype(int)-1, 0)
        high = np.minimum(np.ceil(sides.max(0)).astype(int)+2, [w, h])
        x0, y0 = low; x1, y1 = high
        if x1 <= x0 or y1 <= y0:
            return
        local = np.zeros((y1-y0, x1-x0), np.uint8)
        cv.fillPoly(local, [np.rint(sides-low).astype(np.int32)], 1)
        self.allowed[y0:y1, x0:x1] |= (local > 0) & ~self.hard[y0:y1, x0:x1]

    def cannot_tell(self, q, v, color):
        """Where a missing stroke proves nothing: hidden, shaded, too far, or blue (its reader misses real paint)."""
        xy = self.camera.to_photo(q)
        blue = color == 'blue'
        if blue:        # one negative reading is not enough; plainly the same colour as the ground beside it is a second
            off = np.maximum(.6, 2*self.reader.footprint(q, v))[:, None]*v
            tone = [np.column_stack([pixels(self.tone[..., i], self.camera.to_photo(r))[0] for i in range(3)]).astype(float)
                    for r in (q, q-off, q+off)]
            gap = np.abs(tone[0]-(tone[1]+tone[2])/2)
            gap = np.column_stack([np.convolve(g, np.ones(9)/9, 'same') for g in gap.T]) if len(q) >= 9 else gap
            blue = gap[:, 2] >= 2.5
        return (blue | ~pixels(self.open, xy)[0] | pixels(self.shade, xy)[0] | (self.reader.footprint(q, v) > .3))

    def learn(self, marks):
        """Feet of paint seen per marking and per moved group, for the ones that reach uncertain ground."""
        strokes = [m for m in marks if stroke(m)]
        at = [walk(path_of(m), 0)[1] for m in strokes]
        near = [pixels(self.unsure | self.pad, self.camera.to_photo(q))[0].any() for q in at]
        keys = lambda m: [k for k in (('marking', m.get('group')), ('row', (m.get('group_move') or {}).get('group'))) if k[1]]
        wanted = {k for m, n in zip(strokes, near) if n for k in keys(m)}
        wanted |= {k for m in marks if not stroke(m) for k in keys(m)}
        for m in strokes:
            if wanted.intersection(keys(m)):
                x, seen = self.evidence(path_of(m), m.get('color'))
                for k in keys(m):
                    self.support[k] = self.support.get(k, 0.) + float(seen.sum()*x['s'])

    def supported(self, m, least=4.):
        return max((self.support.get(k, 0.) for k in (('marking', m.get('group')), ('row', (m.get('group_move') or {}).get('group')))),
                   default=0.) >= least

    def from_aerial(self, m):
        return any(s.get('layer') == 'aerial' for s in m.get('sources', ()))

    def blocked_by(self, xy):
        """The name of the ground label at each photo point, or '' where the map gives none."""
        codes, _ = pixels(self.cls, xy)
        return np.array([self.codes.get(int(c), '') for c in codes], object)

    def ink(self, paths, whole=False):
        """The pixels under an arrow's or symbol's strokes against the pavement around them: (window, pixels at the strokes, open
        pixels of the ring around them, strength as white, yellow and blue, the change in lightness, yellowness and blueness), or nothing
        outside the photo. No strengths: half of it or more is covered. ``whole``: every stroke is a line, and the ring lies outside
        the outline of all of them, not inside a solid head."""
        at = [self.camera.to_photo(walk(p, 0)[1]) for p in paths]
        if not all(np.isfinite(xy).all() for xy in at):
            return None
        polys = [np.rint(xy).astype(np.int32) for xy in at]
        every = np.vstack(polys)
        lo, hi = np.maximum(every.min(0)-14, 0), np.minimum(every.max(0)+15, self.base.shape[::-1])
        if (hi <= lo).any():
            return None
        ink = np.zeros((hi-lo)[::-1], np.uint8)
        for p, poly in zip(paths, polys):
            closed = not whole and len(p) >= 4 and length(p[[0, -1]]) < 1e-6
            cv.fillPoly(ink, [poly-lo], 1) if closed else cv.polylines(ink, [poly-lo], False, 1, 2)
        near = cv.dilate(ink, np.ones((5, 5), np.uint8)) > 0
        body = ink.copy()
        if whole:
            cv.fillPoly(body, [cv.convexHull(every-lo)], 1)
        ring = (cv.dilate(body, np.ones((25, 25), np.uint8)) > 0) & ~(cv.dilate(body, np.ones((5, 5), np.uint8)) > 0)
        cut_ = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
        free = self.open[cut_]
        ink = ink > 0
        reads, change = [], None
        if (ink & free).sum() >= .5*ink.sum() and (ring & free).sum() >= 20:
            from .onetoone.paint import channels
            z = channels(self.reader.im[cut_])
            change = np.median(z[ink & free], axis=0)-np.median(z[ring & free], axis=0)
            z = change/self.reader.noise
            reads = [float(self.reader.strength(z, c)) for c in ('white', 'yellow', 'blue')]
        return cut_, near, ring & free, reads, change

    def symbol_paint(self, paths, axis, centre):
        """(why a whole arrow or symbol the drone trace names is not paint on the pavement, or '', its strengths)."""
        found = self.ink(paths, whole=True)
        if found is None:
            return 'refused: off the photo', None
        cut_, _, ring, reads, change = found
        if not reads:
            return 'refused: a vehicle, sign, pole or wire covers most of it', None
        said = dict(zip(('white', 'yellow', 'blue'), (round(r, 1) for r in reads)), lightness=round(float(change[0]), 1), blueness=round(float(change[2]), 1))
        if change[0]/self.reader.noise[0] < -1 and change[1:].max() <= -change[0]:    # colour can be darker than pale asphalt; shade is not that blue or yellow
            return 'refused: darker than the pavement, a crack, stain or shadow', said
        if max(reads) <= 3.5:
            return 'refused: no paint in the photo', said
        # A curb or a wall foot parts two surfaces; a painted mark has one surface on both of its long sides.
        ys, xs = np.nonzero(ring & ~self.shade[cut_] if self.named else ring)            # a shadow's edge is not a curb
        a, b = self.camera.to_photo(np.array([centre, centre+axis]))-[cut_[1].start, cut_[0].start]
        left = (xs-a[0])*(b-a)[1]-(ys-a[1])*(b-a)[0] > 0
        tone = cv.cvtColor(cv.blur(self.reader.im[cut_], (3, 3)), cv.COLOR_BGR2LAB)[ys, xs].astype(float)
        if min(left.sum(), (~left).sum()) >= 10 and np.linalg.norm(np.median(tone[left], 0)-np.median(tone[~left], 0)) > 28:
            return 'refused: two different surfaces beside it, a curb or an edge', said
        return '', said

    def open_symbol(self, outline):
        """Let the painter draw inside this ground outline: a clean figure is wider than the strokes it was read from."""
        xy = self.camera.to_photo(outline)
        if np.isfinite(xy).all():
            m = np.zeros(self.allowed.shape, np.uint8)
            cv.fillPoly(m, [np.rint(xy).astype(np.int32)], 1)
            self.allowed |= (m > 0) & ~self.hard

    def glyph(self, m, rows):
        """An arrow or symbol on ground that needs evidence: its own paint against the pavement around it, in the original."""
        p = path_of(m)
        xy = self.camera.to_photo(walk(p, 0)[1])
        need = pixels(self.unsure | self.pad, xy)[0]
        if not need.any():
            return
        found = self.ink([p])
        if found is None:
            return
        cut_, near, _, reads, _ = found
        area = near & ~self.hard[cut_]
        if reads and max(reads) > 3.5:
            self.allowed[cut_] |= area
        elif (not reads or m.get('color') == 'blue') and self.from_aerial(m) and self.supported(m):
            self.allowed[cut_] |= area
            self.unproven.append(cut(m['id'], p, self.camera, UNPROVEN, 'placement'))
        else:
            rows.append(cut(m['id'], p, self.camera, WHY['conditional'] if reads else UNREAD, 'placement'))

    def placement(self, m, rows, supplemental=False, index=None):
        p = path_of(m)
        _, q, v, step, _ = walk(p, 0)
        xy = self.camera.to_photo(q)
        base, inside = pixels(self.base, xy)
        pad, _ = pixels(self.pad, xy)
        hard, _ = pixels(self.hard, xy)
        is_stroke = stroke(m)
        x, seen = self.evidence(p, m.get('color')) if is_stroke and (supplemental or not base.all()) else (None, np.zeros(len(q), bool))
        why = np.where(base & (not supplemental), '', 'boundary').astype(object)
        why[pad] = 'no visible paint on ground fixture'
        if supplemental:
            why[base] = 'no visible paint'
            covered = index.covered(q, v)
            why[covered] = 'already covered by same-direction stroke'
            seen &= ~covered
        if not is_stroke:
            # Do not turn a partial arrow polygon into a filled fragment. Its visibility is clipped by the painter.
            if self.named:
                self.glyph(m, rows)
            return [m]
        for a, b, good in runs(seen & ~hard):
            if good and (b-a)*step >= .45:
                why[a:b] = ''
                if not base[a:b].all():
                    self.authorize(piece(p, a*step, b*step))
        if self.named:
            unsure = pixels(self.unsure, xy)[0] & (why != '')
            why[unsure] = WHY['conditional']
            if x is not None and 'strip' in x:
                why[unsure & x['strip']] = STRIP
            blind = unsure & (why != STRIP) & self.cannot_tell(q, v, m.get('color'))
            why[blind] = UNREAD
            if not supplemental and self.from_aerial(m) and self.supported(m):
                for a, b, good in runs(blind):
                    if good:
                        part = piece(p, a*step, min(b*step, length(p)))
                        why[a:b] = ''
                        self.authorize(part)
                        self.unproven.append(cut(m['id'], part, self.camera, UNPROVEN, 'placement'))
        why[hard] = 'behind building or hard obstruction'
        if self.named and hard.any():
            name = self.blocked_by(xy)
            for k, reason in WHY.items():
                if k != 'conditional':
                    why[hard & (name == k)] = reason
        why[~inside] = 'off photo'
        if supplemental and x is not None:
            for a, b, label in list(runs(why)):
                if not label and (b-a)*step < 1.:
                    why[a:b] = 'insufficient own-paint support'
        if (m.get('aerial_unseen') and m.get('tag') == 'aerial-only' and m['kind'] != 'stripe'
                and np.any(why != '')):
            readable = base & pixels(self.open, xy)[0] & (self.reader.footprint(q, v) < .3)
            for a, b, label in list(runs(why)):
                if not label and (b-a)*step <= 3. and readable[a:b].mean() >= .8 and not seen[a:b].any():
                    why[a:b] = 'unseen cut stub on readable bare pavement'
        result = []
        for a, b, label in runs(why):
            part = piece(p, a*step, min(b*step, length(p)))
            if label:
                rows.append(cut(m['id'], part, self.camera, label, 'placement', label == 'boundary' and seen[a:b].any()))
            else:
                result.append(dict(m, ground_ft=part.tolist()) if a or b < len(q) else dict(m))
        return result

    def receipt(self):
        base = self.lot.ravel()
        labels = self.allowed.ravel().astype(np.int8) - base
        return dict(version=1, shape=list(self.lot.shape), lot_sha256=lot_hash(self.lot),
                    changes=[[int(a), int(b), int(v)] for a,b,v in runs(labels) if v])


def certain_lot(lot, cls):
    """The lot without the ground a handoff calls conditional: the one to give the painter."""
    from ..front.handoff import GROUND
    return (lot > 0) & (cls != GROUND['conditional'])


def lot_hash(lot):
    return sha256(np.packbits(lot > 0).tobytes()).hexdigest()


def restore_ground(lot, receipt):
    if receipt.get('version') != 1 or list(lot.shape) != receipt.get('shape') or lot_hash(lot) != receipt.get('lot_sha256'):
        raise ValueError('line keep: render lot does not match the placement ground receipt')
    flat = (lot > 0).ravel()
    last = 0
    for a, b, v in receipt['changes']:
        if not last <= a < b <= len(flat) or v not in (-1, 1):
            raise ValueError('line keep: malformed placement ground receipt')
        flat[a:b] = v > 0
        last = b
    return flat.reshape(lot.shape)


def linked(marks, decision, about=None, veto=None):
    """Join compatible open ends only along the straight chord supported in the original. ``about``: only joins of these mark ids;
    ``veto(ids, points, normals)`` refuses one."""
    endpoints = []
    for m in marks:
        if not stroke(m):
            continue
        p = path_of(m)
        for s in (p, p[::-1]):
            tip = s[-1]
            tail = piece(s, max(0, length(s)-1.5), length(s))[0]
            endpoints.append((m, tip, unit(tip-tail)))
    if not endpoints:
        return []
    tree = cKDTree(np.array([e[1] for e in endpoints]))
    pairs = []
    for a, b in tree.query_pairs(MAX_GAP):
        m, p, u = endpoints[a]; n, q, v = endpoints[b]
        d = length([p, q]); h = unit(q-p)
        if (m is n or m['kind'] != n['kind'] or (m.get('color') == 'blue') != (n.get('color') == 'blue')
                or d < .3 or min(u @ h, -v @ h) < np.cos(np.radians(14))):
            continue
        if about is not None and not about & {m['id'], n['id']}:
            continue
        pairs.append((d, a, b))
    covered = DirectionIndex(path_of(m) for m in marks if stroke(m))
    used, links = set(), []
    for _, a, b in sorted(pairs):
        if a in used or b in used:
            continue
        m, p, _ = endpoints[a]; n, q, _ = endpoints[b]
        pts = np.array([p, q]); x, seen = decision.evidence(pts, m.get('color'), joined=True)
        middle = (x['t'] > .25) & (x['t'] < length(pts)-.25)
        if not middle.any():
            middle[:] = True
        if seen[middle].mean() < .75 or any(not v and (j-i)*x['s'] > .65 for i,j,v in runs(seen[middle])):
            continue
        if covered.covered(x['q'][middle], x['v'][middle], .35).mean() > .5:
            continue
        if veto and veto({m['id'], n['id']}, x['q'][middle], x['v'][middle]):
            continue
        decision.authorize(pts)
        links.append(dict(m, ground_ft=pts.tolist(), kept='paint-supported straight gap',
                          sources=m.get('sources', [])+n.get('sources', []), tag='drone-only'))
        used.update((a, b))
    return links


def continuations(marks, decision, about=None, veto=None):
    """Walk supported open ends along their original tangent; don't chase an edge or trim a tip. ``about``, ``veto``: as in ``linked``."""
    out = []
    strokes = [m for m in marks if stroke(m)]
    for m in strokes:
        p = path_of(m)
        if length(p) < 1.5 or about is not None and m['id'] not in about:
            continue
        _, base = decision.evidence(p, m.get('color'))
        if base.mean() < .6:
            continue
        near = DirectionIndex(path_of(n) for n in strokes + out if n is not m)
        for s in (p, p[::-1]):
            tip = s[-1]
            h = unit(tip-piece(s, max(0, length(s)-1.5), length(s))[0])
            distance = 0.
            for _ in range(10):
                pts = tip + np.array([distance, distance+1.2])[:, None]*h
                x, seen = decision.evidence(pts, m.get('color'), radius=.32, joined=True)
                if seen.mean() < .8 or abs(np.median(x['offset'][seen])) > .18 or near.covered(x['q'], x['v']).any():
                    break
                if veto and veto({m['id']}, x['q'], x['v']):
                    break
                distance += 1.2
            if distance >= 2.4:
                pts = tip + np.array([0., distance])[:, None]*h
                decision.authorize(pts)
                out.append(dict(m, ground_ft=pts.tolist(), kept='straight continuation on original paint', tag='drone-only'))
    return out


def refine(result, decision, supplements=(), prior_cuts=(), drone=None, symbols=None, lean=None):
    """Operate on any placed result; supplemental strokes must already share its metric frame. ``drone``: the raw drone trace's strokes,
    drawn only where no copy of them is placed; ``symbols``: arrows and symbols the drone saw, drawn whole or not at all
    (both ``onetoone/drone_only.py``); ``lean(points)``: feet on the ground that a thing one foot high hides behind it."""
    marks, rows = [], list(prior_cuts)
    if decision.named:
        decision.learn(result['marks'])
    used = {m['id'] for m in result['marks']}
    serial = 0

    def append(m, keep_id=False):
        nonlocal serial
        if not keep_id:
            while True:
                serial += 1
                id_ = f'keep-{serial:04d}'
                if id_ not in used:
                    break
            used.add(id_)
            m = dict(m, id=id_)
        p = path_of(m)
        marks.append(dict(m, photo_px=decision.camera.to_photo(p).tolist()))

    for m in result['marks']:
        for i, part in enumerate(decision.placement(m, rows)):
            append(part, i == 0)
    index = None
    for m in supplements:
        if m.get('tag', 'drone-only') not in SEEN_TAGS or not stroke(m):
            continue
        index = index or DirectionIndex(path_of(n) for n in marks if stroke(n))
        for part in decision.placement(m, rows, supplemental=True, index=index):
            append(dict(part, kept='photo-supported uncovered portion'))
            index = None
    for m in linked(marks, decision):
        append(m)
    for m in continuations(marks, decision):
        append(m)
    more = {}
    if drone is not None:           # after line keep's own work, so that the raw trace can add to it and never take from it
        from .onetoone.drone_only import Copies, misses
        copies, new = Copies(marks, decision.reader.footprint), set()
        more['placement_misses'] = misses(drone, copies, decision)
        for m in drone:
            parts = decision.placement(m, rows, supplemental=True, index=copies) if stroke(m) else []
            for part in parts:
                append(dict(part, kept='drone stroke with no line placed on it'))
                new.add(marks[-1]['id'])
            if parts:
                copies = Copies(marks, decision.reader.footprint)

        def beside(ids, q, v):      # what line keep runs on from a raw stroke may not lie beside a placed line either
            return bool(copies.off_line(q, v, copies.read(q, v, ids)[1]).any())
        for grow in (linked, continuations) if new else ():
            for m in grow(marks, decision, new, beside):
                append(m)
    if symbols is not None:
        from .onetoone.drone_only import whole_symbols
        shut = lambda m: pixels(decision.allowed, decision.camera.to_photo(walk(path_of(m), 0)[1]))[0].mean() < .5
        closed = {r['id'] for r in rows}            # a placed arrow or symbol line keep refused is not painted, so it stands for nothing
        dead = [m for m in marks if m['kind'] in ('arrow', 'symbol') and m['id'] in closed and shut(m)]
        kept, more['drone_symbols'], gone = whole_symbols(symbols, [m for m in marks if not any(m is d for d in dead)], decision, lean, dead)
        marks[:] = [m for m in marks if not any(m is d for d in gone)]
        for m in kept:
            append(dict(m, kept='only the photo shows this arrow or symbol'))
    return dict(result, marks=marks, counts=dict(Counter(m['tag'] for m in marks)),
                line_keep=dict(ground=decision.receipt(), placement=cut_report(rows),
                               **(dict(unproven=cut_report(decision.unproven)) if decision.named else {}), **more))


def paths_for_painter(marks):
    from .natural.marks import wheelchair
    for m in marks:
        if m['kind'] == 'symbol':
            strokes, circles = wheelchair(m['center'], m['heading_deg'], m['size_ft'])
            yield from ((m, p) for p, _ in strokes)
            theta = np.linspace(0, 2*np.pi, 25)
            yield from ((m, np.asarray(c)+r*np.column_stack([np.cos(theta), np.sin(theta)])) for c,r in circles)
        else:
            p = m['pts']
            yield m, [*p,p[0]] if m['kind'] in ('fill','outline') and len(p) > 2 and p[0] != p[-1] else p


def painter_cuts(marks, camera, mask, layer, objects=None, wires=None):
    """Read the final paint layer, including sheet edges and every actual occlusion."""
    rows = []
    for m, pts in paths_for_painter(marks):
        p = np.asarray(pts, float)
        if length(p) <= 0:
            continue
        _, q, _, step, _ = walk(p, 0)
        xy = camera.to_photo(q)
        on_ground, inside = pixels(mask, xy)
        painted, _ = pixels(layer[..., 3], xy)
        why = np.where(painted > 0, '', np.where(on_ground, 'not painted after rasterization', 'boundary')).astype(object)
        if wires is not None:
            why[pixels(wires, xy)[0] >= .5] = 'wire'
        if objects is not None:
            why[pixels(objects, xy)[0] >= .5] = 'pole or standing object'
        why[~inside] = 'off photo'
        for a,b,label in runs(why):
            if label:
                rows.append(cut(m['id'], piece(p, a*step, min(b*step, length(p))), camera, label, 'painter'))
    return cut_report(rows)


def name_painter_cuts(report, cls):
    """The painter sees one closed mask; the handoff's map says what each closed piece really is."""
    from ..front.handoff import GROUND
    from ..slab.common import CODE
    names = {GROUND[k]: v for k, v in WHY.items() if k != 'conditional'}
    names[GROUND['conditional']] = 'uncertain ground without evidence'
    names[CODE['ground_fixture']] = 'pad or cover without visible paint'
    for row in report['cuts']:
        if row['reason'] == 'boundary' or row['reason'] == 'pole or standing object':
            codes, _ = pixels(cls, np.asarray(row['photo_px'], float))
            found = Counter(names[int(c)] for c in codes if int(c) in names)
            if found and not (row['reason'] != 'boundary' and WHY['base'] not in found):
                row['reason'] = WHY['base'] if WHY['base'] in found else found.most_common(1)[0][0]
    return cut_report(report['cuts'])


def settle_corners(marks, decision):
    """Resolve a shared corner only when one stroke visibly ends at the other."""
    from shapely import LineString, STRtree

    eligible = [m for m in marks if stroke(m)]
    geometry = [LineString(path_of(m)) for m in eligible]
    tree = STRtree(geometry)
    updated, cuts = {}, []
    for m, g in zip(eligible, geometry):
        p = path_of(m)
        total = length(p)
        if total < 2.5:
            continue
        lo, hi = 0., total
        for j in tree.query(g, predicate='intersects'):
            other = eligible[j]
            if m is other or m['group'] != other['group']:
                continue
            x = g.intersection(geometry[j])
            if x.geom_type != 'Point' or x.is_empty:
                continue
            at = g.project(x)
            if not .35 <= min(at, total-at) <= 1.2:
                continue
            a = geometry[j].project(x)
            if min(a,geometry[j].length-a) > .3:
                continue
            p2 = path_of(other)
            u = unit(np.diff(piece(p,max(0,at-.25),min(total,at+.25)),axis=0)).mean(0)
            v = unit(p2[1]-p2[0] if a < geometry[j].length/2 else p2[-1]-p2[-2])
            if abs(u@v) > .70:
                continue
            before, tail = ((piece(p,at+.15,min(total,at+2)),piece(p,0,at-.1)) if at < total-at
                            else (piece(p,max(0,at-2),at-.15),piece(p,at+.1,total)))
            _, in_paint = decision.evidence(before,m.get('color'))
            _, after = decision.evidence(tail,m.get('color'))
            if in_paint.mean() < .65 or after.any() or not pixels(decision.open,decision.camera.to_photo(tail))[0].all():
                continue
            if at < total-at:
                lo = max(lo,at)
            else:
                hi = min(hi,at)
        if lo > 0 or hi < total:
            new = piece(p,lo,hi)
            updated[m['id']] = dict(m, ground_ft=new.tolist(), photo_px=decision.camera.to_photo(new).tolist())
            for a,b in ((0,lo),(hi,total)):
                if b > a:
                    cuts.append(cut(m['id'],piece(p,a,b),decision.camera,'bare overshoot beyond shared corner','placement'))
    return [updated.get(m['id'],m) for m in marks], cuts


def clean_symbols(marks, image, camera):
    """Fit a wheelchair silhouette to the traced parts; refuse ambiguous or unreadable poses."""
    from collections import defaultdict
    from .natural.marks import wheelchair

    groups = defaultdict(list)
    for m in marks:
        if m.get('type') == 'symbol':
            groups[m['group']].append(m)
    replace, removed, ledger = {}, set(), []
    for group, members in groups.items():
        report = dict(group=group, ids=[m['id'] for m in members], status='kept traced strokes: pose not measurable')
        ledger.append(report)
        paths = [walk(np.asarray(m['pts']), 0)[1] for m in members if length(m['pts']) > 0]
        if not paths:
            continue
        trace = np.vstack(paths)
        center = (trace.min(0)+trace.max(0))*.5
        size = float(np.ptp(trace, axis=0).max())
        if not 1.5 <= size <= 8 or len(members) < 2:
            continue
        uv = camera.to_photo(trace)
        if np.ptp(uv, axis=0).min() < 6 or not pixels(image[..., 0], uv)[1].all():
            continue
        actual = cKDTree(trace)
        fits = []
        for deg in range(0, 360, 10):
            for scale in (.9, 1., 1.15, 1.3):
                fs = size*scale
                strokes, circles = wheelchair(center, deg, fs)
                glyph = np.vstack([walk(np.asarray(p), 0)[1] for p,_ in strokes] + [np.array([c]) for c,_ in circles])
                glyph += center-(glyph.max(0)+glyph.min(0))*.5
                delta = np.median(trace[actual.query(glyph)[1]]-glyph, axis=0)
                glyph += delta
                loss = (actual.query(glyph)[0].mean() + cKDTree(glyph).query(trace)[0].mean()) / fs
                g, _ = wheelchair(center, deg, fs)
                shift = glyph[0] - walk(np.asarray(g[0][0]), 0)[1][0]
                fits.append((float(loss), deg, fs, center+shift))
        loss, deg, feet, at = min(fits, key=lambda r: r[0])
        other = min(r[0] for r in fits if abs((r[1]-deg+180)%360-180) >= 45)
        if loss > .16 or other < 1.18*loss or not any(m.get('source') == 'paint' for m in members):
            report.update(loss=loss, competing_loss=other)
            continue
        ids = [m['id'] for m in members]
        lead = max(members, key=lambda m: length(m['pts']))
        symbol = {k:v for k,v in lead.items() if k != 'pts'}
        symbol.update(kind='symbol', center=at.tolist(), size_ft=feet, heading_deg=deg,
                      sources=[s for m in members for s in m.get('sources', [])])
        replace[lead['id']] = symbol
        removed.update(ids)
        report.update(status='clean symbol', center=at.tolist(), heading_deg=deg, size_ft=feet, fit_error=loss)
    return [replace.get(m['id'], m) for m in marks if m['id'] not in removed or m['id'] in replace], ledger
