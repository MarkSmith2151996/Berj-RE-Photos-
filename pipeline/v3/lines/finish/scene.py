"""One photo's working set for the finish chain: images, masks, visibility, evidence and the marks."""
import cv2 as cv
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from ..loop.site import tf
from . import finder, marks as mk, visibility, zones
from .evidence import Evidence


class Scene:
    def __init__(self, site, slab, keep, state, log=print):
        self.site = site; self.base = site.base; self.lot = site.lot.astype(bool); self.cars = site.cars.astype(bool)
        self.keep = keep.astype(bool); self.slab = slab; self.state = state; self.log = log
        self.h, self.w = self.lot.shape
        # where a line may ever be drawn: the lot, never a kept object. A thin kept thing (an overhead wire) is
        # masked much wider than it is, so there only its own pixels (the ones that differ from the pavement
        # beside them) stay on top; the paint runs unbroken up to the wire itself.
        thin = visibility.thin_parts(self.keep, self.w)
        gray = cv.cvtColor(slab, cv.COLOR_BGR2GRAY); k = max(9, int(self.w * .006) | 1)
        own = thin & (cv.absdiff(gray, cv.medianBlur(gray, k)) > 9)
        own = cv.dilate(own.astype(np.uint8), np.ones((3, 3), np.uint8))
        # a wire or a pole is a long streak; specks of pavement grain inside the wide mask are not it (they would chip the paint)
        n, lab, st, _ = cv.connectedComponentsWithStats(own, 8)
        streak = np.maximum(st[:, cv.CC_STAT_WIDTH], st[:, cv.CC_STAT_HEIGHT]) >= max(12, int(self.w * .006)); streak[0] = False
        own = streak[lab]
        self.keep_solid = (self.keep & ~thin) | (own & thin)
        self.thin = cv.dilate(thin.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0      # wires and what lies right beside them
        self.allowed = self.lot & ~self.keep_solid
        self.lotf = self.lot.astype(np.float32)
        self.vis = None; self.ev = None; self.marks = []; self.by_id = {}
        self.row_trend = {}; self.moved = []; self.moved_arr = None; self.cache = {}; self.report = {}

    def see(self):
        self.vis, rep = visibility.build(self.base, self.lot, self.cars, self.keep)
        self.ev = Evidence(self.base, self.vis)
        self.report['visibility'] = rep
        return rep

    def index(self):
        self.by_id = {m['id']: m for m in self.marks}

    def live(self):
        return [m for m in self.marks if not m.get('dropped')]

    # ---- the measuring chain ---------------------------------------------------
    def measure(self):
        """Rows line by line, then zones, then arrows and symbols; marks end up measured in photo pixels."""
        self.marks = mk.from_state(self.state); self.index()
        for m in self.marks: m['visible'] = None
        self.report['rows'] = finder.find_rows(self)
        self.report['zones'] = zones.fit_zones(self)
        self.report['marks'] = zones.fit_marks(self)
        # a zone's own divider stub follows its zone
        for m in self.marks:
            if m['kind'] == 'line' and m.get('of') and m['of'] in self.by_id and '_expected' in self.by_id[m['of']]:
                z = self.by_id[m['of']]; d = np.asarray(z['outline']).mean(axis=0) - z['_expected'].mean(axis=0)
                if m.get('evidence') == 'aerial': m['ends'] = np.asarray(m['ends']) + d
        self.report['clip'] = self.clip()
        self.report['refine'] = self.refine()
        self.colours()
        self.report['counts'] = self.counts()
        return self.report

    def lot_polygon(self):
        if 'lot_poly' not in self.cache:
            cs, hier = cv.findContours(self.lot.astype(np.uint8), cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
            hier = hier[0] if hier is not None else []
            polys = [Polygon(c[:, 0]).buffer(0) for c, h in zip(cs, hier) if h[3] < 0 and len(c) >= 3 and cv.contourArea(c) > 200]
            # what stands inside the lot (a building, an island) is not the lot: zones are cut there as at the outer edge
            holes = [Polygon(c[:, 0]).buffer(0) for c, h in zip(cs, hier) if h[3] >= 0 and len(c) >= 3 and cv.contourArea(c) > (.008 * self.w) ** 2]
            poly = unary_union(polys) if polys else Polygon()
            if holes: poly = poly.difference(unary_union(holes))
            self.cache['lot_poly'] = poly.simplify(1.)
        return self.cache['lot_poly']

    def inside(self, pts):
        q = np.rint(np.asarray(pts, float).reshape(-1, 2)).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < self.w) & (q[:, 1] < self.h)
        out = np.zeros(len(q), bool); out[ok] = self.lot[q[ok, 1], q[ok, 0]]
        return out

    def clip_one(self, m):
        """Cut one mark to the lot. Returns 'trimmed', 'cut', 'dropped' or None."""
        lot = self.lot_polygon()
        if m.get('dropped'): return None
        if m['kind'] == 'line':
            a, b = np.asarray(m['ends'], float)
            if not np.isfinite([a, b]).all(): m['dropped'] = 'outside the photo'; return 'dropped'
            n = max(8, int(np.linalg.norm(b - a) / 2)); t = np.linspace(0, 1, n); ins = self.inside(a + t[:, None] * (b - a))
            if ins.mean() < .2: m['dropped'] = 'outside the lot'; return 'dropped'
            if ins.all(): return None
            idx = np.flatnonzero(ins); runs = np.split(idx, np.flatnonzero(np.diff(idx) > max(3, n // 8)) + 1)
            run = max(runs, key=len)       # the longest stretch on the lot (small breaks are kept objects, not the lot edge)
            m['ends'] = np.array([a + t[run[0]] * (b - a), a + t[run[-1]] * (b - a)]); m['stops_at'] = 'lot edge'; return 'trimmed'
        if m['kind'] == 'wedge':
            kept = []; cut_any = False
            for p in m.get('pieces', []):
                ring = np.asarray(p['outline'], float)
                if len(ring) < 3 or not np.isfinite(ring).all(): continue
                poly = Polygon(ring).buffer(0); part = poly.intersection(lot)
                if part.is_empty or part.area < .25 * max(poly.area, 1e-6): continue
                if part.area < .97 * poly.area:
                    geoms = [g for g in getattr(part, 'geoms', [part]) if g.geom_type == 'Polygon']
                    if not geoms: continue
                    big = max(geoms, key=lambda g: g.area); new_ring = np.asarray(big.exterior.coords)[:-1]
                    if p.get('painted') is not None:      # shapely may start elsewhere or turn the other way: match flags by position
                        fe = [(ring[k], ring[(k + 1) % len(ring)], bool(p['painted'][k])) for k in range(len(ring))] if len(p['painted']) == len(ring) else mk.flag_edges(m)
                        fl = mk.carry_flags(fe, new_ring)
                        if fl: p['painted'] = fl
                        else: p.pop('painted', None)
                    p['outline'] = new_ring; cut_any = True
                    cut = []
                    for st in p.get('stripes', []):
                        seg = LineString(st).intersection(big)
                        cut += [np.asarray(g.coords) for g in getattr(seg, 'geoms', [seg]) if g.geom_type == 'LineString' and g.length > 3]
                    p['stripes'] = cut; m['stops_at'] = 'lot edge'
                kept.append(p)
            if not kept: m['dropped'] = 'outside the lot'; return 'dropped'
            m['pieces'] = kept
            if cut_any:      # the zone's outline is what is left of it
                whole = unary_union([Polygon(np.asarray(p['outline'], float)).buffer(0) for p in kept])
                geoms = [g for g in getattr(whole, 'geoms', [whole]) if g.geom_type == 'Polygon' and not g.is_empty]
                if geoms: m['outline'] = np.asarray(max(geoms, key=lambda g: g.area).exterior.coords)[:-1]
            return 'cut' if cut_any else None
        pts = np.asarray(m.get('outline', m.get('path')), float)
        if not np.isfinite(pts).all() or self.inside(pts).mean() < .5: m['dropped'] = 'outside the lot'; return 'dropped'
        return None

    def clip(self):
        """Paint never leaves the lot: a line stops at the lot edge, a zone is cut to the lot, a mark mostly outside is
        dropped. A line that lies under a kept object (a building, a canopy) for most of its length is dropped too."""
        rep = dict(lines_trimmed=0, lines_dropped=0, zones_cut=0, zones_dropped=0, marks_dropped=0, under_objects=0)
        for m in self.marks:
            r = self.clip_one(m)
            if r is None: pass
            elif m['kind'] == 'line': rep['lines_trimmed' if r == 'trimmed' else 'lines_dropped'] += 1
            elif m['kind'] == 'wedge': rep['zones_cut' if r == 'cut' else 'zones_dropped'] += 1
            else: rep['marks_dropped'] += 1
            if m['kind'] == 'line' and not m.get('dropped') and self.trim_to_ground(m): rep['under_objects'] += 1
        return rep

    def trim_to_ground(self, m):
        """A line stops at a solid kept object it runs into; one mostly under kept objects is dropped."""
        a, b = np.asarray(m['ends'], float); n = max(8, int(np.linalg.norm(b - a) / 2)); t = np.linspace(0, 1, n)
        q = np.rint(a + t[:, None] * (b - a)).astype(int); ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < self.w) & (q[:, 1] < self.h)
        free = np.zeros(n, bool); free[ok] = self.allowed[q[ok, 1], q[ok, 0]]
        if free.all(): return None
        if free.mean() < .35:
            m['dropped'] = 'under a kept object'; return dict(fix='remove', id=m['id'], reason=m['dropped'])
        idx = np.flatnonzero(free); lo, hi = idx[0], idx[-1]
        if lo < .12 * n and hi > .88 * n - 1: return None      # only crossed by something (a corral rail, a wire)
        lo = lo if lo >= .12 * n else 0; hi = hi if hi <= .88 * n - 1 else n - 1
        m['ends'] = np.array([a + t[lo] * (b - a), a + t[hi] * (b - a)]); m['stops_at'] = 'kept object'
        return dict(fix='trim_to_ground', id=m['id'])

    def refine(self, sectors=None):
        """The last measuring touch, which needs every mark in place: each line end the photo shows moves out to the tip
        of its own paint. `sectors`: only marks of these sectors."""
        from . import fixes
        owner = fixes.owner_map(self); rep = dict(tips=0)
        for m in self.marks:
            if m['kind'] == 'line' and not m.get('dropped') and (sectors is None or m.get('sector') in sectors): rep['tips'] += bool(fixes.snap_tips(self, m, owner))
        return rep

    def colours(self):
        """Paint colour where the measuring left it open. A zone, arrow or symbol in clear view takes the colour its own
        paint shows (the same white/yellow rule as a measured line; a traced blue stays blue). A line the photo
        does not show takes the colour most of its row's measured lines have, and a row has one colour."""
        from .evidence import colour_of
        for c in ('white', 'yellow', 'blue'): zones.soft(self, c)
        zs = self.cache['paint_z']; rep = dict(zones=0, marks=0, lines=0); wl = max(3, int(self.w / 900)) | 1
        for m in self.marks:
            if m.get('dropped') or m['kind'] == 'line' or m.get('color') == 'blue': continue
            q = mk.points(m); q = q[np.isfinite(q).all(axis=1)]
            if len(q) < 2: continue
            x0, y0 = np.maximum(np.floor(q.min(axis=0)).astype(int) - wl - 1, 0); x1, y1 = np.minimum(np.ceil(q.max(axis=0)).astype(int) + wl + 2, [self.w, self.h])
            if x1 - x0 < 3 or y1 - y0 < 3: continue
            band = np.zeros((y1 - y0, x1 - x0), np.uint8)
            for cls, seg, closed in mk.segments(m):
                if np.isfinite(seg).all() and len(seg) >= 2: cv.polylines(band, [np.rint(seg - [x0, y0]).astype(np.int32)], closed, 1, wl)
            if m['kind'] != 'wedge' and 'outline' in m and len(m['outline']) >= 3: cv.fillPoly(band, [np.rint(np.asarray(m['outline'], float) - [x0, y0]).astype(np.int32)], 1)
            win = (slice(y0, y1), slice(x0, x1)); li, ye, bl = zs['light'][win], zs['yellow'][win], zs['blue'][win]
            sel = (band > 0) & (self.vis[win] == 2) & (np.maximum(li, ye) > 3.5) & ~self.thin[win]
            if sel.sum() < 40: continue
            col = colour_of(dict(light=float(np.median(li[sel])), yellow=float(np.median(ye[sel])), blue=float(np.median(bl[sel]))), None)
            if col in ('white', 'yellow') and col != (m.get('color_measured') or m.get('color')):
                m['color_measured'] = col; m['color_source'] = 'photo'; rep['zones' if m['kind'] == 'wedge' else 'marks'] += 1
        rows = {}
        for m in self.marks:
            if m['kind'] == 'line' and not m.get('dropped') and not m.get('of') and m.get('row'): rows.setdefault(m['row'], []).append(m)
        for g, ms in rows.items():
            seen = [m.get('color_measured') or m.get('color') for m in ms if m.get('evidence') == 'photo' and m.get('color_source') != 'row']
            seen = [c for c in seen if c in ('white', 'yellow')]      # (a line the photo shows without contradicting its traced colour counts with that colour)
            if len(seen) < 2: continue
            top = max(('white', 'yellow'), key=seen.count)
            if seen.count(top) < .6 * len(seen): continue
            lone_blue = sum(1 for m in ms if m.get('color_measured') == 'blue' and m.get('color') != 'blue') < 2
            for m in ms:
                cur = m.get('color_measured') or m.get('color')
                # one line reading blue in a row traced another colour is white paint in a shadow (an accessible stall has two)
                lone = cur == 'blue' and lone_blue and m.get('color') != 'blue'
                if (cur == 'blue' and not lone) or cur == top: continue
                if not lone and m.get('evidence') == 'photo' and m.get('color_measured') and seen.count(top) < .75 * len(seen): continue
                m['color_measured'] = top; m['color_source'] = 'row'; rep['lines'] += 1
        self.report['colours'] = rep
        return rep

    def taken(self, z):
        """Pixels of paint that belong to marks other than `z` (lines widened a little, zones filled)."""
        out = np.zeros((self.h, self.w), np.uint8); w = max(3, int(self.w / 700)) * 2 + 3
        for m in self.marks:
            if m is z or m.get('dropped'): continue
            if m['kind'] == 'line' and np.isfinite(m['ends']).all():
                e = np.rint(np.asarray(m['ends'])).astype(int); cv.line(out, tuple(int(v) for v in e[0]), tuple(int(v) for v in e[1]), 1, w)
            elif m['kind'] == 'wedge' and np.isfinite(m['outline']).all():
                cv.fillPoly(out, [np.rint(np.asarray(m['outline'])).astype(np.int32)], 1)
            elif 'outline' in m and np.isfinite(m['outline']).all() and len(m['outline']) >= 3:      # arrows and symbols, with room around
                cv.fillPoly(out, [np.rint(np.asarray(m['outline'])).astype(np.int32)], 1); cv.polylines(out, [np.rint(np.asarray(m['outline'])).astype(np.int32)], True, 1, 3 * w)
        return out > 0

    def counts(self):
        lines = [m for m in self.marks if m['kind'] == 'line' and m['type'] != 'divider' and not m.get('of')]
        live = [m for m in lines if not m.get('dropped')]
        ev = lambda name: sum(1 for m in live if m.get('evidence') == name)
        return dict(lines=len(lines), drawn=len(live), dropped=len(lines) - len(live), photo=ev('photo'), neighbours=ev('neighbours'), aerial=ev('aerial'),
                    lengths_differ_from_row=sum(1 for m in live if abs(m.get('length_ft', 0) - m.get('row_length_ft', 0)) > .75),
                    zones=sum(1 for m in self.marks if m['kind'] == 'wedge' and not m.get('dropped')),
                    zones_photo=sum(1 for m in self.marks if m['kind'] == 'wedge' and not m.get('dropped') and m.get('evidence') in ('photo', 'photo_only')),
                    zones_extended=sum(1 for m in self.marks if m.get('extended')),
                    arrows_symbols=sum(1 for m in self.marks if m['kind'] in ('arrow', 'symbol', 'mark') and not m.get('dropped')))
