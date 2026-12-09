"""Place the rule-built layout on the photo: orientation test, photo-wide fit, rigid rows."""
import numpy as np
import cv2 as cv
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from .site import photo_to_ground, tf

FIT_CLASSES = ('stall', 'divider', 'wedge')


def sim(theta, scale, tx, ty, mirror=False):
    c, s = np.cos(theta) * scale, np.sin(theta) * scale; m = -1. if mirror else 1.
    return np.array([[c, -s * m, tx], [s, c * m, ty], [0, 0, 1.]])


def fit_sim(src, dst, mirror=False):
    """Least-squares similarity src -> dst (both (n,2))."""
    a = np.asarray(src, float).copy(); b = np.asarray(dst, float)
    if mirror: a[:, 1] *= -1
    za = a[:, 0] + 1j * a[:, 1]; zb = b[:, 0] + 1j * b[:, 1]
    ma, mb = za.mean(), zb.mean()
    k = np.sum((zb - mb) * np.conj(za - ma)) / max(1e-9, np.sum(abs(za - ma) ** 2)); t = mb - k * ma
    return sim(np.angle(k), abs(k), t.real, t.imag, mirror)


def sample(prims, step_ft=1., classes=FIT_CLASSES):
    """Points along primitives, with the index of the primitive each came from."""
    pts, idx = [], []
    for j, p in enumerate(prims):
        if p['cls'] not in classes: continue
        q = np.asarray(p['pts'], float)
        if p['closed']: q = np.r_[q, q[:1]]
        for a, b in zip(q, q[1:]):
            n = max(2, int(np.linalg.norm(b - a) / step_ft) + 1)
            pts.append(np.linspace(a, b, n)); idx += [j] * n
    return (np.vstack(pts), np.array(idx)) if pts else (np.zeros((0, 2)), np.zeros(0, int))


class Placer:
    """Holds the photo evidence and scores any ground->photo mapping against it."""

    def __init__(self, site):
        self.site = site
        self.h, self.w = site.base.shape[:2]
        self.tol = max(2.5, self.w / 1500)         # on-paint tolerance in px, scaled to the photo
        self.cap = 4 * self.tol

    def ground_to_photo(self, cam):
        return np.linalg.inv(photo_to_ground(self.site.base.shape, cam))

    def visible(self, q):
        qi = np.rint(q).astype(int)
        ok = np.isfinite(q).all(axis=1) & (qi[:, 0] >= 0) & (qi[:, 1] >= 0) & (qi[:, 0] < self.w) & (qi[:, 1] < self.h)
        out = np.zeros(len(q), bool); out[ok] = self.site.valid[qi[ok, 1], qi[ok, 0]]
        return out

    def dist(self, q):
        q = np.where(np.isfinite(q), q, -1e6)
        return np.minimum(map_coordinates(self.site.dt, [q[:, 1], q[:, 0]], order=1, mode='constant', cval=self.cap), self.cap)

    def raw_dist(self, q):
        q = np.where(np.isfinite(q), q, -1e6)
        return map_coordinates(self.site.dt, [q[:, 1], q[:, 0]], order=1, mode='constant', cval=1e3)

    def on_paint(self, hmat, pts):
        """(share of visible samples on paint, number visible)."""
        q = tf(hmat, pts); v = self.visible(q)
        if v.sum() < 5: return 0., int(v.sum())
        return float((self.dist(q[v]) <= self.tol).mean()), int(v.sum())

    def coverage(self, hmat, prims, pad_ft=3.):
        """Share of detected paint inside the drawn footprint that has a drawn line on it."""
        pts, _ = sample(prims, .5, ('stall', 'divider', 'wedge', 'stripe', 'mark'))
        if not len(pts): return 0., 0
        q = tf(hmat, pts); q = q[np.isfinite(q).all(axis=1)]
        lo = np.floor(q.min(axis=0)).astype(int) - 30; hi = np.ceil(q.max(axis=0)).astype(int) + 30
        lo = np.maximum(lo, 0); hi = np.minimum(hi, [self.w, self.h])
        if (hi - lo).min() < 8: return 0., 0
        drawn = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
        for p in prims:
            g = tf(hmat, p['pts'])
            if np.isfinite(g).all():
                cv.polylines(drawn, [np.rint(g - lo).astype(np.int32)], bool(p['closed']), 255, 1)
        hull = cv.convexHull(np.rint(q - lo).astype(np.int32))
        zone = np.zeros_like(drawn); cv.fillConvexPoly(zone, hull, 255)
        paint = self.site.paint[lo[1]:hi[1], lo[0]:hi[0]] & (zone > 0)
        if paint.sum() < 20: return 1., int(paint.sum())
        d = cv.distanceTransform(255 - drawn, cv.DIST_L2, 3)
        return float((d[paint] <= 1.5 * self.tol).mean()), int(paint.sum())

    def paint_inside(self, hmat, ring, band=1.5, cap=20000):
        """Photo pixels (x, y) of visible paint inside a ground polygon, `band` * tol px clear of its outline.

        The band leaves out the outline's own paint, so what is left is what the zone's stripes must explain.
        """
        q = tf(hmat, ring); none = np.zeros((0, 2), int)
        if len(q) < 3 or not np.isfinite(q).all() or np.abs(q).max() > 1e6: return none
        lo = np.maximum(np.floor(q.min(axis=0)).astype(int), 0); hi = np.minimum(np.ceil(q.max(axis=0)).astype(int) + 1, [self.w, self.h])
        if (hi - lo).min() < 3: return none
        r = np.rint(q - lo).astype(np.int32); mask = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
        cv.fillPoly(mask, [r], 1); cv.polylines(mask, [r], True, 0, max(1, int(round(2 * band * self.tol))))
        ys, xs = np.nonzero((mask > 0) & self.site.paint[lo[1]:hi[1], lo[0]:hi[0]] & self.site.valid[lo[1]:hi[1], lo[0]:hi[0]])
        p = np.c_[xs + lo[0], ys + lo[1]]
        return p[::int(np.ceil(len(p) / cap))] if len(p) > cap else p

    # ---- photo-wide fit ---------------------------------------------------
    def seed(self, matches_ft, matches_px, cam):
        """Similarity seeds (both orientations) from tracer matches, by exhaustive pair consensus."""
        g = tf(photo_to_ground(self.site.base.shape, cam), matches_px)
        out = []
        n = len(g)
        for mirror in (False, True):
            best = None
            for i in range(n):
                for j in range(i + 1, n):
                    if np.linalg.norm(matches_ft[i] - matches_ft[j]) < 30: continue
                    m = fit_sim(matches_ft[[i, j]], g[[i, j]], mirror)
                    s = np.hypot(m[0, 0], m[1, 0])
                    if not .6 < s < 1.6: continue
                    e = np.linalg.norm(tf(self.ground_to_photo(cam) @ m, matches_ft) - matches_px, axis=1)
                    inl = e < .06 * self.w
                    if best is None or inl.sum() > best[0] or (inl.sum() == best[0] and e[inl].mean() < best[1]):
                        best = (int(inl.sum()), float(e[inl].mean()), inl)
            if best and best[0] >= 2:
                out.append((mirror, fit_sim(matches_ft[best[2]], g[best[2]], mirror), best[2]))
        return out

    def seed_blind(self, prims, cam, top=4, res=1.5):
        """Seeds without any match: correlate the layout with photo paint thrown onto the ground.

        The compass heading can be far off, so every rotation within 80 degrees, a few scales and
        both orientations are tried; translation comes from an FFT correlation peak.
        """
        ys, xs = np.nonzero(self.site.paint)
        if len(xs) < 200: return []
        if len(xs) > 60000:
            k = np.random.default_rng(0).choice(len(xs), 60000, replace=False); xs, ys = xs[k], ys[k]
        g = tf(photo_to_ground(self.site.base.shape, cam), np.c_[xs, ys])
        g = g[np.isfinite(g).all(axis=1) & (np.linalg.norm(g, axis=1) < 900)]
        pts, _ = sample(prims, 1.)
        c = pts.mean(axis=0); reach = np.abs(pts - c).max() + 10
        lo = g.min(axis=0) - reach; n = np.ceil((g.max(axis=0) + reach - lo) / res).astype(int)
        n = (cv.getOptimalDFTSize(int(n[0])), cv.getOptimalDFTSize(int(n[1])))
        def raster(q):
            img = np.zeros((n[1], n[0]), np.float32)
            i = np.rint((q - lo) / res).astype(int); ok = (i[:, 0] >= 0) & (i[:, 1] >= 0) & (i[:, 0] < n[0]) & (i[:, 1] < n[1])
            np.add.at(img, (i[ok, 1], i[ok, 0]), 1.); return cv.GaussianBlur(np.minimum(img, 3.), (0, 0), 1.2)
        fb = np.fft.rfft2(raster(g))
        cands = []
        for mirror in (False, True):
            for sc in (.85, .92, 1., 1.08, 1.16):
                for th in np.radians(np.arange(-80, 80.1, 2.)):
                    m0 = sim(th, sc, 0, 0, mirror)
                    q = tf(m0, pts - c)                       # layout about its own centre, placed at grid origin
                    a = raster(q + lo + reach)
                    corr = np.fft.irfft2(fb * np.conj(np.fft.rfft2(a)), s=a.shape)
                    k = int(np.argmax(corr)); dy, dx = np.unravel_index(k, corr.shape)
                    t = np.array([dx, dy]) * res + lo + reach - (lo)   # shift of the layout centre in ground feet
                    t = np.array([dx, dy]) * res + reach
                    cands.append((float(corr.flat[k]) / max(1., a.sum()) ** .5, mirror, th, sc, lo + t))
        cands.sort(key=lambda z: -z[0])
        out = []
        for score, mirror, th, sc, centre in cands:
            if sum(o[0] == mirror for o in out) >= top: continue
            if any(o[0] == mirror and np.linalg.norm(o[3] - centre) < 8 and abs(o[4] - th) < .07 for o in out): continue
            m0 = sim(th, sc, 0, 0, mirror); t = centre - tf(m0, [c])[0]
            m = m0.copy(); m[:2, 2] = t
            out.append((mirror, m, None, centre, th, score))
        return [(o[0], o[1], o[2]) for o in out]

    def global_fit(self, prims, cam0, seed, mirror, matches_ft=None, matches_px=None, inliers=None):
        """Refine pitch, roll, focal scale and one ground similarity on visible paint (+ soft matches)."""
        pts, _ = sample(prims, 1.5)
        th0 = np.arctan2(seed[1, 0], seed[0, 0]); s0 = np.hypot(seed[0, 0], seed[1, 0])
        mft = matches_ft[inliers] if matches_ft is not None and inliers is not None else np.zeros((0, 2))
        mpx = matches_px[inliers] if matches_px is not None and inliers is not None else np.zeros((0, 2))

        def unpack(x):
            cam = dict(cam0, pitch_deg=cam0['pitch_deg'] + x[0], roll_deg=cam0['roll_deg'] + x[1],
                       focal_px=cam0['focal_px'] * (1 + x[6]))
            return cam, sim(th0 + x[2], s0 * (1 + x[3]), seed[0, 2] + x[4], seed[1, 2] + x[5], mirror)

        def res(x, wm, cap):
            cam, m = unpack(x); hm = self.ground_to_photo(cam) @ m
            q = tf(hm, pts); v = self.visible(q)
            d = np.full(len(q), cap); d[v] = np.minimum(self.raw_dist(q[v]), cap)
            r = [d / cap / np.sqrt(len(d))]
            if len(mft):
                e = (tf(hm, mft) - mpx).ravel() / (.02 * self.w)
                r.append(wm * e / np.sqrt(len(e)))
            return np.concatenate(r)

        lb = [-4, -2, -.2, -.15, -80, -80, -.06]; ub = [4, 2, .2, .15, 80, 80, .06]
        x = np.zeros(7)
        for wm, fs, cap in ((2., .5, 12 * self.tol), (.5, .25, 6 * self.tol), (.15, .15, self.cap)):   # matches lead first, paint decides last
            o = least_squares(res, x, args=(wm, cap), bounds=(lb, ub), loss='soft_l1', f_scale=fs,
                              diff_step=[2e-3, 2e-3, 1e-3, 1e-3, 5e-3, 5e-3, 1e-3], x_scale=[1, 1, .02, .02, 5, 5, .02], max_nfev=120)
            x = np.clip(o.x, lb, ub)
        cam, m = unpack(x)
        hm = self.ground_to_photo(cam) @ m
        share, nvis = self.on_paint(hm, pts)
        err = np.linalg.norm(tf(hm, mft) - mpx, axis=1) if len(mft) else np.zeros(0)
        return dict(cam=cam, sim=m, h=hm, mirror=mirror, on_paint=share, visible=nvis, scale=float(np.hypot(m[0, 0], m[1, 0])),
                    match_px=err.round(1).tolist(), delta=x.round(4).tolist())

    # ---- camera from the photo's own painted lines -------------------------
    def snap_lines(self, hm_of, prims, classes=('stall', 'divider')):
        """Pair each drawn line with the painted line next to it.

        Returns (segment feet (n,2,2), observed photo points (n,2,2)). A line is paired only when a
        clear majority of its visible samples land on paint at one sideways offset and no rival
        offset is nearly as good, so a stall line is never paired with its neighbour by default.
        """
        seg, obs = [], []
        for p in prims:
            if p['cls'] not in classes: continue
            hm = hm_of(p['group']); q = np.asarray(p['pts'], float)
            for a, b in zip(q, q[1:]):
                pa, pb = tf(hm, [a, b])
                if not np.isfinite([pa, pb]).all(): continue
                length = np.linalg.norm(pb - pa)
                if length < 12 * self.tol: continue
                s = pa + np.linspace(.08, .92, max(12, int(length / 4)))[:, None] * (pb - pa)
                vis = self.visible(s)
                if vis.sum() < 8: continue
                s = s[vis]; d = (pb - pa) / length; n = np.array([-d[1], d[0]]); c = s.mean(axis=0)
                reach = max(6., min(.35 * length, 14 * self.tol)) if p['cls'] == 'divider' else max(6., 12 * self.tol)
                offs = np.arange(-reach, reach + .5, 1.)
                best = None; table = {}
                for tilt in np.radians([-2, -1, 0, 1, 2]):
                    ct, st_ = np.cos(tilt), np.sin(tilt)
                    r = (s - c) @ np.array([[ct, st_], [-st_, ct]]) + c
                    pts = r[None] + offs[:, None, None] * n
                    hit = (self.raw_dist(pts.reshape(-1, 2)).reshape(len(offs), -1) <= 1.5).mean(axis=1)
                    k = int(np.argmax(hit))
                    if best is None or hit[k] > best[0]: best = (float(hit[k]), offs[k], tilt, r, hit)
                score, off, tilt, r, hit = best
                rival = hit[np.abs(offs - off) > 4 * self.tol]
                if score < .55 or (len(rival) and rival.max() > .8 * score): continue
                o = r + off * n
                seg.append([a + .08 * (b - a), a + .92 * (b - a)]); obs.append([o[0], o[-1]])
        return np.array(seg).reshape(-1, 2, 2), np.array(obs).reshape(-1, 2, 2)

    def camera_from_lines(self, cam0, m0, seg, obs, mft=None, mpx=None):
        """Re-solve pitch, roll, focal and the ground similarity so drawn lines pass through their paint."""
        mirror = np.linalg.det(m0[:2, :2]) < 0
        th0 = np.arctan2(m0[1, 0], m0[0, 0]); s0 = np.hypot(m0[0, 0], m0[1, 0])
        def unpack(x):
            cam = dict(cam0, pitch_deg=cam0['pitch_deg'] + x[0], roll_deg=cam0['roll_deg'] + x[1], focal_px=cam0['focal_px'] * (1 + x[6]))
            return cam, sim(th0 + x[2], s0 * (1 + x[3]), m0[0, 2] + x[4], m0[1, 2] + x[5], mirror)
        def res(x):
            cam, m = unpack(x); hm = self.ground_to_photo(cam) @ m
            a = tf(hm, seg[:, 0]); b = tf(hm, seg[:, 1]); d = b - a
            n = np.c_[-d[:, 1], d[:, 0]] / np.maximum(1e-6, np.linalg.norm(d, axis=1))[:, None]
            r = np.r_[((obs[:, 0] - a) * n).sum(axis=1), ((obs[:, 1] - a) * n).sum(axis=1)] / self.tol
            if mft is not None and len(mft):   # matched ground points keep the solve from sliding along the rows
                r = np.r_[r, (tf(hm, mft) - mpx).ravel() / (.01 * self.w)]
            return r
        lb = [-5, -3, -.3, -.2, -120, -120, -.03]; ub = [5, 3, .3, .2, 120, 120, .03]
        o = least_squares(res, np.zeros(7), bounds=(lb, ub), loss='soft_l1', f_scale=1.5, x_scale=[1, 1, .02, .02, 5, 5, .02])
        cam, m = unpack(o.x)
        r = np.abs(res(o.x))[:2 * len(seg)] * self.tol
        return cam, m, dict(lines=int(len(seg)), median_px=float(np.median(r)), p90_px=float(np.percentile(r, 90)), delta=o.x.round(4).tolist())

    def map_from_lines(self, h0, seg, obs, mft=None, mpx=None, bound=.06):
        """Free 8-parameter correction of a ground->photo map from paired lines and matched points.

        A real lens is not the ideal pinhole the metadata describes (principal point, focal and
        residual distortion), so the last step lets the plane-to-photo map itself move a little.
        """
        nrm = np.array([[1 / self.w, 0, -.5], [0, 1 / self.w, -.5 * self.h / self.w], [0, 0, 1.]]); inv = np.linalg.inv(nrm)
        def hmap(v):
            m = inv @ (np.eye(3) + np.r_[v, 0].reshape(3, 3)) @ nrm @ h0
            return m / m[2, 2]
        def res(v):
            hm = hmap(v)
            a = tf(hm, seg[:, 0]); b = tf(hm, seg[:, 1]); d = b - a
            n = np.c_[-d[:, 1], d[:, 0]] / np.maximum(1e-6, np.linalg.norm(d, axis=1))[:, None]
            r = np.r_[((obs[:, 0] - a) * n).sum(axis=1), ((obs[:, 1] - a) * n).sum(axis=1)] / self.tol
            if mft is not None and len(mft):
                r = np.r_[r, (tf(hm, mft) - mpx).ravel() / (.004 * self.w)]
            return r
        o = least_squares(res, np.zeros(8), bounds=(-bound, bound), loss='soft_l1', f_scale=1.5)
        r = np.abs(res(o.x))[:2 * len(seg)] * self.tol
        return hmap(o.x), dict(lines=int(len(seg)), median_px=float(np.median(r)) if len(r) else None,
                               p90_px=float(np.percentile(r, 90)) if len(r) else None, delta=o.x.round(5).tolist())

    # ---- rigid row fit ----------------------------------------------------
    def row_score(self, hm, prims):
        pts, _ = sample(prims, 1.)
        on, n = self.on_paint(hm, pts)
        cov, npaint = self.coverage(hm, prims)
        return dict(on_paint=round(on, 3), coverage=round(cov, 3), visible=n, paint_px=npaint,
                    score=round(on + .5 * cov if n >= 20 else -1., 4))

    def fit_row(self, hg, prims, centre, axis, pitch, anchors=None, scale_limit=.10, anchor_px=8.):
        """One rigid group: rotate/scale/shift about `centre` (ft). `hg` maps feet to photo px.

        Returns the row's 3x3 delta (applied before hg) and a report. A refine is rejected when it
        pushes one of the row's own anchors more than `anchor_px` further from its photo position, or the scale leaves the photo-wide
        fit by more than `scale_limit`.
        """
        pts, _ = sample(prims, 1.)
        def delta(x):
            c, s = np.cos(x[0]) * (1 + x[1]), np.sin(x[0]) * (1 + x[1])
            return np.array([[c, -s, centre[0] - c * centre[0] + s * centre[1] + x[2]],
                             [s, c, centre[1] - s * centre[0] - c * centre[1] + x[3]], [0, 0, 1.]])
        base = self.row_score(hg, prims)
        if base['visible'] < 20:
            return np.eye(3), dict(base, refined=False, reason='too little visible pavement to fit')
        has_anchor = anchors is not None and len(anchors[0]) > 0
        def res(x):
            hm = hg @ delta(x)
            q = tf(hm, pts); v = self.visible(q)
            d = np.full(len(q), self.cap); d[v] = self.dist(q[v])
            r = d / self.cap
            if has_anchor:   # the row's own anchors hold it in place along its stall lines
                e = (tf(hm, anchors[0]) - anchors[1]).ravel() / anchor_px
                r = np.r_[r, e * np.sqrt(len(r) / max(1, len(e))) * .5]
            return r
        lim = [np.radians(3), scale_limit]
        best = None
        # discrete starts along the row: the lattice repeats, so paint alone cannot pick the phase
        starts = [(k, axis * k * pitch) for k in (0, -.5, .5, -1, 1)]
        if has_anchor:
            # the row's own anchors say where it should sit: start there too
            want = tf(np.linalg.inv(hg), anchors[1]) - anchors[0]
            want = want[np.isfinite(want).all(axis=1)]
            if len(want) and np.linalg.norm(np.median(want, axis=0)) < 4 * pitch:
                starts.append(('anchors', np.median(want, axis=0)))
        for k, vec in starts:
            x0 = np.r_[0, 0, vec]
            o = least_squares(res, x0, bounds=(np.r_[-lim[0], -lim[1], x0[2:] - .45 * pitch], np.r_[lim[0], lim[1], x0[2:] + .45 * pitch]),
                              loss='soft_l1', f_scale=.3, diff_step=[1e-3, 1e-3, 2e-2, 2e-2], x_scale=[.01, .01, 1, 1], max_nfev=60)
            d = delta(o.x)
            moved = [dict(p, pts=tf(d, p['pts'])) for p in prims]
            sc = self.row_score(hg, moved)
            sc['shift_stalls'] = k; sc['x'] = o.x.round(4).tolist()
            if anchors is not None and len(anchors[0]):
                before = np.linalg.norm(tf(hg, anchors[0]) - anchors[1], axis=1)
                after = np.linalg.norm(tf(hg @ d, anchors[0]) - anchors[1], axis=1)
                sc['anchor_move_px'] = float((after - before).max())
            # prefer the unshifted start unless a shifted one is clearly better
            sc['rank'] = sc['score'] - (.03 * abs(k) if k != 'anchors' else 0.)
            if best is None or sc['rank'] > best[1]['rank']: best = (d, sc)
        d, sc = best
        if sc['score'] <= base['score'] + .01:
            return np.eye(3), dict(base, refined=False, reason='no better than the photo-wide fit')
        if sc.get('anchor_move_px', 0) > anchor_px:
            return np.eye(3), dict(base, refined=False, reason=f"refine would push an anchor {sc['anchor_move_px']:.1f} px off its photo position")
        return d, dict(sc, refined=True, before=base)
