"""Fable round-2 photo-space placement, ported from the verified private prototype.

Registration and I/O are handled by the CLI. The per-run model owns the camera,
layout and zone associations; the scoring and local searches follow Fable.
"""
import cv2 as cv
import numpy as np
from scipy.optimize import minimize

FT = 0.3048
RES = 0.2
KW = dict(stall=1.0, divider=3.0, hatch=3.0)
KER = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * int(3 / RES) + 1,) * 2)



def unit(deg): return np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])


def cam_R(dep_deg, roll_deg):
    d, r = np.radians(dep_deg), np.radians(roll_deg)
    Rp = np.array([[0, -1, 0], [-np.sin(d), 0, -np.cos(d)], [np.cos(d), 0, -np.sin(d)]]); Rr = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Rr @ Rp


def rigid(theta, tx, ty, s=1.0):
    c, d = s * np.cos(np.radians(theta)), s * np.sin(np.radians(theta)); return np.array([[c, -d, tx], [d, c, ty], [0, 0, 1.0]])


def fit_similarity(A, B):
    """Least-squares similarity B ~ S(A); returns (3x3, rms)."""
    ca, cb = A.mean(0), B.mean(0); A0, B0 = A - ca, B - cb; U, sg, Vt = np.linalg.svd(B0.T @ A0); D = np.diag([1, np.sign(np.linalg.det(U @ Vt))]); R = U @ D @ Vt
    s = (sg * np.diag(D)).sum() / (A0 ** 2).sum(); t = cb - s * R @ ca; M = np.eye(3); M[:2, :2] = s * R; M[:2, 2] = t
    return M, float(np.sqrt((((A @ M[:2, :2].T + t) - B) ** 2).sum(1).mean()))


def bil(img, q):
    x, y = q[:, 0], q[:, 1]; x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); fx, fy = x - x0, y - y0; H_, W_ = img.shape
    ok = (x0 >= 0) & (x0 < W_ - 1) & (y0 >= 0) & (y0 < H_ - 1); x0 = np.clip(x0, 0, W_ - 2); y0 = np.clip(y0, 0, H_ - 2)
    return np.where(ok, img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy, 0.0)


def sample(segs, step=0.5):
    P, W = [], []
    for a, b, kind, _ in segs:
        n = max(int(np.hypot(*(b - a)) / step), 1) + 1; P.append(a + np.linspace(0, 1, n)[:, None] * (b - a)); W.append(np.full(n, KW[kind]))
    return np.concatenate(P), np.concatenate(W)


def trend(idx, off):
    idx, off = np.asarray(idx, float), np.asarray(off, float)
    if len(idx) >= 4:
        i, j = np.triu_indices(len(idx), 1); ok = idx[j] != idx[i]; b = float(np.median((off[j] - off[i])[ok] / (idx[j] - idx[i])[ok])); a = float(np.median(off - b * idx)); return a, b
    if len(idx) >= 2: return float(np.median(off)), 0.0
    return None


def move(poly, dx, dy, dphi): c = poly.mean(0); return (poly - c) @ rigid(dphi, 0, 0)[:2, :2].T + c + (dx, dy)


def raster(poly, lo, shape, line=False):
    m = np.zeros(shape, np.uint8); p = np.round((poly - lo) / RES).astype(np.int32)
    if line: cv.polylines(m, [p], True, 1, 3)
    else: cv.fillPoly(m, [p], 1)
    return m


def zone_score(poly, R, V, D, lo):
    # The polygon, its edge stroke and its dilated ring have finite support.
    # Integrate the same masks only over that support (zeros elsewhere).
    coords = np.round((poly-lo)/RES).astype(np.int64)
    x0,y0 = np.clip(coords.min(0)-KER.shape[0]//2-1, 0, R.shape[::-1]); x1,y1 = np.clip(coords.max(0)+KER.shape[0]//2+2, 0, R.shape[::-1])
    if x1<=x0 or y1<=y0: return -1.0, 0., 0., 0.
    p=(coords-[x0,y0]).astype('int32'); M=np.zeros((y1-y0,x1-x0),'uint8'); E=np.zeros_like(M)
    cv.fillPoly(M,[p],1); cv.polylines(E,[p],True,1,3)
    ring=cv.dilate(M,KER)-M
    sl=np.s_[y0:y1,x0:x1]; R,V,D=R[sl],V[sl],D[sl]
    iv = (M * V).sum(); rv = (ring * V).sum(); ev = (E * V).sum(); vis = iv / max(M.sum(), 1)
    if vis < 0.35 or rv < 50 or ev < 20: return -1.0, vis, 0, 0
    inside = (D * M * V).sum() / iv; outside = (D * ring * V).sum() / rv; edge = (R * E * V).sum() / ev; return float(inside - outside + 0.5 * edge), float(vis), float(inside - outside), float(edge)


def fit_stripes(poly, R, V, lo, ang0=None):
    """Direction, spacing and phase of the stripes inside the outline, read from the paint itself over the full circle.
    Directions along the outline's own edges are skipped so the outline paint cannot pose as stripes."""
    k = 2 * int(0.6 / RES) + 1; M = raster(poly, lo, R.shape).astype(bool) & (V > 0.5) & (cv.erode(raster(poly, lo, R.shape), np.ones((k, k), np.uint8)) > 0)
    if M.sum() < 200: return None
    e = np.roll(poly, -1, axis=0) - poly; edges = [np.degrees(np.arctan2(d[1], d[0])) % 180 for d in e if np.hypot(*d) >= 3.0]
    yy, xx = np.nonzero(M); P = np.c_[xx, yy] * RES + lo; w = R[yy, xx] - R[yy, xx].mean(); best = (0, None)
    for ang in np.arange(0, 180, 1.0):
        if any(min(abs(ang - a), 180 - abs(ang - a)) < 10 for a in edges): continue
        nrm = unit(ang + 90); p = P @ nrm; span = p.max() - p.min()
        for T in np.arange(2.0, 6.01, 0.1):
            if span < 2.5 * T: continue
            c = (w * np.exp(-2j * np.pi * p / T)).sum() / (np.abs(w).sum() + 1e-6)
            if abs(c) > best[0]: best = (abs(c), (float(ang), float(T), float(np.angle(c) / (2 * np.pi) * T)))
    return None if best[1] is None else dict(strength=float(best[0]), angle=best[1][0], spacing=best[1][1], phase=best[1][2])


def stripe_segments(poly, st):
    """Stripe centre lines clipped to the outline (ground feet)."""
    d, nrm = unit(st['angle']), unit(st['angle'] + 90); p = poly @ nrm; out = []; c = poly.astype(np.float32)
    k0, k1 = int(np.ceil((p.min() - st['phase']) / st['spacing'])), int(np.floor((p.max() - st['phase']) / st['spacing'])); t = np.arange((poly @ d).min() - 1, (poly @ d).max() + 1, 0.1)
    for k in range(k0, k1 + 1):
        pts = (st['phase'] + k * st['spacing']) * nrm[None] + t[:, None] * d[None]; ins = np.array([cv.pointPolygonTest(c, (float(a), float(b)), False) >= 0 for a, b in pts])
        if ins.sum() >= 5: i = np.nonzero(ins)[0]; out.append((pts[i[0]], pts[i[-1]]))
    return out


def statuses(R, H):
    pl = {}; zok = {}
    for rid, r in R['rows'].items(): pl[r['pair']] = pl.get(r['pair'], 0) + r['measured']
    for zid, h in H.items(): zok[h['pair']] = zok.get(h['pair'], False) or (h['ok'] and np.hypot(h['move'][0], h['move'][1]) <= 2.0)
    st = {rid: 'green' if r['own'] and R['pairs'][r['pair']]['anchored'] else 'blue' if R['pairs'][r['pair']]['anchored'] and (pl[r['pair']] >= 3 or zok.get(r['pair'], False)) else 'red' for rid, r in R['rows'].items()}
    ps = {g: ('green' if any(st[k] == 'green' for k, r in R['rows'].items() if r['pair'] == g) else 'blue' if any(st[k] == 'blue' for k, r in R['rows'].items() if r['pair'] == g) else 'red') for g in R['pairs']}
    return st, ps


class Model:
    """Photo-space Fable solver with no property-specific input paths."""

    def __init__(self, camera, pattern, graph):
        self.cam = camera
        self.focal = float(camera['focal_px'])
        self.cx, self.cy = camera['principal_px']
        self.p2f = np.asarray(camera['photo_to_feet'], float)
        if self.p2f.shape != (3,3) or not np.isfinite(self.p2f).all() or np.linalg.matrix_rank(self.p2f) < 3:
            raise ValueError('Camera photo_to_feet must be a finite invertible 3×3 matrix')
        if not np.isfinite([self.focal, self.cx, self.cy, camera['height_m'], camera['pitch_deg'], camera['roll_deg']]).all() or min(self.focal, camera['height_m']) <= 0:
            raise ValueError('Camera requires finite physical parameters and positive focal length and height')
        self.pattern = pattern
        self.row_groups = {r['id']: r.get('pair', r['id'][:-2] if r['id'].endswith(('_n', '_s')) else r['id'])
                           for r in pattern['rows']}
        self.groups = sorted(set(self.row_groups.values()))
        self.zone_rows = {z['id']: z['row'] for z in graph['zones']}
        self.zones = {z['id']: z for z in graph['zones'] if z['type'] == 'striped_zone'}

    def group_of(self, row):
        return self.row_groups[row]

    def to_ft(self, px):
        h = np.c_[px, np.ones(len(px))] @ self.p2f.T
        return h[:, :2] / h[:, 2:3]


    def ground_to_px(self, G, dep, roll, h_ft, k1=0.0):
        G = np.asarray(G, float).reshape(-1, 2); P = np.c_[G, np.zeros(len(G))] - np.array([0, 0, h_ft]); pc = P @ cam_R(dep, roll).T
        z = np.maximum(pc[:, 2], 1e-6); xn, yn = pc[:, 0] / z, pc[:, 1] / z; f = 1 + k1 * (xn * xn + yn * yn)
        return np.c_[self.focal * xn * f + self.cx, self.focal * yn * f + self.cy], pc[:, 2] > 1.0

    def px_to_ground(self, px, dep, roll, h_ft):
        px = np.asarray(px, float).reshape(-1, 2); rays = np.c_[(px[:, 0] - self.cx) / self.focal, (px[:, 1] - self.cy) / self.focal, np.ones(len(px))] @ cam_R(dep, roll)   # world dirs
        t = -h_ft / rays[:, 2]; return np.c_[t * rays[:, 0], t * rays[:, 1]]

    def segments(self, rows=None, keep=lambda kind, ident, mid: True):
        out = []
        for r in self.pattern['rows']:
            for a, b in r['lines_ft']:
                a, b = np.array(a), np.array(b)
                if keep('stall', r['id'], (a + b) / 2): out.append((a, b, 'stall', r['id']))
        for e in self.pattern.get('elements', []):
            P = np.array(e['feet'], float)
            if e['type'] == 'divider' and keep('divider', e['id'], P.mean(0)): out.append((P[0], P[-1], 'divider', e['id']))
            if e['type'] == 'hatch_outline' and keep('hatch', e['id'], P.mean(0)):
                for i in range(len(P)): out.append((P[i], P[(i + 1) % len(P)], 'hatch', e['id']))
        return out

    def project(self, x, P):
        """x = (theta, tx, ty, depression, roll, height_ft): overhead feet -> photo pixels."""
        G = np.asarray(P, float).reshape(-1, 2) @ rigid(x[0], 0, 0)[:2, :2].T + np.array([x[1], x[2]]); return self.ground_to_px(G, x[3], x[4], x[5])

    def score(self, x, P, W, maps, which='ridge_fine', parts=False):
        q, front = self.project(x, P); r = bil(maps[which], q) * front; v = bil(maps['vis'], q) * front; b = bil(maps['bad'], q) * front
        tot = W.sum(); cover = (W * v).sum() / tot; hit = (W * r).sum() / max((W * v).sum(), 1e-6); bad = (W * b).sum() / tot
        s = hit * min(1, cover / 0.4) - 2.0 * bad
        return (s, hit, cover, bad) if parts else s

    def refine(self, x0, P, W, maps, free=(0, 1, 2, 3, 4, 5), stages=('ridge_coarse', 'ridge_fine'), scale=(0.4, 1.5, 1.5, 0.3, 0.2, 2.0)):
        x = np.array(x0, float); free = list(free)
        for which in stages:
            def f(z):
                y = x.copy(); y[free] = z; return -self.score(y, P, W, maps, which)
            z0 = x[free]; simplex = z0 + np.vstack([np.zeros(len(free)), np.diag(np.array(scale)[free])])
            r = minimize(f, z0, method='Nelder-Mead', options=dict(xatol=0.005, fatol=1e-6, maxiter=4000, initial_simplex=simplex)); x[free] = r.x
        return x

    def start_from_bird(self, reg, lot):
        """Turn the bird's-eye registration (in RE-040's ground frame) into this model's parameters."""
        yy, xx = np.nonzero(lot[::16, ::16])
        px = np.c_[xx, yy][::max(1, len(xx)//150)] * 16
        if len(px) < 3:
            yy, xx = np.nonzero(lot)
            px = np.c_[xx, yy][::max(1, len(xx)//150)]
        dep, roll, h = -self.cam['pitch_deg'], self.cam['roll_deg'], self.cam['height_m'] / FT
        M, _ = fit_similarity(self.px_to_ground(px, dep, roll, h), self.to_ft(px))                       # my ground -> their ground
        S = rigid(reg['theta'], reg['tx'], reg['ty'], reg['scale']); T = np.linalg.inv(M) @ S      # overhead -> my ground (scale s0)
        s0 = np.hypot(T[0, 0], T[1, 0]); th = np.degrees(np.arctan2(T[1, 0], T[0, 0]))
        return np.array([th, T[0, 2] / s0, T[1, 2] / s0, dep, roll, h / s0])

    def group_segments(self, g):
        segs = [s for s in self.segments() if (s[2] == 'stall' and self.group_of(s[3]) == g) or (s[2] != 'stall' and self.zone_rows.get(s[3]) and self.group_of(self.zone_rows[s[3]]) == g)]
        return segs

    def to_ground(self, x, P): return np.asarray(P, float).reshape(-1, 2) @ rigid(x[0], 0, 0)[:2, :2].T + np.array([x[1], x[2]])


    def moved_ground(self, x, fit, P):
        G = self.to_ground(x, P); c = np.array(fit['center']); u, n = np.array(fit['u']), np.array(fit['n'])
        return (G - c) @ rigid(fit['dphi'], 0, 0)[:2, :2].T + c + fit['da'] * u + fit['dl'] * n

    def data(self):
        D = {}
        for g in self.groups: P, W = sample(self.group_segments(g), 0.5); D[g] = (P, W)
        return D

    def proj(self, x, P, z=0.0):
        G = self.to_ground(x, P); Pw = np.c_[G, np.full(len(G), z) - x[5]]; pc = Pw @ cam_R(x[3], x[4]).T; zc = np.maximum(pc[:, 2], 1e-6)
        return np.c_[self.focal * pc[:, 0] / zc + self.cx, self.focal * pc[:, 1] / zc + self.cy], pc[:, 2] > 1.0, G

    def parts(self, x, P, W, z, maps, which):
        q, front, G = self.proj(x, P, z); r = bil(maps[which], q) * front; v = bil(maps['vis'], q) * front; bd = bil(maps['bad'], q) * front
        return (W * r * v).sum(), (W * v).sum(), (W * bd).sum(), W.sum()

    def total(self, x, Z, D, maps, which='ridge_fine'):
        a = np.sum([self.parts(x, *D[g], Z[g], maps, which) for g in self.groups], axis=0); hit = a[0] / max(a[1], 1e-6); return hit * min(1.0, a[1] / (0.4 * a[3])) - 2.0 * a[2] / a[3]

    def fit_heights(self, x, Z, D, maps, max_shift=4.5):
        out = {}
        for g in self.groups:
            P, W = D[g]; dist = np.hypot(*self.to_ground(x, P).mean(0)); lim = max_shift * x[5] / dist if dist else 0.; zs = np.arange(-lim, lim + 1e-6, 0.05); best = (-1, 0.0)
            for z in zs:
                a = self.parts(x, P, W, z, maps, 'ridge_fine'); s = a[0] / max(a[1], 1e-6) * min(1.0, a[1] / (0.25 * a[3])) - 2.0 * a[2] / a[3]
                if s > best[0]: best = (s, float(z))
            a = self.parts(x, P, W, 0.0, maps, 'ridge_fine'); out[g] = best[1] if a[1] * 0.5 >= 150 else None     # too little visible paint -> no height of its own
        known = [g for g in self.groups if out[g] is not None]; C = {g: self.to_ground(x, D[g][0]).mean(0) for g in self.groups}
        if not known: return dict.fromkeys(self.groups, 0.0), known
        for g in self.groups:
            if out[g] is None: w = np.array([1 / (np.hypot(*(C[g] - C[k])) + 30) ** 2 for k in known]); out[g] = float((w * [out[k] for k in known]).sum() / w.sum())
        return out, known

    def solve(self, x0, D, maps, rounds=4, verbose=True):
        return list(self.relief_rounds(x0, D, maps, rounds, verbose))[-1]

    def relief_rounds(self, x0, D, maps, rounds=4, verbose=True):
        x = np.array(x0, float); Z = {g: 0.0 for g in self.groups}; sc = np.array((0.4, 1.5, 1.5, 0.3, 0.2, 2.0))
        for k in range(rounds):
            Z, known = self.fit_heights(x, Z, D, maps); m = (float(np.mean([Z[g] for g in known])) if known else 0.0); Z = {g: Z[g] - m for g in self.groups}; x[5] -= m      # heights are relative: their mean goes into the camera height
            for which in ('ridge_coarse', 'ridge_fine'):
                r = minimize(lambda p: -self.total(p, Z, D, maps, which), x, method='Nelder-Mead', options=dict(xatol=0.01, fatol=1e-6, maxiter=600, initial_simplex=np.vstack([x, x + np.diag(sc * (0.5 if which == 'ridge_fine' else 1.0))]))); x = r.x
            if verbose: print(f"   round {k + 1}: score {self.total(x, Z, D, maps):.3f}  heading {x[0]:+.2f} pitch -{x[3]:.2f} roll {x[4]:+.2f} height {x[5] * FT:.2f} m  camera on trace {(-(rigid(x[0], 0, 0)[:2, :2].T @ x[1:3])).round(1)}  heights ft " + ' '.join(f"{Z[g]:+.1f}" for g in self.groups))
            Zf, known = self.fit_heights(x, Z, D, maps)
            yield x.copy(), Zf, known

    def paint_offset(self, x, A, B, maps, reach=2.0, step=0.05, t0=0.08, t1=0.92, min_vis=0.3, min_peak=0.10):
        """A, B: ground feet (already registered). Returns (offset ft or None, peak, visible share)."""
        A, B = np.asarray(A, float), np.asarray(B, float); d = B - A; L = np.hypot(*d); u = d / L; n = np.array([-u[1], u[0]])
        t = np.linspace(t0, t1, max(int(L * (t1 - t0) / 0.3), 4)); offs = np.arange(-reach, reach + 1e-6, step)
        pts = A[None, None] + t[None, :, None] * d[None, None] + offs[:, None, None] * n[None, None]
        q, front = self.ground_to_px(pts.reshape(-1, 2), x[3], x[4], x[5]); r = (bil(maps['ridge'], q) * front).reshape(len(offs), len(t)); v = (bil(maps['vis'], q) * front).reshape(len(offs), len(t))
        vis = float(v[len(offs) // 2].mean())
        if vis < min_vis: return None, 0.0, vis
        w = v > 0.5; prof = (r * w).sum(1) / np.maximum(w.sum(1), 1); prof = np.convolve(prof, np.ones(5) / 5, mode='same'); k = int(prof.argmax()); pk = float(prof[k] - np.median(prof))
        if pk < min_peak or k < 3 or k > len(offs) - 4: return None, pk, vis
        return float(offs[k]), pk, vis

    def half_row(self, x, fit, r, maps):
        G = [self.moved_ground(x, fit, np.array([a, b], float)) for a, b in r['lines_ft']]
        m = [self.paint_offset(x, g[0], g[1], maps) for g in G]; idx = [i for i, v in enumerate(m) if v[0] is not None]; off = [m[i][0] for i in idx]
        tr = trend(idx, off); res, loo = [], []
        if tr:
            res = [o - (tr[0] + tr[1] * i) for i, o in zip(idx, off)]
            for k in range(len(idx)):
                t2 = trend(idx[:k] + idx[k + 1:], off[:k] + off[k + 1:])
                if t2: loo.append(off[k] - (t2[0] + t2[1] * idx[k]))
        # can the row be extended from one end? fit on the nearer half of the measured lines, predict the rest
        ext = []
        if len(idx) >= 6:
            h = len(idx) // 2; t3 = trend(idx[:h], off[:h]); ext = [off[k] - (t3[0] + t3[1] * idx[k]) for k in range(h, len(idx))]
        # turn of the stall lines: paint offset of the outer half minus the inner half
        tw = []
        for g, v in zip(G, m):
            if v[0] is None: continue
            a_ = self.paint_offset(x, g[0], g[1], maps, t0=0.08, t1=0.5)[0]; b_ = self.paint_offset(x, g[0], g[1], maps, t0=0.5, t1=0.92)[0]
            if a_ is not None and b_ is not None: tw.append(np.degrees(np.arctan2(b_ - a_, 0.42 * np.hypot(*(g[1] - g[0])))))
        return dict(id=r['id'], n=len(G), ground=[g.tolist() for g in G], measured=idx, offsets=off, vis=[v[2] for v in m], trend=tr, resid=res, loo=loo, ext=ext, twist=float(np.median(tw)) if tw else None)

    def g2p(self, xg, G): return self.ground_to_px(np.asarray(G, float).reshape(-1, 2), xg[3], xg[4], xg[5])[0]


    def ends(self, xg, A, B, maps, pad=5.0, ds=0.2):
        """Where does the paint of this line start and stop? Returns (rail shift, far shift) in ft along the line, None if hidden."""
        A, B = np.asarray(A, float), np.asarray(B, float); d = B - A; L = np.hypot(*d); u = d / L; n = np.array([-u[1], u[0]]); s = np.arange(-pad, L + pad + 1e-6, ds)
        pts = A[None, None] + s[None, :, None] * u[None, None] + np.array([-0.3, 0.0, 0.3])[:, None, None] * n[None, None]; q = self.g2p(xg, pts.reshape(-1, 2))
        r = bil(maps['ridge'], q).reshape(3, -1).max(0); v = bil(maps['vis'], q).reshape(3, -1).min(0) > 0.5; mid = (s > 0.2 * L) & (s < 0.8 * L) & v
        if mid.sum() < 8: return None, None
        thr = max(0.5 * np.median(r[mid]), 0.08); paint = r > thr; run = int(round(1.0 / ds)); out = []
        for sign, s0 in ((-1, 0.3 * L), (1, 0.7 * L)):
            k = int(np.argmin(np.abs(s - s0))); found = None
            while 0 <= k + sign * run < len(s) and k >= 0:
                w = slice(k, k + run) if sign > 0 else slice(k - run + 1, k + 1)
                if not v[w].all(): break                      # hidden by a car before the paint stops: no reading
                if not paint[w].any(): found = s[k]; break
                k += sign
            out.append(None if found is None else float(found - (0.0 if sign < 0 else L)))
        return out[0], out[1]

    def run(self, x, Z, maps, fits, *, pair_min_ft=150.0, max_turn=10.0, end_guard=False, force=()):
        out = dict(rows={}, pairs={}, elements=[])
        for g in self.groups:
            xg = x.copy(); xg[5] -= Z[g]; f = fits[g]; anchored = g in force or (f['evidence_ft'] >= pair_min_ft and abs(f['dphi']) <= max_turn)
            if not anchored: f = dict(f, da=0.0, dl=0.0, dphi=0.0)
            rows = [r for r in self.pattern['rows'] if self.group_of(r['id']) == g]
            for r in rows:
                h = self.half_row(xg, f, r, maps); G = np.array(h['ground']); tr = h['trend']; idx = h['measured']; mad = float(np.median(np.abs(h['resid']))) if h['resid'] else None
                own = len(idx) >= 3 and mad is not None and mad <= 0.5; lines = []
                for i, (A, B) in enumerate(G):
                    d = B - A; n = np.array([-d[1], d[0]]) / np.hypot(*d); o, src = 0.0, 'pair'
                    if own:
                        o, src = tr[0] + tr[1] * i, 'trend'
                        if i in idx and abs(h['offsets'][idx.index(i)] - o) <= 0.6: o, src = h['offsets'][idx.index(i)], 'paint'
                    if own and end_guard and not idx[0] <= i <= idx[-1]: o, src = 0.0, 'end'
                    lines.append([A + o * n, B + o * n, src])
                er = [self.ends(xg, a, b, maps) for a, b, s in lines if s == 'paint']; e0 = [e[0] for e in er if e[0] is not None]; e1 = [e[1] for e in er if e[1] is not None]
                s0 = float(np.clip(np.median(e0), -4, 4)) if len(e0) >= 3 and np.median(np.abs(np.array(e0) - np.median(e0))) <= 1.0 else 0.0; s1 = float(np.clip(np.median(e1), -4, 4)) if len(e1) >= 3 and np.median(np.abs(np.array(e1) - np.median(e1))) <= 1.0 else 0.0
                fin = []
                for a, b, s in lines: u = (b - a) / np.hypot(*(b - a)); fin.append((a, b, s) if s == 'end' else (a + s0 * u, b + s1 * u, s))
                out['rows'][r['id']] = dict(pair=g, n=len(fin), measured=len(idx), indices=idx, offsets=h['offsets'], visibility=h['vis'], ground=[[a.tolist(), b.tolist()] for a,b,_ in fin], scatter=mad, loo=h['loo'], own=own, rail_shift=s0, far_shift=s1, ends_read=(len(e0), len(e1)), src=[s for a, b, s in fin],
                                            px=[np.r_[self.g2p(xg, a)[0], self.g2p(xg, b)[0]].tolist() for a, b, s in fin], ft_per_px=[float(1.0 / np.hypot(*(self.g2p(xg, a + np.array([-(b - a)[1], (b - a)[0]]) / np.hypot(*(b - a)))[0] - self.g2p(xg, a)[0]))) for a, b, s in fin])
            out['pairs'][g] = dict(fit=f, anchored=bool(anchored), evidence_ft=f['evidence_ft'], move=(f['da'], f['dl'], f['dphi']), height_ft=Z[g])
            for a, b, kind, ident in self.group_segments(g):
                if kind == 'stall': continue
                Gm = self.moved_ground(xg, f, np.array([a, b], float)); t = np.linspace(0, 1, 9)[:, None]; out['elements'].append(dict(id=ident, kind=kind, pair=g, px=self.g2p(xg, Gm[0] * (1 - t) + Gm[1] * t).tolist()))
        return out

    def patch(self, xg, poly, maps, pad=14.0):
        poly = np.asarray(poly, float)
        lo, hi = poly.min(0) - pad, poly.max(0) + pad; xs = np.arange(lo[0], hi[0], RES); ys = np.arange(lo[1], hi[1], RES); X, Y = np.meshgrid(xs, ys); q = self.g2p(xg, np.c_[X.ravel(), Y.ravel()])
        R = bil(maps['ridge'], q).reshape(X.shape).astype(np.float32); V = (bil(maps['vis'], q).reshape(X.shape) > 0.5).astype(np.float32); s = 1.0 / RES
        D = cv.GaussianBlur(R * V, (0, 0), s) / np.maximum(cv.GaussianBlur(V, (0, 0), s), 0.2); return R, V, D, lo

    def fit_zone(self, xg, poly0, maps, reach=6.0):
        R, V, D, lo = self.patch(xg, poly0, maps, pad=reach + 8.0); s0 = zone_score(poly0, R, V, D, lo); grid = {}
        for dphi in (-6, -3, 0, 3, 6):
            for dx in np.arange(-reach, reach + 1e-6, 0.5):
                for dy in np.arange(-reach, reach + 1e-6, 0.5): grid[(dx, dy, dphi)] = zone_score(move(poly0, dx, dy, dphi), R, V, D, lo)[0]
        k = max(grid, key=grid.get)
        r = minimize(lambda z: -zone_score(move(poly0, *z), R, V, D, lo)[0], k, method='Nelder-Mead', options=dict(xatol=0.03, fatol=1e-5, initial_simplex=np.array(k, float) + np.vstack([np.zeros(3), np.diag([0.3, 0.3, 1.0])])))
        best = r.x if -r.fun >= grid[k] else np.array(k, float); s1 = zone_score(move(poly0, *best), R, V, D, lo)
        alt = max(v for (dx, dy, dp), v in grid.items() if np.hypot(dx - k[0], dy - k[1]) >= 3.0)
        return dict(move=[float(v) for v in best], score=s1[0], vis=s1[1], contrast=s1[2], edge=s1[3], score0=s0[0], margin=float(1 - alt / max(s1[0], 1e-6)), patch=(R, V, lo))

    def fit_pair(self, xg, g, maps, da_max=4.5, dl_max=12.0, lam=0.5):
        """Double row and its striped zones fitted as one rigid piece: stall-line and divider paint plus zone paint density."""
        segs = self.group_segments(g); P, W = sample(segs, 0.4); G = self.to_ground(xg, P); c = G.mean(0); rows = [r for r in self.pattern['rows'] if self.group_of(r['id']) == g]
        a, b = self.to_ground(xg, [rows[0]['start_ft'], rows[0]['end_ft']]); u = (b - a) / np.hypot(*(b - a)); n = np.array([-u[1], u[0]])
        zs = [self.to_ground(xg, self.open_ring(q['settings']['outline_ft'])) for q in self.zones.values() if self.group_of(q['row']) == g]; pt = [self.patch(xg, z, maps, pad=dl_max + 10.0) for z in zs]
        def T(Q, da, dl, dphi): return (Q - c) @ rigid(dphi, 0, 0)[:2, :2].T + c + da * u + dl * n
        def lines(da, dl, dphi):
            q, front = self.ground_to_px(T(G, da, dl, dphi), xg[3], xg[4], xg[5]); r = bil(maps['ridge_fine'], q) * front; v = bil(maps['vis'], q) * front; bd = bil(maps['bad'], q) * front; ev = (W * v).sum()
            return (W * r * v).sum() / max(ev, 1e-6) * min(1.0, ev / (0.25 * W.sum() + 1e-6)) - 2.0 * (W * bd).sum() / W.sum(), ev * 0.4
        def zones(da, dl, dphi):
            s = [zone_score(T(z, da, dl, dphi), R, V, D, lo)[0] for z, (R, V, D, lo) in zip(zs, pt)]; s = [v for v in s if v > -1]; return float(np.mean(s)) if s else 0.0
        J = lambda da, dl, dphi: lines(da, dl, dphi)[0] + lam * zones(da, dl, dphi)
        das = np.arange(-da_max, da_max + 1e-6, 0.5); dls = np.arange(-dl_max, dl_max + 1e-6, 1.0); phis = np.arange(-9, 9.01, 3.0); grid = np.array([[[J(da, dl, ph) for dl in dls] for da in das] for ph in phis])
        k = np.unravel_index(grid.argmax(), grid.shape); z0 = np.array([das[k[1]], dls[k[2]], phis[k[0]]])
        r = minimize(lambda z: -J(*z), z0, method='Nelder-Mead', options=dict(xatol=0.02, fatol=1e-6, initial_simplex=z0 + np.vstack([np.zeros(3), np.diag([0.3, 0.5, 1.0])]))); da, dl, dphi = r.x if -r.fun >= grid.max() else z0
        far = (np.abs(das - z0[0])[None, :, None] >= 2.5) | (np.abs(dls - z0[1])[None, None, :] >= 4.0) | (np.zeros((len(phis), 1, 1)) > 1); alt = float(grid[np.broadcast_to(far, grid.shape)].max())
        return dict(group=g, da=float(da), dl=float(dl), dphi=float(dphi), score=float(J(da, dl, dphi)), line_score=float(lines(da, dl, dphi)[0]), zone_score=float(zones(da, dl, dphi)), evidence_ft=float(lines(da, dl, dphi)[1]),
                    score0=float(J(0, 0, 0)), margin=float(1 - alt / max(J(da, dl, dphi), 1e-6)), center=c.tolist(), u=u.tolist(), n=n.tolist(), n_zones=len(zs))

    def run_zones(self, x, Z, maps, pair_fits):
        out = {}
        for zid, q in self.zones.items():
            g = self.group_of(q['row']); xg = x.copy(); xg[5] -= Z[g]; poly0 = self.moved_ground(xg, pair_fits[g], self.open_ring(q['settings']['outline_ft'])); f = self.fit_zone(xg, poly0, maps, reach=3.0); R, V, lo = f.pop('patch')
            ok = f['score'] > 0 and f['vis'] >= 0.4 and f['contrast'] >= 0.04 and f['edge'] >= 0.3 and f['margin'] >= 0.05 and max(abs(f['move'][0]), abs(f['move'][1])) < 2.9 and abs(f['move'][2]) <= 6.5
            poly = move(poly0, *f['move']) if ok else poly0; ang0 = q['settings']['stripe_angle_deg'] + x[0] + pair_fits[g]['dphi'] + (f['move'][2] if ok else 0)
            st = fit_stripes(poly, R, V, lo, ang0) if ok else None; good = st is not None and st['strength'] >= 0.25
            out[zid] = dict(f, pair=g, row=q['row'], ok=bool(ok), stripes=st, stripes_ok=bool(good), outline_px=self.g2p(xg, np.vstack([poly, poly[:1]])).tolist(),
                            stripes_px=[np.r_[self.g2p(xg, a)[0], self.g2p(xg, b)[0]].tolist() for a, b in stripe_segments(poly, st)] if good else [], outline_ft=poly.tolist())
        return out

    def fallback_stripes(self, x, Z, R, H, zid, spacing, rel):
        """No readable stripes: use the direction (relative to the row's stall lines) and spacing measured on this property's other zones."""
        h = H[zid]; g = h['pair']; xg = x.copy(); xg[5] -= Z[g]; poly = np.array(h['outline_ft']); ang = self.stall_angle(xg, R, h['row']) + rel; st = dict(angle=ang, spacing=spacing, phase=float((poly @ unit(ang + 90)).min() + spacing / 2))
        return [np.r_[self.g2p(xg, a)[0], self.g2p(xg, b)[0]].tolist() for a, b in stripe_segments(poly, st)]

    def stall_angle(self, xg, R, row):
        l0 = np.array(R['rows'][row]['px'][0]); ga, gb = self.px_to_ground(l0.reshape(2, 2), xg[3], xg[4], xg[5]); return float(np.degrees(np.arctan2(*(gb - ga)[::-1])) % 180)

    @staticmethod
    def open_ring(points):
        p = np.asarray(points, float)
        return p[:-1] if np.array_equal(p[0], p[-1]) else p
