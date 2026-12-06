"""Fable paint evidence and full-circle similarity search in a lot-derived frame."""
import cv2 as cv
import numpy as np
from scipy.optimize import minimize

from .fable import rigid


def paint(photo, scale):
    lab = cv.cvtColor(photo, cv.COLOR_BGR2LAB)
    def ridge(ch):
        f = ch.astype(np.float32)
        return np.maximum(*(f - cv.medianBlur(ch, max(3, round(n * scale) | 1)) for n in (15, 41)))
    light = np.clip(ridge(lab[..., 0]), 0, 30) / 30
    yellow = np.clip(ridge(lab[..., 2]) - 2, 0, 12) / 12
    return light, np.maximum(light, yellow)


def maps(photo, lot, cars, keep, bad, extra):
    scale = photo.shape[1] / 5280
    n = 2 * max(1, round(6 * scale)) + 1
    vis = lot & ~(cv.dilate((cars | keep).astype('uint8'), cv.getStructuringElement(cv.MORPH_ELLIPSE, (n, n))) > 0)
    light, ridge = paint(photo, scale)
    light[~vis] = 0
    result = {}
    bad = (bad & ~lot & ~cars).astype('float32')
    for key in ('base', 'extra') if extra is not None else ('base',):
        if key == 'extra':
            _, additional = paint(extra, scale)
            ridge = np.maximum(ridge, additional)
        ridge[~vis] = 0
        result[key] = dict(ridge=ridge, vis=vis.astype('float32'), bad=bad,
                           ridge_fine=cv.GaussianBlur(ridge, (0, 0), 2.5 * scale),
                           ridge_coarse=cv.GaussianBlur(ridge, (0, 0), 7.0 * scale))
    return light, result


def frame(lot, p2f):
    contours = cv.findContours(lot.astype('uint8'), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        raise ValueError('Lot mask is empty')
    p = np.concatenate(contours)[:, 0]
    h = np.c_[p, np.ones(len(p))] @ p2f.T
    if h[:, 2].min() * h[:, 2].max() <= 0:
        raise ValueError('Lot mask crosses the locked camera horizon')
    f = 5.
    q = h[:, :2] / h[:, 2:] * [f, -f]
    lo = np.floor((q.min(axis=0) - 8 * f) / 5) * 5
    hi = np.ceil((q.max(axis=0) + 8 * f) / 5) * 5
    size = tuple((hi - lo).astype(int))
    if min(size) < 2 or max(size) > 10000 or np.prod(size) > 20_000_000:
        raise ValueError(f'Invalid metric-frame size: {size}')
    return f, lo, size


def register(model, light, maps, lot, cars):
    f, lo, size = frame(lot, model.p2f)
    m = np.array([[f, 0, -lo[0]], [0, -f, -lo[1]], [0, 0, 1]]) @ model.p2f
    def warp(a):
        return cv.warpPerspective(a.astype('float32', copy=False), m, size)
    _, labels, comps, _ = cv.connectedComponentsWithStats((warp(lot) > .5).astype('uint8'))
    if len(comps) < 2:
        raise ValueError('Lot does not project into metric frame')
    main = labels == (1 + comps[1:, 4].argmax())
    rid = (warp(light) * 255).astype('uint8').astype('float32') / 255 * main
    vis = (warp(maps['vis']) > .5) & main
    bad = (warp(maps['bad']) > .5) & ~main & ~(warp(cars) > .5)
    segments = model.segments()
    pts = np.array([[a, b] for a, b, *_ in segments]).reshape(-1, 2)
    if float(np.linalg.norm(np.ptp(pts, axis=0))) > 2000:
        raise ValueError('Pattern footprint exceeds 2000 ft; check input units')
    def sweep(angles, scales, ppf, seed=None):
        pad = int(np.ceil(np.linalg.norm(np.ptp(pts, axis=0)) * 1.09 * ppf * .45))
        def small(a, blur=False):
            a = cv.resize(a.astype('float32'), None, fx=ppf/f, fy=ppf/f, interpolation=cv.INTER_AREA)
            if blur:
                a = cv.GaussianBlur(a, (0, 0), .6 * ppf)
            return cv.copyMakeBorder(a, pad, pad, pad, pad, cv.BORDER_CONSTANT)
        r,v,b = small(rid,True),small(vis),small(bad)
        best = (-np.inf, None)
        for theta in angles:
            for s in scales:
                q = pts @ rigid(theta, 0, 0, s)[:2, :2].T * [ppf, -ppf]
                mn = q.min(axis=0) - 3
                q = q - mn
                tw, th = (q.max(axis=0) + 4).astype(int)
                if tw > r.shape[1] or th > r.shape[0]:
                    continue
                template = np.zeros((th, tw), 'float32')
                for a, c in np.round(q).astype(int).reshape(-1, 2, 2):
                    cv.line(template, tuple(a), tuple(c), 1., 1, cv.LINE_AA)
                l,t=0,0
                if seed is None:
                    rr,bb=r.shape[1],r.shape[0]
                else:
                    cx,cy = np.rint((seed[2:]*[1,-1] - lo/f)*ppf + mn + pad).astype(int)
                    rad = round(45*ppf)
                    l,t=max(0,cx-rad),max(0,cy-rad)
                    rr,bb=min(r.shape[1],cx+rad+tw),min(r.shape[0],cy+rad+th)
                    if rr-l<tw or bb-t<th:
                        continue
                n, d, wrong = (cv.matchTemplate(a[t:bb,l:rr], template, cv.TM_CCORR) for a in (r, v, b))
                tot = template.sum()
                score = n / np.maximum(d, 1e-3) * np.minimum(1., d / (.4 * tot)) - 2 * wrong / tot
                y, x = np.unravel_index(score.argmax(), score.shape)
                if score[y, x] > best[0]:
                    tx, ty = ((np.array([x+l, y+t]) - pad - mn) / ppf + lo / f) * [1, -1]
                    best = float(score[y, x]), np.array([theta, s, tx, ty])
        return best
    score, seed = sweep(np.arange(-180., 180., 10.), [0.92, 0.96, 1., 1.04, 1.08], .8)
    if seed is None or score <= 0:
        raise ValueError('No paint-supported whole-layout alignment')
    print('full-circle winner', score, seed, flush=True)
    coarse, x0 = sweep(seed[0] + np.arange(-10., 10.01, 1.), np.linspace(.92, 1.08, 9), 2., seed)
    if x0 is None:
        raise ValueError('Could not refine whole-layout alignment')
    coarse, x0 = sweep(x0[0] + np.arange(-1., 1.01, .5), np.unique(np.clip(x0[1]+np.arange(-.02,.021,.01),.92,1.08)), 2., x0)
    print('dense winner', coarse, x0, flush=True)
    rid = cv.GaussianBlur(rid, (0, 0), .6 * f)
    # Fable's dense refinement samples all vector types with equal weight.
    samples = np.concatenate([a + np.linspace(0, 1, max(int(np.linalg.norm(c-a)/.5), 1)+1)[:, None]*(c-a)
                              for a, c, *_ in segments])
    def objective(x):
        if not .92 <= x[1] <= 1.08:
            return 10.
        q = samples @ rigid(x[0], 0, 0, x[1])[:2, :2].T + x[2:]
        px, py = np.round(q * [f, -f] - lo).astype(int).T
        ok = (px >= 0) & (px < size[0]) & (py >= 0) & (py < size[1])
        px, py = px[ok], py[ok]
        seen = vis[py, px]
        n = seen.sum()
        return -(float(rid[py, px][seen].sum(dtype='float64')) / max(n, 1) * min(1., n / (.4 * len(samples)))
                 - 2. * bad[py, px].sum() / len(samples))
    best = min((minimize(objective, start, method='Nelder-Mead',
                         options=dict(xatol=.01, fatol=1e-5, maxiter=1500,
                                      initial_simplex=start + np.vstack([np.zeros(4), np.diag([.6, .008, 1.5, 1.5])])))
                for start in (x0, x0 + [.5,.005,.7,.7], x0 - [.5,.005,.7,.7])), key=lambda opt: opt.fun)
    return dict(zip(('theta', 'scale', 'tx', 'ty'), map(float, best.x))), float(-best.fun)
