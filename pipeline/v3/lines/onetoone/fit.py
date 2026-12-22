"""Scores and fits on stripe readings (``paint.Sheet.scan``). Every score is held out: a line fitted on alternate 2 ft blocks
(1 ft under 8 ft of length) is judged on the blocks it did not use, and the other way round."""
import numpy as np
import shapely
from shapely.geometry import LineString

from .paint import length, turn, unit

TOL_FT = 2/12


def blocks(x):
    return np.floor(x['t']/(1 if x['s']*len(x['t']) < 8 else 2)).astype(int) % 2


def on_paint(p, x, which=None, tol=TOL_FT):
    """(samples whose painted centre lies within ``tol`` of the line, samples judged)."""
    ok = x['seen'] if which is None else x['seen'] & which
    if not ok.any():
        return 0, 0
    d = shapely.distance(LineString(p), shapely.points(x['q'][ok]+x['v'][ok]*x['offset'][ok, None]))
    return int((d <= (tol if np.isscalar(tol) else tol[ok])).sum()), int(ok.sum())


def offset_and_turn(t, y, w, size):
    """Robust straight fit y = a + b (t - size/2): consensus start, then reweighting. The turn is used only where the
    samples span enough of the line."""
    if np.ptp(t) >= max(2.5, .35*size) and len(t) > 8:
        rng, best = np.random.default_rng(3), (-1, 0., 0.)
        for i, j in rng.integers(0, len(t), (150, 2)):
            if abs(t[i]-t[j]) < .3*np.ptp(t):
                continue
            b = (y[j]-y[i])/(t[j]-t[i])
            a = y[i]-b*(t[i]-size/2)
            c = (w*(np.abs(a+b*(t-size/2)-y) < .12)).sum()
            if c > best[0] and abs(b) < (.12 if size > 8 else .32):
                best = c, a, b
        f, x = np.column_stack([np.ones_like(t), t-size/2]), np.array(best[1:])
        for _ in range(12):
            r = f@x-y
            u = w/np.maximum(np.abs(r), .04)/(1+(r/.25)**2)
            x = np.linalg.solve((f*u[:, None]).T@f+np.diag([1e-6, 1e-4]), (f*u[:, None]).T@y)
        return float(x[0]), float(x[1])
    h = np.arange(y.min(), y.max()+.02, .02)
    k = h[int(np.argmax([(w*(np.abs(y-c) < .12)).sum() for c in h]))]
    near = np.abs(y-k) < .25
    return float(np.average(y[near], weights=w[near])), 0.


def fit_line(p, x, use=None):
    """Move a line onto its paint, using only the samples in ``use``. A straight line stays straight; a curve flexes."""
    p = np.asarray(p, float)
    m = x['seen'] if use is None else x['seen'] & use
    if m.sum()*x['s'] < .6:
        return p.copy()
    t, y, w = x['t'][m], x['offset'][m], np.clip(x['z'][m], 1, 8)
    if len(p) == 2:
        size = length(p)
        a, b = offset_and_turn(t, y, w, size)
        return p+turn(unit(p[1]-p[0]))*(a+b*np.array([-size/2, size/2])[:, None])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = np.unique(np.r_[d, np.arange(0, d[-1], 1.5)])
    p = np.array([np.interp(s, d, c) for c in p.T]).T
    n = turn(unit(np.diff(p, axis=0)))
    n = unit(np.vstack([n[:1], n[1:]+n[:-1], n[-1:]]))
    k = np.exp(-((t-s[:, None])/1.6)**2)*w
    return p+((k@y+.3*np.median(y))/(k.sum(1)+.3))[:, None]*n


def held_out(p, x, fit=fit_line, tol=TOL_FT):
    """Share of the visible paint within ``tol``, each half judged by the fit of the other half; None without paint."""
    f, hit, n = blocks(x), 0, 0
    for k in (0, 1):
        a, b = on_paint(fit(p, x, f == k), x, f != k, tol)
        hit, n = hit+a, n+b
    return hit/n if n else None


def ends_to_paint(p, x, reach_ft=1.7):
    """Move each end onto its painted end; further than ``reach_ft`` only inward, over open pavement without paint."""
    p, size = np.array(p, float), length(p)
    for i, e in zip((0, -1), x['ends']):
        if e is None:
            continue
        d = unit(p[i]-p[1 if i == 0 else -2])
        s = float((e-p[i])@d)
        if length(p)+s <= .5:
            continue
        out = x['t'] < -s if i == 0 else x['t'] > size+s
        bare = s < 0 and len(p) == 2 and out.any() and x['open'][out].mean() > .7 and x['seen'][out].mean() < .1
        if abs(s) < reach_ft or bare:
            p[i] = p[i]+d*s
    return p
