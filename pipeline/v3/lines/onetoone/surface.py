"""Pavement height under the markings, from the paint an oblique photo shows.

A ground-to-photo homography assumes one flat plane. Real lots are graded, and from a low camera a few inches of height move
far paint by feet: a point ``h`` ft above the plane appears where the plane point ``h * distance / camera height`` further along
the line of sight would. So a true overhead trace is placed by one smooth height surface plus a small, slowly varying sideways
angle error of the camera model. Both are solved from the strokes and arrows the photo shows; the trace keeps its own shape.
"""
import cv2 as cv
import numpy as np

from .paint import length, turn, unit, visible

GRID_FT = 25.       # storm drains dip the pavement within a couple of stalls
SIDE_TERMS = 6


def camera_foot(ground_to_photo, focal_px, size):
    """(ground point below the camera, camera height), in ground feet, for a centred camera."""
    k = np.array([[focal_px, 0, size[0]/2], [0, focal_px, size[1]/2], [0, 0, 1.]])
    b = np.linalg.inv(k)@np.asarray(ground_to_photo, float)
    b = b/np.sqrt(np.linalg.norm(b[:, 0])*np.linalg.norm(b[:, 1]))
    r1, r2 = unit(b[:, 0]), unit(b[:, 1])
    u, _, vt = np.linalg.svd(np.stack([r1, r2, np.cross(r1, r2)], 1))
    c = -(u@vt).T@b[:, 2]
    return c[:2], float(abs(c[2]))


class Surface:
    """Bilinear height grid (ft) plus the sideways angle terms. ``push`` moves true ground feet to map ground feet."""

    def __init__(self, foot, height, points, heights=None, side=None, azimuth=None, frame=None):
        self.foot, self.height = np.asarray(foot, float), float(height)
        if frame is None:
            points = np.asarray(points, float)
            frame = [*(float(points[:, i].min()-GRID_FT) for i in (0, 1)),
                     *(int(np.ptp(points[:, i])/GRID_FT)+4 for i in (0, 1))]
        self.frame = list(frame)
        self.azimuth = float(np.arctan2(*(np.median(points, 0)-self.foot)[::-1])) if azimuth is None else azimuth
        self.cells = self.frame[2]*self.frame[3]
        self.heights = np.zeros(self.cells) if heights is None else np.asarray(heights, float)
        self.side = np.zeros(SIDE_TERMS) if side is None else np.asarray(side, float)

    def basis(self, q):
        x0, y0, nx, ny = self.frame
        u = np.clip((q[:, 0]-x0)/GRID_FT, 0, nx-1.001)
        v = np.clip((q[:, 1]-y0)/GRID_FT, 0, ny-1.001)
        i, j = u.astype(int), v.astype(int)
        a, b, k = u-i, v-j, np.arange(len(q))
        out = np.zeros((len(q), self.cells))
        for di, dj, w in ((0, 0, (1-a)*(1-b)), (1, 0, a*(1-b)), (0, 1, (1-a)*b), (1, 1, a*b)):
            out[k, (j+dj)*nx+i+di] = w
        return out

    def aim(self, q):
        d = q-self.foot
        a = ((np.arctan2(d[:, 1], d[:, 0])-self.azimuth+np.pi) % (2*np.pi)-np.pi)/.6
        r = 100/np.maximum(np.linalg.norm(d, axis=1), 30.)
        return np.stack([np.ones(len(d)), a, a*a, a**3, r, r*a], 1)*.01

    def at(self, q):
        return self.basis(np.atleast_2d(np.asarray(q, float)))@self.heights

    def along(self, q):
        """Ground slide per foot of height."""
        return (np.asarray(q, float)-self.foot)/self.height

    def across(self, q):
        return turn(np.asarray(q, float)-self.foot)

    def push(self, q):
        q = np.asarray(q, float)
        f = q.reshape(-1, 2)
        return (f+self.along(f)*self.at(f)[:, None]+self.across(f)*(self.aim(f)@self.side)[:, None]).reshape(q.shape)

    def solve(self, rows, smooth, scale):
        """Refit on readings ``rows``: dicts of q (true ground), along, across (unit slide seen across the line), off (ft left
        to go from the current surface), w, tol (ft the photo resolves there). ``scale``: robust width in units of tol."""
        q, g, s, y, w, tol = (np.concatenate([r[k] for r in rows]) for k in ('q', 'along', 'across', 'off', 'w', 'tol'))
        b, m = self.basis(q), self.aim(q)
        a = np.hstack([b*g[:, None], m*s[:, None]])/tol[:, None]/6
        t = (y+g*(b@self.heights)+s*(m@self.side))/tol/6
        _, _, nx, ny = self.frame
        n = self.cells+SIDE_TERMS
        reg = []
        for j in range(ny):
            for i in range(nx):
                for di, dj in ((1, 0), (0, 1)):
                    if (di and 0 < i < nx-1) or (dj and 0 < j < ny-1):         # little curvature
                        r = np.zeros(n)
                        r[[j*nx+i, (j-dj)*nx+i-di, (j+dj)*nx+i+di]] = -2, 1, 1
                        reg.append(r*smooth)
                    if i+di < nx and j+dj < ny:                                 # and a weak pull to level
                        r = np.zeros(n)
                        r[[j*nx+i, (j+dj)*nx+i+di]] = 1, -1
                        reg.append(r*smooth*.12)
        reg.extend(np.diag(np.r_[np.full(self.cells, 1e-3), np.full(SIDE_TERMS, .05)]))
        reg, u = np.array(reg), w.copy()
        reg = reg.T@reg
        for _ in range(15):
            x = np.linalg.solve((a*u[:, None]).T@a+reg, (a*u[:, None]).T@t)
            u = w/(1+((a@x-t)/(scale/6))**2)**2
        return Surface(self.foot, self.height, None, x[:self.cells], x[self.cells:], self.azimuth, self.frame)

    def misses(self, rows, new):
        """|ft across the line| still to go on ``rows`` (read against self) after moving to surface ``new``."""
        out = []
        for r in rows:
            d = r['along']*(new.at(r['q'])-self.at(r['q']))+r['across']*(self.aim(r['q'])@(new.side-self.side))
            out.append(np.abs(d-r['off']))
        return np.concatenate(out) if out else np.zeros(0)

    def record(self):
        return dict(foot=self.foot.tolist(), camera_height=self.height, frame=self.frame, grid_ft=GRID_FT,
                    azimuth=self.azimuth, heights=self.heights.tolist(), side=self.side.tolist())

    @classmethod
    def load(cls, d):
        return cls(d['foot'], d['camera_height'], None, d['heights'], d['side'], d['azimuth'], d['frame'])


def read_line(photo, surface, p, color, radius):
    """Paint readings of one drawn stroke pushed through the current surface; None where the photo shows too little of it."""
    p = np.asarray(p, float)
    if length(p) < 2:
        return None
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at = lambda s: np.array([np.interp(s, d, c) for c in p.T]).T
    x = photo.scan(surface.push(at(np.linspace(0, d[-1], max(2, int(d[-1]/2)+1)))), color, radius)
    if not visible(x):
        return None
    clear = x['seen'] & ~x['beside']
    i = np.flatnonzero(clear if clear.sum() >= 6 else x['seen'])
    tol = np.maximum(photo.footprint(x['q'][i], x['v'][i]), 1/6)
    share = float((np.abs(x['offset'][i]) <= tol).mean())
    k = i[::6]
    q = at(x['t'][k]/(x['s']*len(x['t']))*d[-1])
    return dict(q=q, along=(surface.along(q)*x['v'][k]).sum(1), across=(surface.across(q)*x['v'][k]).sum(1),
                off=x['offset'][k], w=np.clip(x['z'][k], 1, 6)/np.sqrt(len(k)), tol=tol[::6], share=share)


def arrow_shape(p):
    """Axis frame of a drawn arrow [tail, tip, head corner, tip, head corner]: (tail, u, n, length, half head, head start, half shaft)."""
    p = np.asarray(p, float)
    u = unit(p[1]-p[0])
    size = float(np.linalg.norm(p[1]-p[0]))
    half = max(float(np.abs((p[2:]-p[1])@turn(u)).max()), .4)
    return p[0], u, turn(u), size, half, size-float(np.abs((p[2:]-p[1])@u).max()), .38*half


def arrow_outline(p):
    tail, u, n, size, half, head, shaft = arrow_shape(p)
    q = np.array([[0, shaft], [head, shaft], [head, half], [size, 0], [head, -half], [head, -shaft], [0, -shaft], [0, shaft]])
    return tail+q[:, :1]*u+q[:, 1:]*n


def read_arrow(photo, surface, p, reach_ft=3.5):
    """Where a painted arrow lies in the photo, along and across the line of sight from its current place; None if unclear."""
    tail, u, n, size, half, head, shaft = arrow_shape(p)
    x, y = np.meshgrid(np.arange(-1., size+1., .18), np.arange(-half-1., half+1., .18))
    wide = np.where(x < head, shaft, np.maximum(half*(size-x)/max(size-head, .1), 0))
    inside = (x >= 0) & (x <= size) & (np.abs(y) <= wide)
    around = (x < -.3) | (x > size+.3) | (np.abs(y) > wide+.45)
    pts = tail+x[..., None]*u+y[..., None]*n
    c = np.asarray(p, float).mean(0)
    now, sight = surface.push(c), unit(c-surface.foot)
    a, b = np.meshgrid(np.arange(-reach_ft, reach_ft+.01, .12), np.arange(-1.5, 1.51, .12))
    shifts = now-c+a.ravel()[:, None]*sight+b.ravel()[:, None]*turn(sight)

    def mean(q):
        uv = photo.px(q[None]+shifts[:, None]).astype(np.float32)
        v = cv.remap(photo.im, uv[..., 0], uv[..., 1], cv.INTER_LINEAR).astype(np.float32).mean(-1)
        ok = cv.remap(photo.mask, uv[..., 0], uv[..., 1], cv.INTER_NEAREST) > 0
        return np.where(ok.mean(1) > .85, (v*ok).sum(1)/np.maximum(ok.sum(1), 1), np.nan)
    s = np.nan_to_num((mean(pts[inside])-mean(pts[around]))/photo.noise[0], nan=0.).reshape(a.shape)
    j, i = np.unravel_index(s.argmax(), s.shape)
    far = np.hypot(a-a[j, i], (b-b[j, i])*1.5) > 1.8
    if s[j, i] <= 4 or s[j, i] <= 1.3*max(s[far].max(), 0) or not (1 < i < a.shape[1]-2 and 0 < j < a.shape[0]-1):
        return None
    k = (s > .85*s[j, i]) & (np.hypot(a-a[j, i], b-b[j, i]) < 1.)
    w = (s-.8*s[j, i])[k]
    ft = 1/max(np.linalg.norm(photo.px(now+sight)-photo.px(now)), 1e-6)
    dist = float(np.linalg.norm(c-surface.foot))
    return dict(q=np.array([c, c]), along=np.array([dist/surface.height, 0.]), across=np.array([0., dist]),
                off=np.array([(a[k]*w).sum(), (b[k]*w).sum()])/w.sum(), w=np.array([3., 3.]),
                tol=np.array([max(ft, 1/6), 1/6+.05]), score=float(s[j, i]))
