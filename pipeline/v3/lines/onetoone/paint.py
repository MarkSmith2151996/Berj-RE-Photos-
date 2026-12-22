"""Stripe readings along drawn lines.

A ``Sheet`` is any picture with a map from ground feet to its pixels. ``Sheet.scan`` walks a drawn line and reports, every
0.1 ft, where the nearest painted stripe's centre lies across the line. Three things keep it honest:

- open pavement only: vehicles, shade, roofs, grass and slabs are masked from the picture's own local pavement level;
- a reading needs a real brightness peak with pavement beside it. Beside a car or inside a junction it is flagged ``beside``,
  because half a stripe shows only its shoulder;
- strength is in units of the same filter's spread on random bare pavement of the same picture.
"""
import cv2 as cv
import numpy as np
from scipy.ndimage import uniform_filter1d

STEP_FT = .1        # spacing along a line
OFF_FT = .03        # spacing across a line
STRIPE_IN = 4.      # nominal painted width
MIN_Z = 3.5         # stripe strength that counts as paint


def length(p):
    return float(np.linalg.norm(np.diff(np.asarray(p, float), axis=0), axis=1).sum())


def unit(v):
    v = np.asarray(v, float)
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def turn(v):
    """Quarter turn to the left."""
    return np.asarray(v, float)[..., ::-1]*[-1, 1]


def project(h, pts):
    p = np.asarray(pts, float)
    q = np.c_[p.reshape(-1, 2), np.ones(p.size//2)] @ np.asarray(h, float).T
    return (q[:, :2]/q[:, 2:]).reshape(p.shape)


def walk(p, pad_ft=1.5):
    """(distance, points, normals, step, pad samples) along a polyline with straight run-outs at both ends."""
    p = np.asarray(p, float)
    size = length(p)
    n = max(2, int(np.ceil(size/STEP_FT)))
    s = size/n
    k = int(round(pad_ft/s))
    t = (np.arange(-k, n+k)+.5)*s
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = np.array([np.interp(t, d, c) for c in p.T]).T
    lo, hi = t < 0, t > size
    q[lo] = p[0]+t[lo, None]*unit(p[1]-p[0])
    q[hi] = p[-1]+(t[hi, None]-size)*unit(p[-1]-p[-2])
    seg = np.clip(np.searchsorted(d, np.clip(t, 0, size-1e-9), side='right')-1, 0, len(p)-2)
    return t, q, turn(unit(np.diff(p, axis=0))[seg]), s, k


def channels(bgr):
    """Lightness, yellowness and blueness."""
    b, g, r = np.moveaxis(bgr.astype(np.float32), -1, 0)
    return np.stack([(b+g+r)/3, (g+r)/2-b, b-r], -1)


def pavement_mask(im, ft, colour_ft=0.):
    """1 on open pavement, at about 0.18 ft per pixel. ``colour_ft``: how wide the sheet smears colour."""
    k = max(1, round(.18/ft))
    sm = im if k == 1 else cv.resize(im, None, fx=1/k, fy=1/k, interpolation=cv.INTER_AREA)
    f = ft*k
    odd = lambda feet: int(round(feet/f)) | 1
    disk = lambda n: cv.getStructuringElement(cv.MORPH_ELLIPSE, (n, n))
    lab = cv.cvtColor(cv.medianBlur(sm, 3), cv.COLOR_BGR2LAB)
    w = odd(1.1)
    # Opening wipes strokes thinner than the window from lightness and yellowness, so paint never masks itself; the closing
    # also drops the thin dark halo that sharpening leaves beside bright paint.
    light = cv.morphologyEx(cv.morphologyEx(lab[..., 0], cv.MORPH_OPEN, disk(w)), cv.MORPH_CLOSE, disk(odd(.75)))
    yellow = cv.morphologyEx(lab[..., 2], cv.MORPH_OPEN, disk(odd(max(1.1, 1.35*colour_ft))))
    green = cv.medianBlur(lab[..., 1], w)
    big = min(255, int(round(24/f/4)) | 1)

    def surround(x):
        q = cv.medianBlur(cv.resize(x, None, fx=.25, fy=.25, interpolation=cv.INTER_AREA), big)
        return cv.resize(q, (x.shape[1], x.shape[0]), interpolation=cv.INTER_LINEAR).astype(np.int16)
    dl, dy, dg = (x.astype(np.int16)-surround(x) for x in (light, yellow, green))
    ok = (np.abs(dl) < 26) & (np.abs(dg) < 7) & (dy < 10) & (dy > -14)
    g = light.astype(np.float32)
    mean = cv.blur(g, (w, w))
    calm = (np.sqrt(np.maximum(0, cv.blur(g*g, (w, w))-mean*mean)) < 12).astype(np.uint8)
    ok &= cv.dilate(calm, disk(w)) > 0          # roughness is felt half a window beyond an object's edge
    three = np.ones((3, 3), np.uint8)
    bad = cv.dilate(1-cv.morphologyEx(ok.astype(np.uint8), cv.MORPH_OPEN, three), three)
    _, lb, st, _ = cv.connectedComponentsWithStats(bad, connectivity=4)
    small = st[:, 4]*f*f < 9                    # stroke crossings, not objects
    small[0] = False
    bad[small[lb]] = 0
    _, lb, st, _ = cv.connectedComponentsWithStats(1-bad)
    keep = st[:, 4]*f*f > 60                    # pavement-coloured islands inside roofs and vehicles
    keep[0] = False
    return keep[lb].astype(np.uint8)


class Sheet:
    """A straight-down picture: ``to_ground`` maps pixels to ground feet; ``warp`` optionally maps ground feet to the
    sheet's own feet first. ``colour_ok``: colour is fine enough to place a stripe. ``one_side``: sharp enough to read a
    stripe with open pavement on one side only."""

    def __init__(self, im, to_ground, mask=None, warp=None, colour_ok=True, one_side=True, colour_ft=0., noise=None):
        self.im = np.asarray(im)
        self.to_ground = np.asarray(to_ground, float)
        self.inv = np.linalg.inv(self.to_ground)
        self.ft = float(np.sqrt(abs(np.linalg.det(self.to_ground[:2, :2]))))
        self.warp, self.colour_ok, self.one_side = warp, colour_ok, one_side
        self.mask = pavement_mask(self.im, self.ft, colour_ft) if mask is None else mask
        self.per_mask = self.im.shape[1]/self.mask.shape[1], self.im.shape[0]/self.mask.shape[0]
        self.stripe_ft = STRIPE_IN/12
        self.noise = None
        self.noise = self._noise() if noise is None else np.asarray(noise, float)

    def px(self, q):
        q = np.asarray(q, float)
        return project(self.inv, q if self.warp is None else self.warp(q))

    def strip(self, q, v, off):
        """Channels and mask at every sample of a walk and every offset across it."""
        u = self.px(q[:, None]+off[None, :, None]*v[:, None]).astype(np.float32)
        a = cv.remap(self.im, u[..., 0], u[..., 1], cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)
        w = [((u[..., i]+.5)/self.per_mask[i]-.5).astype(np.float32) for i in (0, 1)]
        return channels(a), cv.remap(self.mask, *w, cv.INTER_NEAREST, borderMode=cv.BORDER_CONSTANT)

    def response(self, q, v, radius, s, smooth_ft):
        """Stripe mean minus its flanks, averaged ``smooth_ft`` along the line: (offsets, response, flank gap, usable, beside)."""
        w, g = self.stripe_ft, max(.12, .45*self.ft)
        rim = max(1.1, w/2+g+.65)
        off = np.arange(-radius-rim, radius+rim+1e-9, OFF_FT)
        z, m = self.strip(q, v, off)
        z = uniform_filter1d(z, max(1, int(round(smooth_ft/s))), axis=0, mode='nearest')
        c = np.cumsum(np.pad(z, ((0, 0), (1, 0), (0, 0))), axis=1)
        n = len(off)

        def box(a, b):
            lo = np.clip(np.arange(n)+int(np.rint(a/OFF_FT)), 0, n)
            hi = np.clip(np.arange(n)+int(np.rint(b/OFF_FT)), 0, n)
            return (c[:, hi]-c[:, lo])/np.maximum(hi-lo, 1)[None, :, None]
        i = np.flatnonzero(np.abs(off) <= radius)
        mid, left, right = (x[:, i] for x in (box(-w/2, w/2), box(-w/2-g-.4, -w/2-g), box(w/2+g, w/2+g+.4)))
        r = mid-np.maximum(left, right)*.5-(left+right)*.25
        gap = np.abs(left-right)
        reach = int(round((w/2+g+.2)/OFF_FT))
        a, b = m[:, i-reach] > 0, m[:, i+reach] > 0
        good = ((a | b) if self.one_side else (a & b)) & (m[:, i] > 0)
        one = (a ^ b) & good                    # an object right beside the stripe: compare with the open side only
        floor = np.ones(3) if self.noise is None else self.noise
        r[one] = (np.where(a[..., None], mid-left, mid-right)-.35*floor)[one]
        gap[one] = 0
        low = np.minimum(left, right)[..., 0]
        lift = np.maximum(left, right)[..., 0]-low
        merged = good & ~one & (lift > .4*np.maximum(mid[..., 0]-low, 0)+1.5*floor[0])    # a junction's other stroke
        return off[i], r, gap, good, one | merged

    def _noise(self, n=500, seed=1):
        """Robust spread of the filter on random open pavement."""
        rng = np.random.default_rng(seed)
        ys, xs = np.nonzero(self.mask)
        if not len(xs):
            raise ValueError('No open pavement on this sheet')
        i = rng.integers(0, len(xs), n)
        px = np.stack([(xs[i]+.5)*self.per_mask[0]-.5, (ys[i]+.5)*self.per_mask[1]-.5], 1)
        out = []
        for a in project(self.to_ground, px):
            th = rng.uniform(0, np.pi)
            d = np.array([np.cos(th), np.sin(th)])
            t = (np.arange(20)-10)*STEP_FT
            _, r, _, ok, _ = self.response(a+t[:, None]*d, np.repeat(turn(d)[None], 20, 0), .3, STEP_FT, 1.)
            if ok[10].all():
                out.append(r[10])
        if not out:
            raise ValueError('No open pavement wide enough to measure noise')
        out = np.concatenate(out)
        return np.maximum(.35, 1.4826*np.median(np.abs(out-np.median(out, 0)), axis=0))

    def strength(self, z, color):
        """One stripe strength from the three channels, by paint colour."""
        light, yellow, blue = np.moveaxis(z, -1, 0)
        pair = lambda a, b: (np.maximum(a, 0)+np.maximum(b, 0))/np.sqrt(2)
        if self.colour_ok and color == 'blue':
            return np.maximum(light, np.maximum(pair(light, blue), blue*(light > -1)))
        return np.maximum(light, pair(light, yellow)) if self.colour_ok and color == 'yellow' else light

    def scan(self, p, color, radius=1.2, smooth_ft=1.):
        """Painted centre along a drawn line. ``offset`` is feet to the left of the line; ``seen`` where there is paint;
        ``ends`` the painted ends that are visible as ends."""
        t, q, v, s, k = walk(p, 2.5)
        o, r, gap, ok, beside = self.response(q, v, radius, s, smooth_ft)
        z = r/self.noise
        w = self.strength(z, color)
        w = np.where(ok & (gap[..., 0] < 3.5*max(self.noise[0], 2)+.8*np.maximum(r[..., 0], 0)), w, 0)
        w = np.maximum(w, 0)                    # strong paint is compressed, never flattened: its peak must stay the peak
        path = best_path(12*w/(12+w)/(1+.45*np.abs(o)/max(radius, .1)))
        n, m = w.shape
        i = np.arange(n)
        z0, offset = w[i, path].copy(), o[path].copy()
        # The reading counts only where brightness really peaks: next to a mask, a covered stripe's shoulder is not its centre.
        free = z[..., 0]
        win = np.pad(free, ((0, 0), (8, 8)), constant_values=-99.)[i[:, None], path[:, None]+np.arange(17)]
        lead = win.argmax(1)-8
        z0[np.abs(lead) > 4] = 0
        c = np.clip(path+lead, 0, m-1)
        for a in i:
            lo, hi = max(c[a]-3, 0), min(c[a]+3, m-1)+1
            y = np.maximum(free[a, lo:hi], 0)
            if y.sum() > 0:
                offset[a] = (y*o[lo:hi]).sum()/y.sum()
        seen = z0 > MIN_Z
        seen &= np.convolve(seen.astype(float), np.ones(9)/9, 'same') >= .55
        ends = [self._end(q, v, s, seen, z0, offset, ok, path, flip) for flip in (False, True)]
        cut = slice(k, n-k)
        row = np.arange(k, n-k)
        return dict(t=t[cut], q=q[cut], v=v[cut], s=s, seen=seen[cut], offset=offset[cut], z=z0[cut],
                    open=ok[row, path[cut]], beside=beside[row, path[cut]], ends=ends)

    def _end(self, q, v, s, seen, z0, offset, ok, path, flip):
        n = len(q)
        ix = np.flatnonzero(seen)
        ix = ix[ix >= n/2] if flip else ix[ix < n/2]
        if not len(ix):
            return None
        a = ix[-1] if flip else ix[0]
        past = slice(min(n, a+4), min(n, a+11)) if flip else slice(max(0, a-10), max(0, a-3))
        inside = z0[max(0, a-12):a+1] if flip else z0[a:a+13]
        # An end shows only on open pavement, and only if the paint just inside it is strong enough to be missed.
        if past.stop-past.start < 5 or ok[past][:, path[a]].mean() <= .8 or (z0[past] < .8*MIN_Z).mean() <= .7 \
                or np.median(inside) <= 1.6*MIN_Z:
            return None
        way = 1 if flip else -1
        k = np.arange(a-way*18, a+way*16, way)
        k = k[(k >= 0) & (k < n)]
        at = q[a]+offset[a]*v[a]
        if len(k) < 24:
            return at
        off = np.array([-.62, -.55, -.48, -.1, 0, .1, .48, .55, .62])
        z, _ = self.strip(q[k]+offset[a]*v[k], v[k], off)
        c = z[:, 3:6, 0].mean(1)-np.median(np.concatenate([z[:, :3, 0], z[:, 6:, 0]], 1), 1)
        c = uniform_filter1d(c, 3, mode='nearest')
        half = (np.median(c[3:14])+np.median(c[-10:]))/2
        if np.median(c[3:14])-np.median(c[-10:]) < 2*self.noise[0]:
            return at
        hit = np.flatnonzero(c > half)
        hit = hit[hit < 30]
        last = hit[-1] if len(hit) else 18
        while last > 8 and (c[max(0, last-3):last+1] > half).mean() < .75:
            last -= 1
        i = k[min(last, len(k)-1)]
        return q[i]+offset[a]*v[i]+way*.5*s*np.array([v[i][1], -v[i][0]])


class Photo(Sheet):
    """An oblique photo seen through its ground map. Stripe width and flank gaps follow the photo pixel's footprint across
    each line. ``mask`` is 1 on open pavement."""

    def __init__(self, im, ground_to_photo, mask):
        self.h = np.asarray(ground_to_photo, float)
        super().__init__(im, np.linalg.inv(self.h), mask)

    def px(self, q):
        return project(self.h, q)

    def footprint(self, q, v):
        """Feet of ground across the line under one photo pixel."""
        e = .05
        a = self.px(q)
        dn, dt = (self.px(q+e*v)-a)/e, (self.px(q-e*turn(v))-a)/e
        return np.linalg.norm(dt, axis=-1)/np.maximum(np.abs(dn[..., 0]*dt[..., 1]-dn[..., 1]*dt[..., 0]), 1e-9)

    def response(self, q, v, radius, s, smooth_ft):
        f = float(np.median(self.footprint(q, v)))
        keep = self.ft, self.stripe_ft
        self.ft, self.stripe_ft = f, max(STRIPE_IN/12, 1.5*f)
        try:
            return super().response(q, v, radius, s, smooth_ft)
        finally:
            self.ft, self.stripe_ft = keep


def best_path(e, drop=.6):
    """Strongest path down the rows of ``e`` that moves at most one column per row."""
    n, m = e.shape
    cost, back = e[0].copy(), np.zeros((n, m), np.int16)
    for i in range(1, n):
        a = np.stack([np.r_[-1e9, cost[:-1]]-drop, cost, np.r_[cost[1:], -1e9]-drop])
        b = a.argmax(0)
        cost, back[i] = e[i]+a[b, np.arange(m)], b-1
    j = np.empty(n, int)
    j[-1] = cost.argmax()
    for i in range(n-1, 0, -1):
        j[i-1] = j[i]+back[i, j[i]]
    return j


def visible(x):
    """At least 4 ft, or 40% of a shorter line, shows paint."""
    return x['seen'].sum()*x['s'] >= min(4, .4*len(x['seen'])*x['s'])-1e-6
