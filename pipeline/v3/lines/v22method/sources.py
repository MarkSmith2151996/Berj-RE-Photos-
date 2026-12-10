"""Stripe-evidence sources for the handicap step, each resampled onto the group's overhead crop.

RE-060 amendment 2: the handicap step compares hatch evidence from
- overhead: the session's own overhead (the county aerial; Google where the county has no coverage);
- google: a Google satellite capture of the group's area through the managed Chrome (aerial.py's
  backup path; Berj approved Google satellite as a guide on Dec 5). The PARENT process captures it
  (the agent sandbox has no network) into the session's temp folder: the pixels never leave temp,
  as with aerial.py. It is georeferenced into the overhead frame and its remaining offset measured
  against the overhead's thin bright marks (stall lines) by normalised cross-correlation;
- drone: the drone photo through the layout's ground homography (photoview.py).
Every source is an Evidence whose pixel (u, v) is overhead point (x0 + u / scale, y0 + v / scale), so
fits from any source give a grid in overhead pixels. Which source the method's own checks rate
strongest is decided per group in handicap.py. Nothing here knows any particular lot.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2 as cv
import numpy as np

from .views import px, white_tophat

GOOGLE_MARGIN_FT = 25.        # captured around a group's box: registration context
MAX_GOOGLE_SHIFT_FT = 15.     # a Google-to-overhead offset larger than this is not trusted
MIN_MATCH = .15               # normalised cross-correlation peak needed before the offset is applied ...
MIN_MATCH_MARGIN = .02        # ... and its lead over the best peak at least 2 ft away
MAX_SCALE = 4                 # finest resampling, in source pixels per overhead pixel
CONFIG = 'google_source.json'
CACHE = 'google'


@dataclass
class Evidence:
    name: str
    bgr: np.ndarray
    valid: np.ndarray
    scale: int
    x0: int
    y0: int
    info: dict = field(default_factory=dict)


def overhead_source(image, x0, y0, x1, y1):
    crop = np.ascontiguousarray(image[y0:y1, x0:x1])
    return Evidence('overhead', crop, np.ones(crop.shape[:2], bool), 1, int(x0), int(y0), {})


# ---- drone photo ----------------------------------------------------------------------------------
def drone_source(ev, x0, y0, x1, y1):
    """The drone photo on the overhead grid at about its own resolution, or (None, why)."""
    from .photoview import MIN_PHOTO_SCALE
    s = ev.scale((x0 + x1) / 2., (y0 + y1) / 2.)
    if s < MIN_PHOTO_SCALE:
        return None, f'photo too coarse here ({s:.2f} photo px per overhead px)'
    F = int(np.clip(np.floor(s), 1, MAX_SCALE))
    bgr, valid, _ = ev.patch(x0, y0, x1, y1, scale=F)
    if valid.mean() < .5:
        return None, 'group mostly outside the drone photo'
    return Evidence('drone', bgr, valid, F, int(x0), int(y0),
                    dict(ev.info(), photo_px_per_overhead_px=round(s, 2), placed_by='ground homography of the photo matches')), ''


# ---- Google satellite -----------------------------------------------------------------------------
def _feet(meta, pts):
    T = np.asarray(meta['to_feet'], float)
    q = np.c_[np.asarray(pts, float).reshape(-1, 2), np.ones(len(np.asarray(pts).reshape(-1, 2)))] @ T.T
    return q[:, :2] / q[:, 2:]


def _overhead_px(meta, en):
    Ti = np.linalg.inv(np.asarray(meta['to_feet'], float))
    q = np.c_[np.asarray(en, float).reshape(-1, 2), np.ones(len(np.asarray(en).reshape(-1, 2)))] @ Ti.T
    return q[:, :2] / q[:, 2:]


def google_enabled(work):
    return (Path(work) / CONFIG).exists()


def capture_google(work, boxes, log=print, capture=None):
    """Capture Google satellite around every overhead box not yet covered (parent process only).

    `capture(lat, lon, width_ft, height_ft, area_offset_ft)` returns a reference.Reference; the
    default is reference.google at zoom 21, device scale 2 through the configured managed Chrome.
    Returns the number of new captures. Errors are logged per box, never raised."""
    work = Path(work)
    cfg = json.loads((work / CONFIG).read_text())
    meta = json.loads((work / 'overhead.json').read_text())
    if str(meta.get('source')) == 'google':
        return 0
    if capture is None:
        from ..reference import google
        def capture(lat, lon, w, h, off):
            return google(cfg['cdp'], lat, lon, w, h, zoom=21, device_scale_factor=2, area_offset_ft=off)
    d = work / CACHE; d.mkdir(exist_ok=True)
    new = 0
    for box in boxes:
        if _cached(work, box) is not None:
            continue
        x0, y0, x1, y1 = [float(v) for v in box]
        en = _feet(meta, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        e0, n0 = en.min(0) - GOOGLE_MARGIN_FT; e1, n1 = en.max(0) + GOOGLE_MARGIN_FT
        try:
            ref = capture(cfg['lat'], cfg['lon'], e1 - e0, n1 - n0, ((e0 + e1) / 2., (n0 + n1) / 2.))
        except Exception as exc:
            log(f'google capture for box {[round(v) for v in box]} failed: {type(exc).__name__}: {exc}')
            continue
        key = f'g{len(list(d.glob("*.json"))):03d}'
        cv.imwrite(str(d / f'{key}.png'), ref.image)
        h, w = ref.image.shape[:2]
        corners = [[ref.origin[0], ref.origin[1]], [ref.origin[0] + w * ref.ft, ref.origin[1] - h * ref.ft]]
        cov = _overhead_px(meta, corners)
        (d / f'{key}.json').write_text(json.dumps(dict(ft=ref.ft, origin=list(ref.origin), size=[w, h],
                                                       covers=[float(cov[:, 0].min()), float(cov[:, 1].min()), float(cov[:, 0].max()), float(cov[:, 1].max())],
                                                       box=list(map(float, box)), info={k: v for k, v in ref.info.items() if k != 'shots'})))
        new += 1
        log(f'google capture {key}: {w}x{h} px at {ref.ft:.3f} ft/px around box {[round(v) for v in box]}')
    return new


def _cached(work, box):
    d = Path(work) / CACHE
    if not d.exists():
        return None
    x0, y0, x1, y1 = box
    for p in sorted(d.glob('*.json')):
        m = json.loads(p.read_text())
        c = m['covers']
        if c[0] <= x0 and c[1] <= y0 and c[2] >= x1 and c[3] >= y1:
            return p.with_suffix('.png'), m
    return None


def _thin(bgr, pixel_ft):
    th = white_tophat(bgr, pixel_ft)
    return (th / (float(np.percentile(th, 99)) + 1e-6)).astype(np.float32)


def _sample(img, ref, meta, x0, y0, w, h, F, shift=(0., 0.)):
    """Google pixels resampled to overhead points x0 + u/F (minus `shift`, overhead px)."""
    u, v = np.meshgrid(np.arange(w * F), np.arange(h * F))
    X = x0 + u / F - shift[0]; Y = y0 + v / F - shift[1]
    en = _feet(meta, np.c_[X.ravel(), Y.ravel()])
    gx = ((en[:, 0] - ref['origin'][0]) / ref['ft']).reshape(X.shape).astype(np.float32)
    gy = ((ref['origin'][1] - en[:, 1]) / ref['ft']).reshape(X.shape).astype(np.float32)
    out = cv.remap(img, gx, gy, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0)
    ok = (gx >= 0) & (gy >= 0) & (gx <= img.shape[1] - 1) & (gy <= img.shape[0] - 1)
    return out, ok


def register(img, ref, meta, image):
    """(dx, dy, score) in overhead px that moves the Google picture onto the overhead, measured over
    the whole capture by normalised cross-correlation of the thin bright marks both show (stall
    lines, arrows). (0, 0, score) when the peak is weak or not clearly above the next one (a row of
    stall lines repeats, so a second peak one stall away must lose clearly)."""
    c = [int(round(v)) for v in ref['covers']]
    H, W = image.shape[:2]
    x0, y0 = max(0, c[0] + 1), max(0, c[1] + 1); x1, y1 = min(W, c[2] - 1), min(H, c[3] - 1)
    m = int(np.ceil(px(MAX_GOOGLE_SHIFT_FT, meta['pixel_ft'])))
    w, h = x1 - x0, y1 - y0
    if w - 2 * m < 32 or h - 2 * m < 32:
        return 0., 0., 0.
    g2, ok2 = _sample(img, ref, meta, x0, y0, w, h, 2)
    g = cv.resize(g2, (w, h), interpolation=cv.INTER_AREA)
    ok = cv.resize(ok2.astype(np.uint8), (w, h), interpolation=cv.INTER_NEAREST) > 0
    a = _thin(np.ascontiguousarray(image[y0:y1, x0:x1]), meta['pixel_ft'])
    b = _thin(g, meta['pixel_ft'])
    if not ok[m:h - m, m:w - m].all():
        return 0., 0., 0.
    res = cv.matchTemplate(a, np.ascontiguousarray(b[m:h - m, m:w - m]), cv.TM_CCOEFF_NORMED)
    _, best, _, (px_, py_) = cv.minMaxLoc(res)
    rest = res.copy()
    r = max(2, int(round(px(2., meta['pixel_ft']))))
    rest[max(0, py_ - r):py_ + r + 1, max(0, px_ - r):px_ + r + 1] = -1.
    second = float(rest.max())
    def sub(v0, v1, v2):
        d = v0 - 2 * v1 + v2
        return 0. if abs(d) < 1e-9 else float(np.clip(.5 * (v0 - v2) / d, -.5, .5))
    fx = sub(res[py_, px_ - 1], res[py_, px_], res[py_, px_ + 1]) if 0 < px_ < res.shape[1] - 1 else 0.
    fy = sub(res[py_ - 1, px_], res[py_, px_], res[py_ + 1, px_]) if 0 < py_ < res.shape[0] - 1 else 0.
    if best < MIN_MATCH or best - second < MIN_MATCH_MARGIN:
        return 0., 0., float(best)
    return float(px_ + fx - m), float(py_ + fy - m), float(best)


def google_source(work, image, meta, x0, y0, x1, y1):
    """A cached Google capture covering the crop, on the overhead grid, or (None, why)."""
    hit = _cached(work, (x0, y0, x1, y1))
    if hit is None:
        return None, 'no Google capture covers this group yet (the parent captures after the session)'
    path, ref = hit
    img = cv.imread(str(path))
    if img is None:
        return None, 'Google capture unreadable'
    F = int(np.clip(round(meta['pixel_ft'] / ref['ft']), 1, MAX_SCALE))
    if 'shift' not in ref:
        dx, dy, r = register(img, ref, meta, image)
        ref['shift'] = [dx, dy, r]
        path.with_suffix('.json').write_text(json.dumps(ref))
    dx, dy, r = ref['shift']
    bgr, ok = _sample(img, ref, meta, x0, y0, x1 - x0, y1 - y0, F, (dx, dy))
    if ok.mean() < .5:
        return None, 'Google capture misses most of this group'
    return Evidence('google', bgr, ok, F, int(x0), int(y0),
                    dict(source='Google satellite (managed Chrome), georeferenced', ft_per_px=round(ref['ft'], 4),
                         shift_ft=[round(dx * meta['pixel_ft'], 2), round(dy * meta['pixel_ft'], 2)], match_score=round(r, 3),
                         registered=bool(dx or dy))), ''


def provider(work, image, meta, layout):
    """Callable (x0, y0, x1, y1) -> (list of extra Evidence, notes) for handicap.Group."""
    work = Path(work)
    photo_ev = None
    if (work / 'photo.jpg').exists():
        from .photoview import evidence
        photo_ev = evidence(layout, cv.imread(str(work / 'photo.jpg')))

    def get(x0, y0, x1, y1):
        out, notes = [], {}
        if google_enabled(work) and str(meta.get('source')) != 'google':
            e, why = google_source(work, image, meta, x0, y0, x1, y1)
            out.append(e) if e is not None else notes.__setitem__('google', why)
        elif str(meta.get('source')) == 'google':
            notes['google'] = 'the overhead is Google satellite already'
        else:
            notes['google'] = 'Google capture not enabled for this run'
        if photo_ev is not None:
            e, why = drone_source(photo_ev, x0, y0, x1, y1)
            out.append(e) if e is not None else notes.__setitem__('drone', why)
        else:
            notes['drone'] = 'fewer than 8 photo matches in layout.json'
        return out, notes
    return get
