"""Per-photo inputs: metadata camera prior, lot/vehicle masks and adaptive paint evidence."""
from dataclasses import dataclass, field
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from ...lotmodel.camera import ground
from ..registration import camera_metadata

M_FT = .3048


def tf(m, p):
    """Apply a 3x3 projective matrix to an (n,2) array."""
    p = np.asarray(p, float).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(m, float).T
    return q[:, :2] / q[:, 2:3]


def camera_prior(original, shape):
    """Pinhole prior from the photo's own EXIF/XMP: focal, pitch, roll, yaw and height."""
    md = camera_metadata(original)
    with Image.open(original) as im:
        ex = im.getexif(); lens = ex.get_ifd(34665).get(37386)
    h, w = shape[:2]
    if md.get('equiv_mm'):
        # 35 mm equivalence is defined on the frame diagonal (43.27 mm).
        focal = md['equiv_mm'] / 43.27 * float(np.hypot(w, h))
    else:
        focal = .8 * w
    missing = [k for k in ('lat', 'lon', 'height_m', 'yaw_deg', 'pitch_deg') if md.get(k) is None]
    if md.get('height_m') is not None and md['height_m'] < 1.:
        md = dict(md, height_m=None); missing.append('height_m')      # a height under a metre is "not recorded"
    val = lambda k, default: float(md[k]) if md.get(k) is not None else default   # 0.0 is a real reading (level camera)
    return dict(focal_px=float(focal), lens_mm=float(lens) if lens else None,
                pitch_deg=val('pitch_deg', -20.), roll_deg=val('roll_deg', 0.),
                yaw_deg=val('yaw_deg', 0.), height_ft=val('height_m', 30.) / M_FT,
                lat=md.get('lat'), lon=md.get('lon'), missing=missing)


def photo_to_ground(shape, cam):
    """Photo pixels -> east/north feet relative to the camera's ground point."""
    p = np.deg2rad(abs(cam['pitch_deg'])); r = np.deg2rad(cam['roll_deg'])
    plane = ground(shape, cam['focal_px'], shape[0] / 2 - cam['focal_px'] * np.tan(p), np.tan(r))
    # Resolve the plane's axis signs from the image itself: the bottom-centre pixel is in
    # front of the camera and a pixel to its right is to the camera's right.
    h, w = shape[:2]
    a, b = tf(plane, [[w / 2, h - 1], [w / 2 + 50, h - 1]])
    c = tf(plane, [[w / 2, h * .75]])[0]
    right = (b - a) / np.linalg.norm(b - a); fwd = c - a; fwd -= right * (fwd @ right); fwd /= np.linalg.norm(fwd)
    y = np.deg2rad(cam['yaw_deg'])
    east_north = np.array([[np.cos(y), np.sin(y)], [-np.sin(y), np.cos(y)]]) @ np.stack([right, fwd])
    m = np.eye(3); m[:2, :2] = east_north * cam['height_ft']
    return m @ plane


def paint_evidence(image, valid):
    """Paint ridges with thresholds from this photo's own pavement statistics.

    Returns a boolean ridge mask, the three top-hat channels and the thresholds used.
    The stroke scale comes from the image width; the cut is a robust z-score of each
    channel over the valid pavement, so a brighter, darker or noisier lot adapts itself.
    """
    f = image.astype(np.float32); b, g, r = cv.split(f)
    k = max(7, int(round(image.shape[1] * .0028)) | 1)     # a stripe is ~0.3% of the frame width
    el = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
    top = lambda a: cv.morphologyEx(a, cv.MORPH_TOPHAT, el)
    chans = dict(white=top((b + g + r) / 3), yellow=top((r + g) / 2 - b), blue=top(b - (r + g) / 2))
    stats = {}; mask = np.zeros(valid.shape, bool)
    for name, c in chans.items():
        v = c[valid]
        # On dark, clean pavement a colour channel can be zero almost everywhere, so its spread is zero and
        # every speck would count as paint: the spread is never taken below one grey level.
        med = float(np.median(v)); mad = max(float(np.median(np.abs(v - med))) * 1.4826, 1.)
        cut = med + 3.5 * mad
        # Hysteresis: strong seeds grow through weaker connected ridge pixels.
        strong = (c > med + 6 * mad) & valid; weak = (c > cut) & valid
        n, lab = cv.connectedComponents(weak.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool); keep[np.unique(lab[strong])] = True; keep[0] = False
        mask |= keep[lab]
        stats[name] = dict(median=med, mad=mad, cut=cut)
    # Thin, elongated components only: blobs (stains, glare, car trim) are not line paint.
    n, lab, st, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    long = np.maximum(st[:, cv.CC_STAT_WIDTH], st[:, cv.CC_STAT_HEIGHT])
    fill = st[:, cv.CC_STAT_AREA] / np.maximum(1, long * k)
    ok = (long >= 1.3 * k) & (fill < 1.2); ok[0] = False
    return ok[lab], chans, dict(kernel_px=k, channels=stats)


@dataclass
class Site:
    photo: Path
    out: Path
    daylight: Path | None = None
    lot_path: Path | None = None
    cars_path: Path | None = None
    cam: dict = field(default_factory=dict)

    def load(self):
        self.base = cv.imread(str(self.daylight or self.photo))
        if self.base is None:
            raise ValueError(f'cannot read {self.daylight or self.photo}')
        shape = self.base.shape
        self.cam = camera_prior(self.photo, shape)
        self.lot = self._mask(self.lot_path, shape, 'lot')
        self.cars = self._mask(self.cars_path, shape, 'cars')
        self._evidence()
        return self

    def _evidence(self):
        grow = max(3, self.base.shape[1] // 1000) | 1
        self.valid = self.lot & ~(cv.dilate(self.cars.astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0)
        self.paint, self.channels, self.paint_stats = paint_evidence(self.base, self.valid)
        self.dt = cv.distanceTransform((~self.paint).astype(np.uint8), cv.DIST_L2, 5).astype(np.float32)

    def refine_lot(self, polygons):
        """Replace an automatic lot mask by the lot outline the trace session drew on the photo.

        The colour-only mask cannot tell the lot from the street, a sidewalk or a grey wall. The outline
        is used only when it is a plausible lot (2% to 85% of the frame); the paint evidence is redone
        on the new mask. Returns (share of the frame before, after) or None when the outline is refused.
        """
        h, w = self.base.shape[:2]; mask = np.zeros((h, w), np.uint8)
        if polygons and np.ndim(polygons[0]) == 1 and len(polygons[0]) == 2:
            polygons = [polygons]                       # one bare polygon instead of a list of them
        for poly in polygons or []:
            pts = np.asarray(poly, float).reshape(-1, 2)
            if len(pts) >= 3 and np.isfinite(pts).all():
                cv.fillPoly(mask, [np.rint(np.clip(pts, [0, 0], [w - 1, h - 1])).astype(np.int32)], 1)
        share = float(mask.mean())
        if not .02 <= share <= .85:
            return None
        before = float(self.lot.mean())
        folder = self.out / 'inputs'; folder.mkdir(parents=True, exist_ok=True)
        if not (folder / 'lot_colour_only.png').exists():
            cv.imwrite(str(folder / 'lot_colour_only.png'), self.lot.astype(np.uint8) * 255)
        self.lot = mask > 0
        cv.imwrite(str(folder / 'lot.png'), mask * 255)
        self._evidence()
        return before, share

    def _mask(self, path, shape, name):
        if path is None:
            path = self.out / 'inputs' / f'{name}.png'
            if not path.exists():
                from .inputs import build
                build(self, name, path)
        m = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
        if m is None:
            raise ValueError(f'cannot read {name} mask {path}')
        if m.shape != shape[:2]:
            m = cv.resize(m, shape[1::-1], interpolation=cv.INTER_NEAREST)
        return m > 0
