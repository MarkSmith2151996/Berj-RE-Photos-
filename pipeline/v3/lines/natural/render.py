"""One render: marks (ground feet) onto a slab, with the layer stack and the deliverable files."""
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from . import marks as mk, paint, sheet
from .ground import Frame, Ground

Image = None


def read_mask(path, shape=None):
    m = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if m is None: raise FileNotFoundError(path)
    if m.ndim == 3: m = m[..., -1] if m.shape[2] == 4 else m.max(axis=2)
    if shape is not None and m.shape != shape[:2]: m = cv.resize(m, (shape[1], shape[0]), interpolation=cv.INTER_NEAREST)
    return m


def read_map(path):
    from PIL import Image as _I
    _I.MAX_IMAGE_PIXELS = None
    return np.array(_I.open(path))


def paint_pavement(det_photo, lot, slab, cls_map=None, reach_px=60, grow=4, tol=2.2):
    """Visible drone paint outside the lot outline that counts as pavement: only paint pieces that continue from the
    lot (within `reach_px` of it) and lie on asphalt-looking ground. The surface under a piece (median brightness and
    saturation around it, paint left out) must match the lot's own asphalt within `tol` deviations, so detector hits
    on parapets, roof edges, curbs and concrete islands are refused. Kept-fixture classes (10, 11) never count."""
    paint = (det_photo > 0).astype(np.uint8)
    lotm = (lot > 0).astype(np.uint8)
    near = cv.dilate(lotm, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * reach_px + 1,) * 2)) > 0
    cand = cv.dilate(paint, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * grow + 1,) * 2)) * (near & (lotm == 0))
    if cls_map is not None: cand[np.isin(cls_map, (10, 11))] = 0
    hsv = cv.cvtColor(slab, cv.COLOR_BGR2HSV); V = hsv[..., 2].astype(np.float32); Sat = hsv[..., 1].astype(np.float32)
    asph = (lotm > 0) & (paint == 0)
    if cls_map is not None: asph &= cls_map == 1
    mv, sv = float(np.median(V[asph])), float(np.std(V[asph])) + 1.; ms, ss = float(np.median(Sat[asph])), float(np.std(Sat[asph])) + 1.
    Vb = cv.medianBlur(slab[..., 1], 15).astype(np.float32); Sb = cv.medianBlur(hsv[..., 1], 15).astype(np.float32)
    ok = (np.abs(Vb - mv) < tol * sv) & (np.abs(Sb - ms) < tol * ss)
    n, lab, st, _ = cv.connectedComponentsWithStats(cand, 8); out = np.zeros_like(cand)
    for i in range(1, n):
        m = lab == i
        if ok[m].mean() >= .7: out[m] = 255
    return out


def pavement_mask(lot, extra=None):
    """Lot outline, plus visible paint in the drone photo (it counts as pavement even outside the outline)."""
    pav = lot > 0
    if extra is not None: pav |= extra > 0
    return pav


def render(slab_path, marks, ground, lot, out, objects=None, wires=None, extra_pavement=None, worn=True,
           frame=None, name='render', preview=2048, log=print):
    """Draw `marks` on the slab. objects/wires: float32 0-1 alpha (on top of paint). Writes files under `out`."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    slab = cv.imread(str(slab_path)); shape = slab.shape
    pav = pavement_mask(lot, extra_pavement)
    frame = frame or Frame.around(ground, pav, .05)
    log(f'sheet {frame.w}x{frame.h} px at {frame.res:.3f} ft/px')
    al = sheet.alphas(frame, ground, marks, shape, worn=worn)
    keep = cv.GaussianBlur(pav.astype(np.float32), (0, 0), .7)
    if objects is not None: keep *= 1 - np.clip(objects, 0, 1)
    if wires is not None: keep *= 1 - np.clip(wires, 0, 1)
    res, lay = paint.compose(slab, al, keep, pav)
    cv.imwrite(str(out / f'{name}.png'), res, [cv.IMWRITE_PNG_COMPRESSION, 3])
    s = preview / shape[1]
    cv.imwrite(str(out / f'{name}_{preview}.jpg'), cv.resize(res, None, fx=s, fy=s, interpolation=cv.INTER_AREA), [cv.IMWRITE_JPEG_QUALITY, 92])
    cv.imwrite(str(out / f'{name}_paint_layer.png'), lay, [cv.IMWRITE_PNG_COMPRESSION, 3])
    layers = [dict(name='slab', path=str(slab_path)), dict(name='paint', path=f'{name}_paint_layer.png')]
    for nm, a in (('standing_objects', objects), ('wires', wires)):
        if a is None: continue
        rgba = np.dstack([slab, (np.clip(a, 0, 1) * 255).round().astype(np.uint8)])
        cv.imwrite(str(out / f'{name}_{nm}_layer.png'), rgba, [cv.IMWRITE_PNG_COMPRESSION, 3])
        layers.append(dict(name=nm, path=f'{name}_{nm}_layer.png'))
    (out / f'{name}_layers.json').write_text(json.dumps(dict(order='bottom to top', layers=layers, sheet=frame.meta()), indent=1))
    return res, al
