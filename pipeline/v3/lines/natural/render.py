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
           frame=None, name='render', preview=2048, log=print, look=None, photo=None, cls_map=None,
           pavement_ground=False, line_keep=None, hard=None):
    """Draw `marks` on the slab. objects/wires: float32 0-1 alpha (on top of paint). Writes files under `out`.

    look: a `visibility.Look` (preset and visibility switch). None keeps the RE-087 renderer: `worn` picks its worn
    or flat look. With visibility on, `photo` (the raw photo, BGR, same frame) is where the real paint's contrast is
    measured for the distance compensation, and `cls_map` (slab class map, optional) keeps samples off vehicles,
    shadows, temporary objects and fixtures.

    pavement_ground (RE-090 switch): the paint may go on the lot outline plus the class map's ground classes plus open
    pavement beyond them under the placed marks (`surface`), instead of the lot outline only; needs `photo` and
    `cls_map`. The lot outline stays the reference for light and for the visibility measurements, so the switch only
    changes where paint may show. Refused mark pieces are written to `{name}_refused.json`."""
    from . import visibility as vis
    lk = look or vis.look('worn' if worn else 'fresh', visibility=False)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    slab = cv.imread(str(slab_path)); shape = slab.shape
    if hard is not None and hard.shape != shape[:2]:
        raise ValueError('hard mask and slab must share the same native photo frame')
    pav = pavement_mask(lot, extra_pavement)
    frame = frame or Frame.around(ground, pav, .05)
    log(f'sheet {frame.w}x{frame.h} px at {frame.res:.3f} ft/px; look {lk.meta()}')
    receipt = dict(look=lk.meta())
    keep = cv.GaussianBlur(pav.astype(np.float32), (0, 0), .7)
    if line_keep is not None:
        from ..line_keep import restore_ground
        if pavement_ground or extra_pavement is not None:
            raise ValueError('line keep requires the shared ground decision, not a second pavement mask')
        retained = restore_ground(lot, line_keep['ground'])
        # Retain the original edge weights inside the common ground. Explicitly refused pixels cannot leak paint.
        keep[retained & ~pav] = 1.
        keep[~retained] = 0.
    if objects is not None: keep *= 1 - np.clip(objects, 0, 1)
    if wires is not None: keep *= 1 - np.clip(wires, 0, 1)
    min_px = ppf = ground_bands = None
    if lk.visibility:
        if lk.compensate and photo is None:
            raise ValueError('visibility on needs the raw photo (contrast compensation is measured on its paint)')
        lo, hi = ground.ppf_map(shape); ppf = np.sqrt(lo * hi); del lo, hi
        ground_bands = vis.edge_softness(cv.cvtColor(slab, cv.COLOR_BGR2GRAY), pav, ppf)
        min_px = vis.min_width_px(ground_bands, lk.width_scale)
        receipt['min_width'] = dict(rule='width_scale x 2.355 x measured photo blur sigma, by ground resolution',
                                    width_scale=lk.width_scale,
                                    table=[(round(b['ppf_mid'], 2), round(float(min_px(b['ppf_mid'])), 2)) for b in ground_bands])
        log(f"minimum photo width by ground resolution: {receipt['min_width']['table']}")
    if lk.visibility and lk.once:
        marks, receipt['once'] = vis.once(marks)
        log(f"each line once: {len(receipt['once']['pairs'])} doubled pairs, {len(receipt['once']['merged'])} marks trimmed")
    stats = {}
    al = sheet.alphas(frame, ground, marks, shape, look=lk, stats=stats, min_px=min_px)
    if stats:
        receipt['min_width'].update({k: round(v, 2) if isinstance(v, float) else v for k, v in stats.items()})
    if pavement_ground:
        if photo is None or cls_map is None:
            raise ValueError('pavement_ground needs the raw photo and the slab class map')
        from . import surface
        original_keep = keep
        footprint = np.clip(sum(al.values()), 0, 1) > .02 if al else np.zeros(shape[:2], bool)
        lo, hi = ground.ppf_map(shape); gppf = np.sqrt(lo * hi); del lo, hi
        base = surface.base_ground(lot, cls_map) | pav
        gmask, ginfo, gkind = surface.extend(footprint, base, photo, cls_map, gppf, objects, wires)
        keep = cv.GaussianBlur(gmask.astype(np.float32), (0, 0), .7)
        if objects is not None: keep *= 1 - np.clip(objects, 0, 1)
        if wires is not None: keep *= 1 - np.clip(wires, 0, 1)
        # The switch may extend paint under marks beyond the old lot; preserve old compositing weights on its base.
        keep[pav] = original_keep[pav]
        rows = surface.refused(marks, ground, gmask, shape, objects, wires, gkind)
        receipt['pavement_ground'] = surface.summary(rows, ginfo)
        (out / f'{name}_refused.json').write_text(json.dumps(dict(summary=receipt['pavement_ground'], rows=rows), indent=1))
        log(f"pavement_ground: +{ginfo['kept']} px of ground beyond the lot; refused pieces {receipt['pavement_ground']['by_reason']}")
        del footprint, gppf, gkind
    if hard is not None:
        keep[hard > 0] = 0.
    gain = None
    if lk.visibility:
        if lk.soften and al:
            cover = np.clip(sum(al.values()), 0, 1)
            paint_bands = vis.edge_softness(cover * 255., pav, ppf)
            table = vis.added_blur(ground_bands, paint_bands)
            sig = vis.sigma_map(ppf, table)
            al = {c: vis.soften(a, sig) for c, a in al.items()}
            receipt['softness'] = dict(photo=ground_bands, paint=paint_bands, added=table)
            log(f'softness: photo {[(round(b["ppf_mid"], 1), b["sigma_px"] and round(b["sigma_px"], 2)) for b in ground_bands]}'
                f' paint {[(round(b["ppf_mid"], 1), b["sigma_px"] and round(b["sigma_px"], 2)) for b in paint_bands]} added {[(round(a, 1), round(b, 2)) for a, b in table]}')
            del cover, sig
        table = []
        if lk.compensate:
            pre, _ = paint.compose(slab, al, keep, pav, opacity=lk.opacity)
            smp = vis.contrast_samples(marks, ground, shape)
            valid = pav & (keep > .9)
            if cls_map is not None:
                from ...slab.common import CODE
                valid &= ~np.isin(cls_map, [CODE[c] for c in ('vehicle', 'shadow', 'temporary', 'fixture', 'wire')])
            blur = vis.sigma_map(smp['ppf'][None], [(b['ppf_mid'], b['sigma_px']) for b in ground_bands if b['sigma_px']])[0]
            pc = vis.contrast_at(photo, smp, blur, valid)
            rc = vis.contrast_at(pre, smp, blur, valid)
            band = vis.bands_of(smp['ppf'], ground_bands)
            table, comp = vis.compensation(pc, rc, band, ground_bands, lk.max_lift)
            receipt['compensation'] = dict(comp, table=table, samples=int(len(pc)))
            log(f'distance compensation: {[(round(a, 1), round(b, 2)) for a, b in table]}')
            del pre
        gain = vis.gain_map(ppf, table, lk.boost)
        receipt['contrast'] = dict(boost=lk.boost, max_lift=lk.max_lift)
        del ppf
    res, lay = paint.compose(slab, al, keep, pav, opacity=lk.opacity, gain=gain)
    if line_keep is not None:
        from ..line_keep import painter_cuts
        cuts = painter_cuts(marks, ground, retained, lay, objects, wires)
        (out / f'{name}_cuts.json').write_text(json.dumps(dict(placement=line_keep['placement'], painter=cuts), indent=1))
        receipt['line_keep'] = {k: v for k, v in cuts.items() if k != 'cuts'}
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
    doc = dict(order='bottom to top', layers=layers, sheet=frame.meta())
    if look is not None or pavement_ground or line_keep is not None:
        doc['render'] = receipt
    (out / f'{name}_layers.json').write_text(json.dumps(doc, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    return res, al
