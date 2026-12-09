"""Stage 1: label every pavement pixel inside the lot.

Evidence comes from the dusk original and the daylight photo together:
vehicle/person instances (YOLO), the existing paint inventory (`lines.wipe`),
the existing ground-feature proposals (`cleanslate.ground_features`) and the
local pavement statistics of both photos. The rules for the known confusions
live here:

* a dark thin line is a crack, a bright or coloured thin line is paint;
* a long straight dark line that crosses the lot and carries on outside it is an overhead wire;
* paint is thin with a steady width, or a flat coloured symbol; a body wider than any line
  (pad, panel, curb, bollard, bumper) is not called paint by shape alone;
* a dark, tall, narrow run (pole) and the body it stands on (base) is a fixture and never paint;
* a shadow is dark pavement joined to its object, at its foot or on the side away from the sun.

There is no semantic segmenter on this machine, so the calls that shape cannot
settle (is this bright body a concrete pad or a painted block; is this object a
fixture or something left on the lot) are settled after the clear stage by
`refine_with_plate`: the plate was drawn by a model told to keep permanent
things and remove the rest, and what it kept at a place is the evidence.
"""
from __future__ import annotations

from pathlib import Path

import cv2 as cv
import numpy as np
from scipy import ndimage as ndi

from . import common as c
from .common import CODE

# Contrast thresholds, in units of the local pavement grain (lightness sigma).
Z_DARK = 2.2        # darker than pavement: crack, stain, shadow
Z_BRIGHT = 1.6      # brighter than pavement: paint candidate
Z_STRUCT = 3.2      # clearly not pavement
CHROMA = 3.5        # colour deviation, in units of the pavement's colour noise


def _reference_frame(im, units: c.Units):
    """Existing detectors are tuned at 5280 px across; hand them that scale."""
    f = 5280.0 / (units.width * units.scale)
    if abs(f - 1) < .02:
        return im, 1.0
    interp = cv.INTER_AREA if f < 1 else cv.INTER_LINEAR
    if im.dtype == bool:
        return cv.resize(im.astype(np.uint8), None, fx=f, fy=f, interpolation=cv.INTER_NEAREST) > 0, f
    return cv.resize(im, None, fx=f, fy=f, interpolation=interp), f


def _back(mask, shape):
    if mask.shape == tuple(shape):
        return mask
    return cv.resize(mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv.INTER_NEAREST) > 0


def vehicle_masks(labels, instances, lot, units: c.Units):
    """Accepted instances that stand on the lot; returns raw mask, grown mask, id table."""
    ok = np.zeros(len(instances) + 1, bool)
    for t in instances:
        frac = t.get('lot_pixels', 0) / max(1, t['pixels'])
        ok[t['id']] = bool(t['accepted'] and frac >= .25)
    raw = ok[labels]
    return raw, c.dilate(raw, units.pm(1.2)), ok


def _nearest(raw):
    """Distance to, and offset from, the nearest object pixel."""
    dist, lab = cv.distanceTransformWithLabels((~raw).astype(np.uint8), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(raw)
    index = np.zeros(int(lab.max()) + 1, np.int64)
    index[lab[ys, xs]] = np.arange(len(ys))
    return dist, lab, index, xs, ys


def sun_direction(raw, P, lot, units: c.Units):
    """Unit vector (dx, dy) pointing from an object to its shadow, from all objects together."""
    reach = units.pm(7)
    if not raw.any():
        return np.array([0.0, 1.0]), dict(pixels=0, confident=False)
    dist, lab, index, xs, ys = _nearest(raw)
    band = (dist > units.pm(.8)) & (dist <= reach) & lot
    dark = band & (P.z < -Z_DARK)
    lit = band & ~dark
    if dark.sum() < 200 or lit.sum() < 200:
        return np.array([0.0, 1.0]), dict(pixels=int(dark.sum()), confident=False)

    def offsets(mask):
        py, px = np.nonzero(mask)
        k = index[lab[py, px]]
        v = np.column_stack((px - xs[k], py - ys[k])).astype(np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-3)

    # Dark pixels are over-represented on the shadow side compared with all band pixels.
    d = offsets(dark).mean(axis=0) - offsets(band).mean(axis=0)
    n = float(np.linalg.norm(d))
    if n < .05:
        return np.array([0.0, 1.0]), dict(pixels=int(dark.sum()), confident=False, bias=round(n, 3))
    return d / n, dict(pixels=int(dark.sum()), confident=True, bias=round(n, 3), direction=[round(float(v), 3) for v in d / n])


def shadows(raw, grown, P, lot, sun, units: c.Units, block):
    """Dark pavement joined to a removed object: at its foot all round, further out only away from the sun.

    A hairline that merely touches the object is a crack, not a shadow, so the
    dark area needs some body. `block` (paint lines, poles) is never shadow.
    """
    if not raw.any():
        return np.zeros_like(raw)
    dist, lab, index, xs, ys = _nearest(raw)
    near = (dist <= units.pm(16)) & lot & ~raw
    py, px = np.nonzero(near)
    k = index[lab[py, px]]
    along = np.zeros(raw.shape, np.float32)
    along[py, px] = (px - xs[k]) * sun[0] + (py - ys[k]) * sun[1]
    dark = near & (P.z < -Z_DARK * .8) & ~block
    body = cv.morphologyEx(dark.astype(np.uint8), cv.MORPH_OPEN, c.ellipse(units.pm(.35))) > 0
    seed = body & ((dist <= units.pm(2.6)) | (along > 0))
    n, cc = cv.connectedComponents((seed | grown).astype(np.uint8), connectivity=8)
    touching = np.zeros(n, bool)
    touching[np.unique(cc[grown])] = True
    touching[0] = False
    out = seed & touching[cc]
    return c.dilate(out, units.pm(.8)) & near & ~block


def paint_evidence(original, daylight, visible, P0, P1, units: c.Units):
    """Existing inventory plus the sign, colour and shape rules.

    Returns the certain paint (thin lines, small coloured symbols), the coloured
    bodies and the plain bright bodies that shape alone cannot settle, and a ledger.
    """
    from ..lines import wipe
    o, f = _reference_frame(original, units)
    d, _ = _reference_frame(daylight, units)
    v, _ = _reference_frame(visible, units)
    inventory = _back(wipe.inventory([o, d], v), visible.shape) & visible
    # Rule: paint is brighter than, or coloured against, the pavement in at least one photo.
    coloured = ((P1.chroma > CHROMA) & (P0.chroma > CHROMA * .7)) | ((P0.chroma > CHROMA) & (P1.chroma > CHROMA * .7))
    bright = (P1.z > Z_BRIGHT) | (P0.z > Z_BRIGHT)
    # A marking that lies in a shadow is no brighter than open pavement, but it is brighter than the shadow
    # right around it.
    L8 = c.u8(P1.L)
    local = (cv.morphologyEx(L8, cv.MORPH_TOPHAT, c.ellipse(units.pm(2.5))).astype(np.float32) > 2.2 * P1.noise) & (P1.z < Z_BRIGHT)
    dark_both = (P1.z < -1.0) & (P0.z < -.5) & ~coloured & ~local
    candidate = (inventory | (coloured & visible & (P1.z > -1.0))) & (bright | coloured | local) & ~dark_both
    candidate = cv.morphologyEx(candidate.astype(np.uint8), cv.MORPH_CLOSE, c.ellipse(1)) > 0
    candidate &= visible
    # Bodies wider than any line: bright (or coloured) in the daylight photo and still there after an opening.
    lit = visible & ((P1.z > Z_BRIGHT) | (P1.chroma > CHROMA * 1.3))
    closed = cv.morphologyEx(lit.astype(np.uint8), cv.MORPH_CLOSE, c.ellipse(units.pm(.4))) > 0
    core = cv.morphologyEx(closed.astype(np.uint8), cv.MORPH_OPEN, c.ellipse(units.pm(1.3))) > 0
    body = c.remove_small(c.dilate(core, units.pm(1.6)) & closed & visible, units.area(12))
    blab, bn = ndi.label(body, structure=np.ones((3, 3)))
    colour_body = np.zeros(bn + 1, bool)
    if bn:
        colour_body[1:] = ndi.mean(P1.chroma, blab, np.arange(1, bn + 1)) > CHROMA * 1.3
    colour_blob = colour_body[blab]
    bright_blob = body & ~colour_blob

    thin_part = candidate & ~c.dilate(body, units.pm(.4))
    lab, n = ndi.label(thin_part, structure=np.ones((3, 3)))
    ledger = dict(inventory_pixels=int(inventory.sum()), bright_bodies=int(bn - colour_body.sum()),
                  coloured_bodies=int(colour_body.sum()), rejected_dark_pixels=int((inventory & dark_both).sum()))
    if not n:
        return thin_part, colour_blob, bright_blob, ledger
    idx = np.arange(1, n + 1)
    area = ndi.sum(thin_part, lab, idx)
    dt = cv.distanceTransform(thin_part.astype(np.uint8), cv.DIST_L2, 5)
    thick = 2 * ndi.maximum(dt, lab, idx)
    length = area / np.maximum(thick, 1)
    chroma = ndi.mean(np.maximum(P1.chroma, P0.chroma), lab, idx)
    zmean = ndi.mean(np.maximum(P1.z, P0.z), lab, idx)
    thin = thick <= units.pm(4.5)
    line = thin & (length >= 2.5 * np.maximum(thick, 2)) & (area >= units.area(.5))
    symbol = (chroma > CHROMA * 1.3) & (area >= units.area(.5)) & (thick <= units.pm(16))
    speck = thin & (area >= units.area(.25)) & (area < units.area(.5)) & ((chroma > CHROMA * 1.3) | (zmean > Z_BRIGHT * 2))
    keep = np.zeros(n + 1, bool)
    keep[1:] = line | symbol | speck
    wide = np.zeros(n + 1, bool)
    wide[1:] = symbol & ~thin               # a coloured blob could also be a bollard or a corral bumper
    colour_blob = colour_blob | wide[lab]
    paint = keep[lab] & ~colour_blob
    ledger.update(components=int(n), lines=int(line.sum()), symbols=int((symbol & ~line).sum()),
                  specks=int((speck & ~line & ~symbol).sum()), rejected_blobs=int((~keep[1:]).sum()))
    return paint, colour_blob, bright_blob, ledger


def _upright(mask, units: c.Units):
    """Parts of a mask that are near-vertical runs, much taller than wide."""
    run = units.pm(11)
    hit = np.zeros_like(mask)
    src = mask.astype(np.uint8)
    for degrees in (-12, -6, 0, 6, 12):
        k = np.zeros((run, run), np.uint8)
        dx = np.tan(np.radians(degrees)) * (run - 1) / 2
        cv.line(k, (int(round(run / 2 - dx)), 0), (int(round(run / 2 + dx)), run - 1), 1, 1)
        hit |= cv.morphologyEx(src, cv.MORPH_OPEN, k) > 0
    out = np.zeros_like(mask)
    for box, m, area in c.components(hit, units.area(1.5)):
        x, y, r, b = box
        rows = m.sum(axis=1)
        width = float(np.median(rows[rows > 0]))
        m = m & (rows <= 2 * width + 2)[:, None]          # a body the run merely touches is not the pole
        height = int(np.count_nonzero(m.any(axis=1)))
        if height >= max(run, 2.5 * width) and width <= units.pm(12):
            out[y:b, x:r] |= m
    return out


def tall_structure(P0, P1, lot, units: c.Units):
    """Poles and posts. Returns (dark poles, light upright runs, all clearly non-pavement pixels).

    A dark pole is dark in both photos: a dark upright sliver that exists only in
    the daylight photo is a sun shadow. A light upright run may be a galvanised
    pole or a painted line seen end-on; shape cannot tell, so it is returned
    separately for the plate to settle.
    """
    strong = lot & ((np.abs(P1.z) > Z_STRUCT) | (np.abs(P0.z) > Z_STRUCT * 1.15) | (P1.chroma > CHROMA * 1.6))
    dark = np.zeros_like(lot)
    for box, m, area in c.components(_upright(lot & (P1.z < -Z_STRUCT), units), 1):
        x, y, r, b = box
        if float((P0.z[y:b, x:r][m] < -1.5).mean()) >= .6:
            dark[y:b, x:r] |= m
    light = _upright(lot & (P1.z > Z_STRUCT) & (P1.chroma < CHROMA * 1.3), units)
    return dark, light, strong


def track_poles(tall, P, lot, units: c.Units):
    """Follow each pole along its own axis across whatever stands behind it.

    A pole in front of a car is still the pole: rows where a narrow dark line of
    the pole's own tone sits on the axis, with something lighter on at least one
    side, are added. A stretch where the line cannot be told from its background
    (a black car) is left to the cleared plate. Returns the grown mask and each
    pole's two end zones.
    """
    out = tall.copy()
    ends = np.zeros_like(tall)
    foot = np.zeros_like(tall)
    h, w = lot.shape
    Lc = P.L
    for box, m, area in c.components(tall, 1):
        x, y, r, b = box
        ys, xs = np.nonzero(m)
        ys, xs = ys + y, xs + x
        slope, offset = np.polyfit(ys, xs, 1) if np.ptp(ys) >= 4 else (0.0, float(np.median(xs)))
        rows = m.sum(axis=1)
        width = max(2.0, float(np.median(rows[rows > 0])))
        half = max(1, int(width / 2 - .5))             # stay inside the pole: its edge pixels carry the background
        side = int(round(width * 1.5)) + 2
        tone = float(np.median(Lc[ys, xs]))
        top, bottom = y, b - 1
        for step, start in ((-1, y - 1), (1, b)):
            hits = []
            yy = start
            while 0 <= yy < h and len(hits) < units.pm(70):
                cx = int(round(slope * yy + offset))
                if cx - side - half < 0 or cx + side + half >= w or not lot[yy, cx]:
                    break
                centre = float(np.median(Lc[yy, cx - half:cx + half + 1]))
                left = float(np.median(Lc[yy, cx - side - half:cx - side + 1]))
                right = float(np.median(Lc[yy, cx + side:cx + side + half + 1]))
                hits.append((yy, cx, abs(centre - tone) < 30 and max(abs(left - centre), abs(right - centre)) > 25))
                yy += step
            run, since = [], 0
            for yy, cx, ok in hits + [(0, 0, False)]:
                if ok:
                    run.append((yy, cx))
                    continue
                if len(run) >= units.pm(1.5):
                    for ry, rx in run:
                        out[ry, rx - half:rx + half + 1] = True
                    top, bottom = min(top, run[0][0], run[-1][0]), max(bottom, run[0][0], run[-1][0])
                    since = 0
                since += len(run) + 1
                run = []
                if since > units.pm(25):
                    break
        reach = units.pm(4)
        for end, target in ((top, ends), (bottom, ends), (bottom, foot)):
            cx = int(round(slope * end + offset))
            target[max(0, end - reach):end + reach + 1, max(0, cx - half - 1):cx + half + 2] = True
    return out & lot, ends & lot, foot & lot


def wires(daylight, lot, units: c.Units):
    """Overhead wires: long, straight, thin lines (dark or light) that cross the lot and carry on outside it.

    Works on the whole frame, because the part outside the outline is what tells
    a wire from a joint or a painted line. Returns a full-frame mask and a ledger.
    """
    k = 2 if units.pm(1) >= 4 else 1
    g = cv.cvtColor(daylight, cv.COLOR_BGR2GRAY)
    if k > 1:
        g = cv.resize(g, None, fx=1 / k, fy=1 / k, interpolation=cv.INTER_AREA)
    g = g.astype(np.float32)
    w1 = max(1.0, units.pm(.9) / k)
    ridge = cv.GaussianBlur(g, (0, 0), w1) - cv.GaussianBlur(g, (0, 0), max(.6, w1 * .25))
    sigma = 1.4826 * float(np.median(np.abs(ridge - np.median(ridge))))
    small_lot = cv.resize(lot.astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv.INTER_NEAREST) > 0
    dist_in = cv.distanceTransform(small_lot.astype(np.uint8), cv.DIST_L2, 5)
    dist_out = cv.distanceTransform((~small_lot).astype(np.uint8), cv.DIST_L2, 5)
    h, w = small_lot.shape
    out = np.zeros(lot.shape, bool)
    ledger = dict(segments=0, wires=0)
    for name, sign in (('dark', 1.0), ('light', -1.0)):
        thin = sign * ridge > max(3.0, 2.2 * sigma)
        thin &= ~(cv.morphologyEx(thin.astype(np.uint8), cv.MORPH_OPEN, c.ellipse(int(np.ceil(w1)) + 1)) > 0)
        segs = cv.HoughLinesP(thin.astype(np.uint8) * 255, 1, np.pi / 900, threshold=max(20, units.pm(22) // k),
                              minLineLength=max(30, units.pm(45) // k), maxLineGap=max(4, units.pm(5) // k))
        if segs is None:
            continue
        s = segs.reshape(-1, 4).astype(np.float32)
        if len(s) > 6000:                               # keep the longest; the chaining below is quadratic
            s = s[np.argsort(-np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]))[:6000]]
        p0, p1 = s[:, :2], s[:, 2:]
        v = p1 - p0
        length = np.linalg.norm(v, axis=1)
        u = v / length[:, None]
        nrm = np.column_stack((-u[:, 1], u[:, 0]))
        mid = (p0 + p1) / 2
        n = len(s)
        parent = np.arange(n)

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        tol, reach = max(1.5, units.pm(.7) / k), units.pm(14) / k
        cosang = np.abs(u @ u.T)
        for pts in (p0, p1, mid):
            d = pts[None, :, :] - p0[:, None, :]                     # [i, j]: point of j relative to segment i
            perp = np.abs(np.einsum('ijk,ik->ij', d, nrm))
            t = np.einsum('ijk,ik->ij', d, u)
            gap = np.maximum(0, np.maximum(-t, t - length[:, None]))
            ok = (cosang > np.cos(np.radians(2.5))) & (perp < tol + .02 * gap) & (gap < reach)
            for i, j in zip(*np.nonzero(np.triu(ok | ok.T, 1))):
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b
        roots = np.array([find(i) for i in range(n)])
        canvas = np.zeros((h, w), np.uint8)
        count = 0
        for root in np.unique(roots):
            members = np.nonzero(roots == root)[0]
            deep_in = deep_out = 0.0
            for i in members:
                m = max(2, int(length[i] // 2))
                xs = np.clip(np.rint(np.linspace(p0[i, 0], p1[i, 0], m)).astype(int), 0, w - 1)
                ys = np.clip(np.rint(np.linspace(p0[i, 1], p1[i, 1], m)).astype(int), 0, h - 1)
                deep_in = max(deep_in, float(dist_in[ys, xs].max()))
                deep_out = max(deep_out, float(dist_out[ys, xs].max()))
            if deep_in >= units.pm(10) / k and deep_out >= units.pm(6) / k and length[members].sum() >= units.pm(80) / k:
                count += 1
                for i in members:
                    cv.line(canvas, tuple(int(round(q)) for q in p0[i]), tuple(int(round(q)) for q in p1[i]), 1,
                            max(1, int(round(units.pm(.6) / k))))
        line = cv.resize(canvas, (lot.shape[1], lot.shape[0]), interpolation=cv.INTER_NEAREST) > 0
        seen = cv.resize(thin.astype(np.uint8), (lot.shape[1], lot.shape[0]), interpolation=cv.INTER_NEAREST) > 0
        found = c.dilate(line, units.pm(.3)) & c.dilate(seen, units.pm(.3))
        out |= found
        ledger['segments'] += int(n)
        ledger['wires'] += count
        ledger[name] = dict(wires=count, pixels=int((found & lot).sum()))
    ledger['pixels'] = int((out & lot).sum())
    return out, ledger


def conditions(P1, P0, open_pavement, units: c.Units):
    """Cracks, joints, patches and stains from local darkness and shape.

    Copied from cleanslate.concrete.conditions and changed: darkness is measured
    in units of the local pavement grain in the daylight photo and must also be
    dark in the dusk original (a daylight-only dark mark is a conversion artefact
    or a sun shadow); sizes are width-relative; a compact, solid, sharply dark
    blob is reported as a cover or grate instead of a stain.
    """
    dark = open_pavement & (P1.z < -Z_DARK) & (P0.z < -.6)
    dark = cv.morphologyEx(dark.astype(np.uint8), cv.MORPH_CLOSE, c.ellipse(1)) > 0
    dark &= open_pavement
    rows = []
    min_line, min_blob = units.area(.55), units.area(1.6)
    for box, mask, area in c.components(dark, min_line):
        x, y, r, b = box
        ys, xs = np.nonzero(mask)
        pts = np.column_stack((xs, ys)).astype(np.float32)
        if len(pts) < 3:
            continue
        ev, vec = np.linalg.eigh(np.cov(pts.T) + np.eye(2) * 1e-3)
        extent = float(np.ptp(pts @ vec[:, -1]))
        linearity = float(ev[-1] / max(.25, ev[0]))
        thickness = area / max(extent, 1.0)
        if extent >= units.pm(3.6) and (thickness < units.pm(1.35) or (linearity > 10 and thickness < units.pm(2.2))):
            typ = 'joint' if extent >= units.pm(8) and linearity > 42 else 'crack'
        elif area >= min_blob:
            inner = cv.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv.BORDER_CONSTANT, borderValue=0) > 0
            ring = mask & ~inner
            edge_z = float(np.median(P1.z[y:b, x:r][ring])) if ring.any() else 0.0
            typ = 'patch' if edge_z < -Z_DARK * 2.1 else 'stain'
            cnt, _ = cv.findContours(mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            cnt = max(cnt, key=cv.contourArea)
            hull = max(1.0, cv.contourArea(cv.convexHull(cnt)))
            (_, (ra, rb), _) = cv.minAreaRect(cnt)
            fill = area / max(1.0, ra * rb)
            aspect = max(ra, rb) / max(1.0, min(ra, rb))
            core_z = float(np.median(P1.z[y:b, x:r][mask]))
            if (area <= units.area(60) and area / hull >= .86 and fill >= .62 and aspect <= 4.5
                    and core_z < -Z_DARK * 2.4 and edge_z < -Z_DARK * 1.5):
                typ = 'cover_or_drain'
        else:
            continue
        rows.append(dict(type=typ, box=[x, y, r, b], mask=mask, pixels=int(area), extent=round(extent, 1)))
    return rows


def ground_fixtures(daylight, lot, vehicles, paint, units: c.Units):
    """Manholes, covers, drains, grates and pads: existing proposals, filled as whole objects."""
    from ..cleanslate import ground_features
    d, f = _reference_frame(daylight, units)
    rows = ground_features.proposals(d, *(_reference_frame(m, units)[0] for m in (lot, vehicles, paint)),
                                     np.zeros(d.shape[:2], bool))
    out = []
    for row in rows:
        poly = (np.asarray(row['polygon'], np.float32) / f)
        m = np.zeros(lot.shape, np.uint8)
        cv.fillPoly(m, [np.rint(poly).astype(np.int32)], 1)
        m = m > 0
        box = c.bbox(m)
        if box is None:
            continue
        frac = (m & (vehicles | ~lot)).sum() / max(1, m.sum())
        if frac > .15:
            continue
        out.append(dict(type=row['type'], box=list(box), polarity=row['polarity'], contrast=row['contrast'],
                        pixels=int(m.sum()), mask=m[c.sl(box)], found_by='proposals'))
    return out


def water(P0, P1, lot, grain0, units: c.Units):
    """Standing water: dark in daylight, but mirror-smooth or sky-bright in the dusk original."""
    dark = lot & (P1.z < -Z_DARK)
    wet = dark & ((grain0 < .55) | (P0.z > 1.0))
    wet = cv.morphologyEx(wet.astype(np.uint8), cv.MORPH_OPEN, c.ellipse(units.pm(.5))) > 0
    wet = c.remove_small(wet, units.area(60))
    if not wet.any():
        return wet
    # Grow through the connected dark area the water sits in (its damp rim).
    n, cc = cv.connectedComponents((c.dilate(dark, units.pm(.4)) & lot).astype(np.uint8), connectivity=8)
    hit = np.zeros(n, bool)
    hit[np.unique(cc[wet])] = True
    hit[0] = False
    grown = hit[cc] & c.dilate(wet, units.pm(9))
    return cv.morphologyEx(grown.astype(np.uint8), cv.MORPH_CLOSE, c.ellipse(units.pm(1.2))) > 0


def local_grain(P, valid, units: c.Units):
    """Fine-grain energy relative to the local pavement's own (1 = like the pavement around it)."""
    hp = P.L - cv.GaussianBlur(P.L, (0, 0), 1.2)
    e = cv.GaussianBlur(hp * hp, (0, 0), units.pm(1.2))
    ref, _ = c.masked_blur(hp * hp, valid, units.pm(14))
    return np.sqrt(e / np.maximum(ref, 1e-3))


def _paint_rows(cm, rows, types, code):
    for row in rows:
        if row['type'] in types:
            x, y, r, b = row['box']
            cm[y:b, x:r][row['mask']] = code


def assemble(L, rows, ground, m: dict):
    """Class map from the evidence masks, lowest precedence first."""
    cm = np.zeros(L.shape, np.uint8)
    cm[L] = CODE['pavement']
    _paint_rows(cm, rows, ('stain',), CODE['stain'])
    _paint_rows(cm, rows, ('patch',), CODE['patch'])
    _paint_rows(cm, rows, ('crack', 'joint'), CODE['crack'])
    for g in ground:
        x, y, r, b = g['box']
        cm[y:b, x:r][g['mask']] = CODE['ground_fixture']
    cm[m['temporary']] = CODE['temporary']
    cm[m['shadow']] = CODE['shadow']
    cm[m['paint']] = CODE['paint']
    cm[m['fixture']] = CODE['fixture']
    cm[m['wire']] = CODE['wire']
    cm[m['pole']] = CODE['fixture']
    cm[m['grown']] = CODE['vehicle']
    cm[~L] = CODE['outside']
    return cm


def build(original, daylight, lot, labels, instances, units: c.Units, work: Path | None = None):
    """Provisional class map, the evidence masks, the condition and ground items and a ledger of counts."""
    h, w = lot.shape
    box = c.bbox(lot, pad=units.pm(30))
    s = c.sl(box)
    o, d, L = original[s], daylight[s], lot[s]
    raw, grown, ok = vehicle_masks(labels[s], instances, L, units)
    P1 = c.Pavement(d, L, units, exclude=grown)
    P0 = c.Pavement(o, L, units, exclude=grown)
    ledger = dict(noise_daylight=round(P1.global_noise, 2), noise_original=round(P0.global_noise, 2),
                  chroma_noise_daylight=round(P1.chroma_noise, 2), vehicles=int(ok.sum()))
    grain0 = local_grain(P0, P0.valid, units)

    visible = L & ~grown
    paint, colour_blob, bright_blob, ledger['paint_rules'] = paint_evidence(o, d, visible, P0, P1, units)
    # A bright line that hugs the outline is the curb or the pavement edge, not a marking.
    rim = c.dilate(~L, units.pm(2.2)) & L
    lab, n = ndi.label(paint, structure=np.ones((3, 3)))
    edge_line = np.zeros_like(L)
    if n:
        idx = np.arange(1, n + 1)
        on_rim = np.zeros(n + 1, bool)
        on_rim[1:] = ndi.mean(rim, lab, idx) >= .6
        edge_line = on_rim[lab]
        paint &= ~edge_line
    ledger['paint_rules']['edge_line_pixels'] = int(edge_line.sum())

    seeds, light_seeds, strong = tall_structure(P0, P1, L & ~raw, units)
    tall, ends, foot = track_poles(seeds, P1, L, units)
    light_pole, _, _ = track_poles(light_seeds, P1, L, units)
    light_pole &= ~tall
    # Poles and bases never come from paint: the tall run, its head, and the body it stands on.
    blob_lab, bn = ndi.label(bright_blob | colour_blob, structure=np.ones((3, 3)))
    touching = np.zeros(bn + 1, bool)
    touching[np.unique(blob_lab[c.dilate(foot, units.pm(1.5))])] = True
    touching[0] = False
    base = (touching[blob_lab] & c.dilate(foot, units.pm(9))) | (c.dilate(ends, units.pm(3)) & strong & ~paint)
    pole = (tall | (base & ~grown)) & L
    # A dark upright sliver hard against a removed object is more likely its side or its shadow than a pole:
    # such a run needs the plate's clear confirmation later.
    near_object = c.dilate(raw, units.pm(3))
    suspect = np.zeros_like(L)
    for bx, mm, area in c.components(pole, 1):
        x, y, r, b = bx
        seed = mm & seeds[y:b, x:r]
        if seed.any() and (near_object[y:b, x:r] & seed).sum() >= .5 * seed.sum():
            suspect[y:b, x:r] |= mm
    ledger['paint_pixels_given_to_fixtures'] = int((paint & pole).sum())
    light_pole &= ~pole
    # Paint found on a pole is the pole's own highlight only if the whole mark lies on it; a line that
    # crosses the pole's place (a marking under a shadow) stays paint and is cut out of the fixture.
    plab, pn = ndi.label(paint, structure=np.ones((3, 3)))
    if pn:
        inside = np.zeros(pn + 1, bool)
        inside[1:] = ndi.mean(pole | light_pole, plab, np.arange(1, pn + 1)) >= .8
        crossing = paint & ~inside[plab]
        pole &= ~c.dilate(crossing, 1)
        light_pole &= ~c.dilate(crossing, 1)
    upright = pole | light_pole
    paint &= ~upright
    colour_blob &= ~upright
    bright_blob &= ~upright
    grown = grown & ~upright
    raw_free = raw & ~upright

    wire_full, ledger['wires'] = wires(daylight, lot, units)
    wire = wire_full[s] & L & ~grown & ~raw_free & ~upright
    near_wire = c.dilate(wire, 1)
    paint &= ~near_wire
    colour_blob &= ~near_wire
    bright_blob &= ~near_wire

    sun, ledger['sun'] = sun_direction(raw, P1, L, units)
    shadow = shadows(raw_free, grown, P1, L, sun, units, c.dilate(paint, 1) | upright | wire) & ~colour_blob & ~bright_blob
    wet = water(P0, P1, L & ~grown, grain0, units) & ~upright & ~shadow

    blobs = colour_blob | bright_blob
    marks = c.dilate(paint | blobs, units.pm(.6))
    blocked = grown | raw_free | shadow | wet | upright | edge_line
    open_pavement = L & ~c.dilate(blocked, units.pm(.9)) & ~marks & ~c.dilate(wire, units.pm(.4))
    found = conditions(P1, P0, open_pavement, units)
    rows = [row for row in found if row['type'] != 'cover_or_drain']
    ground = ground_fixtures(d, L, grown, paint | colour_blob, units)
    ground += [dict(type='cover_or_drain', box=row['box'], polarity=-1, contrast=None, pixels=row['pixels'],
                    mask=row['mask'], found_by='compact dark blob') for row in found if row['type'] == 'cover_or_drain']
    keep = []
    taken = np.zeros_like(L)
    for g in ground:                                  # one item per place; drop what paint, poles or objects cover
        x, y, r, b = g['box']
        g['mask'] = g['mask'] & L[y:b, x:r] & ~(blocked | paint | colour_blob | light_pole)[y:b, x:r]
        if g['mask'].sum() < .6 * g['pixels'] or (taken[y:b, x:r] & g['mask']).sum() > .5 * g['mask'].sum():
            continue
        taken[y:b, x:r] |= g['mask']
        g['pixels'] = int(g['mask'].sum())
        keep.append(g)
    ground = keep
    for i, g in enumerate(ground, 1):
        g['id'] = f'G{i:03d}'

    # Whatever is clearly not pavement and still unexplained is held as a fixture until the plate says otherwise.
    cond_mask = np.zeros_like(L)
    for row in rows:
        x, y, r, b = row['box']
        cond_mask[y:b, x:r] |= row['mask']
    explained = c.dilate(grown | raw_free | shadow | wet | paint | edge_line | blobs | taken | wire, units.pm(.6))
    loose = strong & L & ~explained & ~cond_mask & ~upright
    loose = cv.morphologyEx(loose.astype(np.uint8), cv.MORPH_CLOSE, c.ellipse(units.pm(.5))) > 0
    loose = c.remove_small(loose & L & ~explained & ~upright, units.area(4))

    m = dict(temporary=wet & L, shadow=shadow & L, paint=(paint | blobs | light_pole) & L, fixture=loose | edge_line,
             wire=wire, pole=pole, grown=(grown | raw_free) & L)
    cm = assemble(L, rows, ground, m)

    full = np.zeros((h, w), np.uint8)
    full[s] = cm

    def embed(mask):
        out = np.zeros((h, w), bool)
        out[s] = mask
        return out

    ox, oy = box[0], box[1]
    for row in rows + ground:
        x, y, r, b = row['box']
        row['box'] = [x + ox, y + oy, r + ox, b + oy]
    overhang = np.zeros((h, w), bool)
    overhang[s] = raw & ~L
    masks = dict(vehicle_raw=embed(raw_free & L), vehicle=embed(m['grown']), paint_line=embed(paint & L), edge=embed(edge_line),
                 colour_blob=embed(colour_blob & L), bright_blob=embed(bright_blob & L), pole=embed(pole),
                 pole_suspect=embed(suspect), light_pole=embed(light_pole),
                 loose_fixture=embed(loose), shadow=embed(shadow & L), water=embed(wet & L), wire=embed(wire),
                 strong=embed(strong), overhang=overhang)
    ledger.update(condition={k: sum(1 for row in rows if row['type'] == k) for k in ('crack', 'joint', 'patch', 'stain')},
                  ground_fixtures=len(ground), overhang_pixels=int(overhang.sum()))
    if work is not None:
        work.mkdir(parents=True, exist_ok=True)
        for k, mask in masks.items():
            c.write_mask(work / f'{k}.png', mask)
    return full, masks, rows, ground, ledger


EVIDENCE = ('vehicle_raw', 'vehicle', 'paint_line', 'edge', 'colour_blob', 'bright_blob', 'pole', 'pole_suspect', 'light_pole',
            'loose_fixture', 'shadow',
            'water', 'wire', 'strong', 'overhang')


def retention(daylight, plate, lot, units: c.Units, exclude=None):
    """How much of the daylight photo's departure from plain pavement the plate reproduces, place by place.

    Returns the products needed for a regression slope of plate deviation on
    daylight deviation (lightness and colour together): about 1 where the plate
    kept what the photo shows, about 0 where the plate is plain pavement. The
    plate is tried at a few small shifts so a leftover alignment error of a
    couple of pixels does not read as "removed".
    """
    P1 = c.Pavement(daylight, lot, units, exclude=exclude)
    Pp = c.Pavement(plate, lot, units, exclude=exclude)
    sigma = max(1.0, units.pm(.35))
    blur = lambda x: cv.GaussianBlur(x, (0, 0), sigma)
    v = [blur(P1.residual), blur(P1.da), blur(P1.db)]
    p = [blur(Pp.residual), blur(Pp.da), blur(Pp.db)]
    den = sum(a * a for a in v)
    step = max(1, units.pm(.4))
    nums, hues = [], []
    for dx, dy in ((0, 0), (step, 0), (-step, 0), (0, step), (0, -step)):
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        moved = [cv.warpAffine(b, M, (b.shape[1], b.shape[0]), borderMode=cv.BORDER_REPLICATE) for b in p]
        nums.append(sum(a * b for a, b in zip(v, moved)))
        hues.append(v[1] * moved[1] + v[2] * moved[2])
    return nums, den, P1, Pp, hues, v[1] * v[1] + v[2] * v[2]


def vote(mask, nums, den, cell: int):
    """Per chunk (a component cut into cells): the retention slope. NaN outside the mask."""
    out = np.full(mask.shape, np.nan, np.float32)
    if not mask.any():
        return out
    lab, _ = ndi.label(mask, structure=np.ones((3, 3)))
    ys, xs = np.nonzero(mask)
    key = lab[ys, xs].astype(np.int64) * 4_000_000 + (ys // cell) * 2000 + (xs // cell)
    _, inv = np.unique(key, return_inverse=True)
    d = np.bincount(inv, weights=den[ys, xs])
    best = np.full(len(d), -np.inf)
    for num in nums:
        best = np.maximum(best, np.bincount(inv, weights=num[ys, xs]))
    out[ys, xs] = (best / np.maximum(d, 1e-3))[inv]
    return out


def chunk_any(mask, flag, cell: int):
    """Pixels of `mask` whose chunk (component cut into cells) contains a flagged pixel."""
    out = np.zeros(mask.shape, bool)
    if not mask.any():
        return out
    lab, _ = ndi.label(mask, structure=np.ones((3, 3)))
    ys, xs = np.nonzero(mask)
    key = lab[ys, xs].astype(np.int64) * 4_000_000 + (ys // cell) * 2000 + (xs // cell)
    _, inv = np.unique(key, return_inverse=True)
    out[ys, xs] = (np.bincount(inv, weights=flag[ys, xs].astype(np.float64)) > 0)[inv]
    return out


def refine_with_plate(lot, masks, rows, ground, daylight, plate, units: c.Units, drop=None, keep=None, drop_sure=None,
                      keep_sure=None, fixture_sure=None):
    """Final class map: settle what shape could not, using what the cleared plate kept.

    * a loose object the plate kept is a fixture; one it removed was temporary;
    * a coloured body the plate kept is a fixture (bollard, bumper, hydrant); removed, it was a paint symbol;
    * a plain bright body the plate kept is a pad or panel (a curb or island if it meets the lot edge);
      removed, it was a painted block;
    * a large dark blob, or one beside a removed object, that the plate removed was water, a shadow or a
      spill, not pavement condition;
    * vehicles, shadows, thin paint lines, poles, wires, cracks and joints keep their stage-1 class whatever
      the plate did (a plate that left paint behind must not turn that paint into a fixture).

    `drop` and `keep` are places a review pointed at: a condition mark or small loose fixture mostly inside
    `drop` counts as temporary; a condition mark or loose object mostly inside `keep` is kept whatever the
    plate did. The `_sure` masks are the operator's own boxes: `drop_sure` (lines there are paint),
    `keep_sure` (a ground fixture there is real and is kept whole) and `fixture_sure` (an upright fixture
    there is real, whatever the plate did and whatever marking touches it).
    """
    box = c.bbox(lot, pad=units.pm(30))
    s = c.sl(box)
    L = lot[s]
    M = {k: masks[k][s] for k in EVIDENCE}
    ox, oy = box[0], box[1]
    FS = None if fixture_sure is None or not fixture_sure.any() else fixture_sure[s]

    def local(items):
        out = []
        for row in items:
            x, y, r, b = row['box']
            out.append({**row, 'box': [x - ox, y - oy, r - ox, b - oy]})
        return out

    rows, ground = local(rows), local(ground)
    removed = M['vehicle'] | M['shadow'] | M['water']
    nums, den, P1, Pp, hues, hue_den = retention(daylight[s], plate[s], L, units, exclude=removed)
    cell = units.pm(9)
    report = {}

    v = vote(M['loose_fixture'], nums, den, cell)
    # A loose piece that touches a removed object is part of it or of its shadow (mirror, wheel, load);
    # a real fixture standing that close is left to the plate's own copy.
    touching = chunk_any(M['loose_fixture'], c.dilate(removed, units.pm(1.2)), cell)
    loose_kept = M['loose_fixture'] & (v >= .35) & ~touching
    loose_gone = M['loose_fixture'] & ~loose_kept
    report['loose_objects'] = dict(pixels=int(M['loose_fixture'].sum()), kept_by_plate=int(loose_kept.sum()),
                                   removed_by_plate=int(loose_gone.sum()))

    # A coloured body is kept only where the plate shows the same colour there (a blue line over a kept
    # shadow is still a blue line), judged in small cells.
    v = vote(M['colour_blob'], hues, hue_den, units.pm(4))
    colour_kept = M['colour_blob'] & (v >= .4)
    report['coloured_bodies'] = dict(pixels=int(M['colour_blob'].sum()), kept_by_plate=int(colour_kept.sum()))

    whole = np.zeros_like(L)
    v = np.full(L.shape, np.nan, np.float32)
    for bx, mm, area in c.components(M['bright_blob'], 1):          # one decision per bright body
        x, y, r, b = bx
        sub = np.s_[y:b, x:r]
        d = float(den[sub][mm].sum())
        v[sub][mm] = max(float(n[sub][mm].sum()) for n in nums) / max(d, 1e-3)
    bright_kept = M['bright_blob'] & (v >= .5)
    edge = c.dilate(~L, units.pm(.8))
    pads = []
    curb = np.zeros_like(L)
    for bx, mm, area in c.components(bright_kept, units.area(12)):
        x, y, r, b = bx
        if (edge[y:b, x:r] & mm).any():
            curb[y:b, x:r] |= mm
            continue
        filled = ndi.binary_fill_holes(mm) & L[y:b, x:r] & ~(M['vehicle'] | M['pole'])[y:b, x:r]
        pads.append(dict(type='concrete_pad', box=[x, y, r, b], polarity=1, contrast=None, pixels=int(filled.sum()),
                         mask=filled, found_by='bright body kept by the plate'))
        whole[y:b, x:r] |= filled
    report['bright_bodies'] = dict(pixels=int(M['bright_blob'].sum()), pads=len(pads), curb_or_island_pixels=int(curb.sum()),
                                   painted_block_pixels=int((M['bright_blob'] & ~bright_kept).sum()))

    # One decision per upright run. A dark pole the plate clearly kept is a fixture; one it clearly removed
    # was the side of a vehicle or a shadow; in between, the plate's own drawing is left as it is. A light
    # run is a pole only if the plate clearly kept it; otherwise it was a painted line seen end-on.
    pole = np.zeros_like(L)
    pole_gone = np.zeros_like(L)
    light_kept = np.zeros_like(L)
    counts = dict(dark=0, dark_kept=0, dark_removed=0, light=0, light_kept=0)
    for key in ('pole', 'light_pole'):
        for bx, mm, area in c.components(M[key], 1):
            x, y, r, b = bx
            sub = np.s_[y:b, x:r]
            ratio = max(float(n[sub][mm].sum()) for n in nums) / max(float(den[sub][mm].sum()), 1e-3)
            if FS is not None and (FS[sub] & mm).sum() >= .5 * area:
                ratio = 1.0                                 # the operator says this upright thing is a fixture
            if key == 'light_pole':
                counts['light'] += 1
                if ratio >= .6:
                    light_kept[sub] |= mm
                    counts['light_kept'] += 1
                continue
            counts['dark'] += 1
            if ratio >= (.6 if (M['pole_suspect'][sub] & mm).any() else .5):
                pole[sub] |= mm
                counts['dark_kept'] += 1
            elif ratio < .25:
                pole_gone[sub] |= mm
                counts['dark_removed'] += 1
    pole |= light_kept
    report['upright_runs'] = counts

    temporary = M['water'] | loose_gone | pole_gone
    paint = M['paint_line'] | (M['colour_blob'] & ~colour_kept) | (M['bright_blob'] & ~bright_kept) | (M['light_pole'] & ~light_kept)
    fixture = loose_kept | colour_kept | curb | M['edge']

    # Dark marks the plate removed: water, a spill or the shadow of something that left. A blob goes if it
    # is large or beside something removed; a thin line goes only if it runs along something removed (the
    # rim of a puddle), never a crack out in the open.
    kept_rows, dropped, trimmed = list(rows), [], 0
    D = None if drop is None or not drop.any() else drop[s]
    K = None if keep is None or not keep.any() else keep[s]
    DS = None if drop_sure is None or not drop_sure.any() else drop_sure[s]
    # Is the plate itself dark at the mark (in the daylight photo's own grain units)?
    plate_dark = c.dilate(cv.GaussianBlur(Pp.residual, (0, 0), 1) / P1.noise < -1.3, units.pm(.4))
    gone_marks = (M['colour_blob'] & ~colour_kept) | (M['bright_blob'] & ~bright_kept)
    for _ in range(8):
        beside = c.dilate(M['vehicle'] | M['shadow'] | temporary | gone_marks, units.pm(4))
        again, before = [], trimmed
        for row in kept_rows:
            x, y, r, b = row['box']
            mm = row['mask']
            sub = np.s_[y:b, x:r]
            # The operator's own removal box beats a reviewer's keep box (the operator looked at the mark itself).
            sure = DS is not None and (DS[sub] & mm).sum() >= .5 * max(1, mm.sum())
            if K is not None and not sure and (K[sub] & mm).sum() >= .5 * max(1, mm.sum()):
                again.append(row)
                continue
            if D is not None and (D[sub] & mm).sum() >= .5 * max(1, mm.sum()):
                temporary[sub] |= mm
                dropped.append(dict(type=row['type'], box=[x + ox, y + oy, r + ox, b + oy], pixels=row['pixels'],
                                    reason='a review pointed at it'))
                continue
            if 'plate_retention' not in row:
                row['plate_retention'] = round(max(float(n[sub][mm].sum()) for n in nums) / max(float(den[sub][mm].sum()), 1e-3), 3)
                row['plate_dark_fraction'] = round(float((plate_dark[sub] & mm).sum() / max(1, mm.sum())), 3)
            near = float((beside[sub] & mm).sum() / max(1, mm.sum()))
            blob = row['type'] in ('patch', 'stain')
            removed_by_plate = row['plate_retention'] < .25 or row['plate_dark_fraction'] < .35
            # A mark that hugs something removed and that the plate kept at well under its strength was part
            # of it (the fringe of a puddle, the edge of a shadow); the plate's own faint copy stays.
            weakened = near >= .5 and row['plate_retention'] < .6
            if weakened or (removed_by_plate and ((blob and (row['pixels'] >= units.area(30) or near > 0)) or (not blob and near >= .5))):
                temporary[sub] |= mm
                dropped.append(dict(type=row['type'], box=[x + ox, y + oy, r + ox, b + oy], pixels=row['pixels'],
                                    plate_retention=row['plate_retention']))
                continue
            if near >= (.01 if blob else .5) and row['plate_dark_fraction'] < .8 and not row.get('trimmed'):
                # Part real, part gone (a curb's shadow line with a puddle hanging off it): keep what the plate kept.
                keep = mm & c.dilate(plate_dark, units.pm(.6))[sub]
                temporary[sub] |= mm & ~keep
                trimmed += int((mm & ~keep).sum())
                row = {**row, 'mask': keep, 'pixels': int(keep.sum()), 'trimmed': True}
                if row['pixels'] < units.area(.55):
                    continue
            again.append(row)
        done = len(again) == len(kept_rows) and trimmed == before
        kept_rows = again
        if done:
            break
    report['dark_marks_removed_by_plate'] = dropped
    report['dark_mark_pixels_trimmed'] = trimmed

    # A proposal that sits on a pad found here is the same object.
    ground = [g for g in ground if (whole[g['box'][1]:g['box'][3], g['box'][0]:g['box'][2]] & g['mask']).sum() < .5 * g['mask'].sum()]
    ground = ground + pads
    for i, g in enumerate(ground, 1):
        g['id'] = f'G{i:03d}'

    if DS is not None:
        # A "pad" the operator's removal box mostly covers is a leftover (a bright cable across a removed car
        # read as a pad kept by the plate, pasting the car's shadow back around it), unless the operator also
        # says a ground fixture stands there.
        KS0 = None if keep_sure is None or not keep_sure.any() else keep_sure[s]
        false_pads = []
        for g in ground:
            x, y, r, b = g['box']
            n = max(1, g['mask'].sum())
            if (DS[y:b, x:r] & g['mask']).sum() >= .5 * n and not (KS0 is not None and (KS0[y:b, x:r] & g['mask']).sum() >= .5 * n):
                false_pads.append(g)
                whole[y:b, x:r] &= ~g['mask']
                temporary[y:b, x:r] |= g['mask']
        ground = [g for g in ground if not any(g is f for f in false_pads)]
        report['ground_fixtures_an_operator_called_a_leftover'] = [
            dict(id=g.get('id'), box=[g['box'][0] + ox, g['box'][1] + oy, g['box'][2] + ox, g['box'][3] + oy], pixels=int(g['mask'].sum()))
            for g in false_pads]
    lab_d = cv.cvtColor(cv.GaussianBlur(daylight[s], (0, 0), 1), cv.COLOR_BGR2LAB).astype(np.float32)
    lab_p = cv.cvtColor(cv.GaussianBlur(plate[s], (0, 0), 1), cv.COLOR_BGR2LAB).astype(np.float32)
    lighter = (lab_d[..., 0] - lab_p[..., 0]) > 2.5 * P1.global_noise
    tinted = np.hypot(lab_d[..., 1] - lab_p[..., 1], lab_d[..., 2] - lab_p[..., 2]) > 4.0 * P1.chroma_noise
    # A marking that crosses a kept fixture's place (a line under a sign's shadow): there the photo is
    # lighter or more coloured than the plate, which kept the fixture and removed the line.
    # Only a mark that carries on as paint outside the fixture counts (a pole tinted by a car's glow does not).
    cand = c.remove_small((fixture | pole) & L & (lighter | tinted), units.area(.3))
    outside_paint = c.dilate(paint & ~(fixture | pole), units.pm(1.2))
    n, cc = cv.connectedComponents(cand.astype(np.uint8), connectivity=8)
    hit = np.zeros(n, bool)
    hit[np.unique(cc[cand & outside_paint])] = True
    hit[0] = False
    crossing = hit[cc]
    if FS is not None:
        # A tinted post that touches a tinted marking reads as that marking crossing a fixture when the plate
        # dropped the post. Where the operator says a fixture stands, nothing is cut out of it.
        report['fixture_pixels_an_operator_kept_from_the_marking_rule'] = int((crossing & FS).sum())
        crossing = crossing & ~FS
    # A kept dark area that markings cut through in many places (the shadow of a sign over a painted zone)
    # is left to the plate's own drawing of it: pasting the photo back around the cuts would leave it ragged.
    plain = np.zeros_like(L)
    for bx, mm, area in c.components(fixture | pole, 1):
        x, y, r, b = bx
        if (crossing[y:b, x:r] & mm).sum() >= .15 * area:
            plain[y:b, x:r] |= mm
    paint = paint | (crossing & ~plain)
    fixture = fixture & ~crossing & ~plain
    pole = pole & ~crossing & ~plain
    report['marking_pixels_cut_out_of_fixtures'] = int((crossing & ~plain).sum())
    report['fixture_pixels_left_to_the_plate'] = int(plain.sum())

    # An upright kept fixture carries on in front of a removed object (a pole across a parked car): follow its
    # axis through the removed zone for as long as the photo shows the fixture's own colour there and the plate
    # shows the same thing at the same place. Those pixels are the fixture, not the vehicle.
    front = np.zeros_like(L)
    zone = c.dilate(M['vehicle'] | M['shadow'] | temporary, units.pm(1.0)) & L
    tol_l, tol_c = max(18.0, 4 * P1.global_noise), max(10.0, 5 * P1.chroma_noise)
    hh, ww = L.shape
    for bx, mm, area in c.components(_upright((fixture | pole) & L, units), 1):
        x, y, r, b = bx
        ys, xs = np.nonzero(mm)
        ys, xs = ys + y, xs + x
        slope, offset = np.polyfit(ys, xs, 1) if np.ptp(ys) >= 4 else (0.0, float(np.median(xs)))
        rows_w = mm.sum(axis=1)
        half = max(1, int(float(np.median(rows_w[rows_w > 0])) / 2))
        colour = np.median(lab_d[ys, xs], axis=0)
        for step, start in ((-1, y - 1), (1, b)):
            yy, miss = start, 0
            while 0 <= yy < hh:
                cx = int(round(slope * yy + offset))
                if cx - half < 0 or cx + half >= ww or not zone[yy, cx]:
                    break
                band = np.s_[yy, cx - half:cx + half + 1]
                seen, drawn = np.median(lab_d[band], axis=0), np.median(lab_p[band], axis=0)
                ok = abs(seen[0] - colour[0]) < tol_l and np.hypot(*(seen[1:] - colour[1:])) < tol_c and \
                    abs(seen[0] - drawn[0]) < .8 * tol_l and np.hypot(*(seen[1:] - drawn[1:])) < .9 * tol_c
                if ok:
                    front[band] = True
                    miss = 0
                else:
                    miss += 1
                    if miss > units.pm(3):
                        break
                yy += step
    front = c.remove_small(front & zone, units.area(.8))
    pole = pole | front
    report['fixture_pixels_in_front_of_removed_objects'] = int(front.sum())

    if K is not None:
        # A loose object the plate removed that a review says is real and missing (a drain cover the clear wiped).
        # Only a dark, untinted object qualifies: a piece of marking is lighter or tinted and never comes back.
        back = np.zeros_like(L)
        for bx, mm, area in c.components(M['loose_fixture'] & temporary, 1):
            x, y, r, b = bx
            dark = np.median(P1.z[y:b, x:r][mm]) < -Z_DARK and np.median(P1.chroma[y:b, x:r][mm]) < CHROMA
            if dark and (K[y:b, x:r] & mm).sum() >= .5 * area:
                back[y:b, x:r] |= mm
        fixture = fixture | back
        temporary = temporary & ~back
        report['loose_object_pixels_kept_by_review'] = int(back.sum())

    saved = np.zeros_like(L)
    if keep_sure is not None and keep_sure.any():
        # A ground fixture the operator says is real and missing (a flat cover the map took for a spill and the
        # clear wiped): its own pixels are neither temporary nor paint, so the condition stage puts it back whole.
        KS = keep_sure[s]
        grown_pixels = 0
        for g in ground:
            x, y, r, b = g['box']
            if (KS[y:b, x:r] & g['mask']).sum() < .5 * max(1, g['mask'].sum()):
                continue
            body = np.zeros_like(L)
            body[y:b, x:r] = g['mask']
            if g.get('polarity', 0) > 0 and body.sum() >= units.area(12):
                # A light pad of two tones: the map holds its brightest part, the rest sits between the pad
                # and the pavement in lightness and was left to the plate. Inside the operator's box the pad
                # takes in everything joined to it that is clearly lighter than the pavement around the box,
                # except thin lines (a marking that ends on the pad) and anything brighter than the pad itself.
                ring = c.dilate(KS, units.pm(6)) & ~c.dilate(KS, units.pm(1)) & P1.valid
                if ring.sum() >= units.area(4):
                    light = lab_d[..., 0]
                    pave, top = float(np.median(light[ring])), float(np.median(light[body]))
                    if top - pave >= 3.0 * P1.global_noise:
                        like = KS & L & (light >= pave + .4 * (top - pave)) & (light <= top + .3 * (top - pave)) & \
                            ~c.dilate(M['paint_line'], 1) & ~(M['vehicle'] | M['pole'])
                        if DS is not None:              # line ends the operator called paint stay out of the pad
                            like = like & ~c.dilate(M['wire'] & DS, 1)
                        like = c.dilate(c.erode(like, units.pm(1.0)), units.pm(1.0)) & KS & L
                        n, cc = cv.connectedComponents((like | body).astype(np.uint8), connectivity=8)
                        joined = np.zeros(n, bool)
                        joined[np.unique(cc[body])] = True
                        joined[0] = False
                        grown = joined[cc]
                        grown_pixels += int((grown & ~body).sum())
                        body = grown
                        gx, gy, gr, gb = c.bbox(body)
                        g.update(box=[gx, gy, gr, gb], mask=body[gy:gb, gx:gr].copy(), pixels=int(body.sum()),
                                 found_by=f"{g.get('found_by', 'proposals')}; grown inside an operator box")
            saved |= body
        temporary = temporary & ~saved
        paint = paint & ~saved
        whole = whole | saved
        report['ground_fixture_pixels_an_operator_kept'] = int(saved.sum())
        report['pad_pixels_grown_inside_an_operator_box'] = grown_pixels

    if D is not None:
        # An edge line or a small loose fixture a review called a leftover (the wet rim of a puddle along a curb).
        gone = M['edge'] & fixture & D
        for bx, mm, area in c.components(fixture & ~M['edge'], 1):
            x, y, r, b = bx
            if area < units.area(120) and (D[y:b, x:r] & mm).sum() >= .8 * area:
                gone[y:b, x:r] |= mm
        if FS is not None:
            gone = gone & ~FS
        fixture = fixture & ~gone
        temporary = temporary | gone
        report['fixture_pixels_dropped_by_review'] = int(gone.sum())

    # A hatched marking can read as a bundle of wires: many straight thin lines side by side. A large patch of
    # "wires" packed that closely, which the plate replaced with much plainer pavement than the photo shows,
    # was a marking. Wires the plate kept, sparse wires and small tangles stay wires.
    k = 2 * units.pm(4.5) + 1
    share = lambda mask: cv.blur(mask.astype(np.float32), (k, k))
    packed = share(M['wire']) >= .25
    busy_plate, busy_photo = share(np.abs(Pp.z) > Z_DARK), share(np.abs(P1.z) > Z_DARK)
    seed = M['wire'] & packed & (np.nan_to_num(vote(M['wire'], nums, den, cell), nan=1.0) < .3) & (busy_plate < .4 * busy_photo)
    marking = c.remove_small(M['wire'] & packed & c.dilate(seed, units.pm(1.5)) & (busy_plate < .55 * busy_photo), units.area(60))
    if D is not None:
        # Where a review pointed at leftover paint, a light or tinted "wire" the plate did not keep was a
        # marking too (paint is never dark; a dark wire there stays).
        kept_by_plate = np.nan_to_num(vote(M['wire'], nums, den, cell), nan=1.0) >= .5
        light = M['wire'] & D & ((P1.z > Z_BRIGHT) | (P1.chroma > CHROMA)) & ~kept_by_plate
        pointed = M['wire'] & D & c.dilate(light, units.pm(.6)) & ~kept_by_plate
        if drop_sure is not None and drop_sure.any():
            # The operator looked at the place and called its lines paint: every "wire" pixel in that box is a
            # marking, whatever its tone and whatever the plate did (lines in shade next to a dark object are
            # not light against the pavement around them).
            pointed = pointed | (M['wire'] & drop_sure[s])
        report['wire_pixels_a_review_called_paint'] = int((pointed & ~marking).sum())
        marking = marking | pointed
    marking = marking & ~saved                        # the edges inside a pad the operator kept are not paint
    paint = paint | marking
    report['wire_pixels_that_were_a_marking'] = int(marking.sum())

    m = dict(temporary=temporary & L, shadow=M['shadow'] & ~front, paint=paint & L & ~whole, fixture=fixture & L,
             wire=M['wire'] & ~marking, pole=pole, grown=M['vehicle'] & ~front)
    cm = assemble(L, kept_rows, ground, m)
    if drop_sure is not None and drop_sure.any():
        # A line that ends on a pad is as bright as the pad and fuses with it. Where the operator called paint,
        # the thin sticks standing out of a ground fixture's body are those line ends.
        pad_body = cm == CODE['ground_fixture']
        sticks = pad_body & drop_sure[s] & ~c.dilate(c.erode(pad_body, units.pm(1.0)), units.pm(1.0) + 1)
        # A wider tab on the pad's edge is a line end too when it touches a line of the photo (the blurred end
        # of a hatch bar is as light as the pad); a tab that touches no line is the pad's own corner.
        tabs = pad_body & drop_sure[s] & ~c.dilate(c.erode(pad_body, units.pm(2.0)), units.pm(2.0) + 1) & ~sticks
        n, cc = cv.connectedComponents(tabs.astype(np.uint8), connectivity=8)
        hit = np.zeros(n, bool)
        hit[np.unique(cc[tabs & c.dilate(M['wire'] | M['paint_line'], units.pm(.6))])] = True
        hit[0] = False
        sticks = sticks | hit[cc]
        cm[sticks] = CODE['paint']
        report['pad_edge_pixels_an_operator_called_paint'] = int(sticks.sum())
    vv = vote(M['vehicle_raw'], nums, den, units.pm(30))
    report['vehicle_pixels_the_plate_kept'] = int((M['vehicle_raw'] & (vv >= .6)).sum())

    # A marking that carries on across the outline goes with its in-lot part: just outside the lot, where the
    # photo is lighter or more coloured than the plate and the plate reads as this lot's own pavement.
    band = c.dilate(L, units.pm(14)) & ~L
    tone = [c.masked_blur(lab_p[..., i], Pp.valid, units.pm(10)) for i in range(3)]
    like = (tone[0][1] > .02) & (np.abs(lab_p[..., 0] - tone[0][0]) < 3.0 * P1.global_noise) & \
           (np.hypot(lab_p[..., 1] - tone[1][0], lab_p[..., 2] - tone[2][0]) < 4.0 * P1.chroma_noise)
    # Paint is never darker than the pavement it lies on: a dark thing just beyond the outline is an object or
    # its shadow standing outside the lot, and the overhang must not cut through it.
    darker = (lab_p[..., 0] - lab_d[..., 0]) > 2.5 * P1.global_noise
    paint_over = c.remove_small(band & (lighter | tinted) & ~darker & like, units.area(.5))
    report['paint_pixels_beyond_outline'] = int(paint_over.sum())

    full = np.zeros(lot.shape, np.uint8)
    full[s] = cm
    beyond = np.zeros(lot.shape, bool)
    beyond[s] = paint_over
    report['_paint_beyond'] = beyond

    def back(items):
        for row in items:
            x, y, r, b = row['box']
            row['box'] = [x + ox, y + oy, r + ox, b + oy]
        return items

    return full, back(kept_rows), back(ground), report


def score(class_map, lot, refs: dict) -> dict:
    """Agreement of the automatic map with optional reference masks (never used to build the map)."""
    out = {}

    def prf(pred, ref):
        pred, ref = pred & lot, ref & lot
        tp = int((pred & ref).sum())
        return dict(reference_pixels=int(ref.sum()), map_pixels=int(pred.sum()),
                    recall=round(tp / max(1, int(ref.sum())), 4), precision=round(tp / max(1, int(pred.sum())), 4),
                    iou=round(tp / max(1, int((pred | ref).sum())), 4))

    if refs.get('objects') is not None:
        out['objects_vs_vehicle'] = prf(class_map == CODE['vehicle'], refs['objects'])
        out['objects_vs_all_temporary'] = prf(np.isin(class_map, c.TEMPORARY), refs['objects'])
    if refs.get('keep') is not None:
        out['keep_vs_fixture_and_wire'] = prf(np.isin(class_map, c.KEPT), refs['keep'])
        k = refs['keep'] & lot
        out['keep_pixels_by_map_class'] = {c.NAME[int(v)]: int(n) for v, n in zip(*np.unique(class_map[k], return_counts=True))}
    if refs.get('paint') is not None:
        out['paint_vs_paint'] = prf(class_map == CODE['paint'], refs['paint'])
    if refs.get('features'):
        rows = []
        for f in refs['features']:
            x, y, r, b = f['box']
            view = class_map[y:b, x:r]
            n = max(1, view.size)
            rows.append(dict(id=f['id'], type=f['type'], verified=bool(f.get('verified')), box=f['box'],
                             ground_fixture_fraction=round(float((view == CODE['ground_fixture']).sum() / n), 3),
                             kept_or_condition_fraction=round(float(np.isin(view, (CODE['ground_fixture'], CODE['fixture'], *c.CONDITION)).sum() / n), 3)))
        out['features'] = rows
        ver = [q for q in rows if q['verified']]
        out['verified_features_found'] = f"{sum(q['ground_fixture_fraction'] >= .3 for q in ver)}/{len(ver)}"
    return out
