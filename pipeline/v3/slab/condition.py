"""Stage 3: put the real condition back from the daylight photo, with paint and temporary pixels excluded.

Cracks, joints, patches and stains come back as feathered daylight pixels over
the cleared plate. Manholes, pads, grates and drains come back as whole
objects. Nothing is copied from a pixel the map called paint or temporary, so
areas that were under a vehicle stay clean pavement and no crack is invented.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np

from . import common as c
from .common import CODE

TYPES = ('crack', 'joint', 'patch', 'stain')


def layers(base, cleared, class_map, rows, units: c.Units):
    """Daylight pixels per condition type, matched to the plate by a ring gain.

    Copied from cleanslate.concrete.condition_layers and changed: radii are
    width-relative; the exclusion comes from the class map (paint and every
    temporary class, grown slightly) instead of an optional mask; only a dark
    crack or joint core may cross a marking; items that lose most of their
    pixels to the exclusion are dropped whole and counted.
    """
    h, w = class_map.shape
    forbidden = np.isin(class_map, (CODE['paint'], *c.TEMPORARY))
    forbidden_grown = c.dilate(forbidden, units.pm(.4))
    lot = class_map != CODE['outside']
    kept = np.isin(class_map, (*c.KEPT, CODE['ground_fixture']))
    feature = np.isin(class_map, c.CONDITION)
    ring_ok = lot & ~forbidden_grown & ~kept & ~feature
    out = {k: (np.zeros_like(base), np.zeros((h, w), np.uint8)) for k in TYPES}
    pad = units.pm(3.6)
    grow, feather = units.pm(.4), units.pm(.6)
    ledger = []
    for i, row in enumerate(rows, 1):
        typ = row['type']
        if typ not in TYPES:
            continue
        x, y, r, b = row['box']
        l, t, a, z = max(0, x - pad), max(0, y - pad), min(w, r + pad), min(h, b + pad)
        s = np.s_[t:z, l:a]
        m = np.zeros((z - t, a - l), bool)
        m[y - t:b - t, x - l:r - l] = row['mask']
        dm = c.dilate(m, grow)
        ring = c.dilate(m, units.pm(3.2)) & ~c.dilate(m, units.pm(1.0)) & ring_ok[s]
        gain = np.ones(3, np.float32)
        if ring.sum() >= 20:
            gain = np.clip(np.median(cleared[s][ring], axis=0) / np.maximum(24, np.median(base[s][ring], axis=0)), .75, 1.33)
        alpha = c.inward(dm, feather)
        alpha[~lot[s]] = 0
        alpha[kept[s]] = 0
        core = m if typ in ('crack', 'joint') else np.zeros_like(m)
        blocked = (forbidden_grown[s] & ~core) | (forbidden[s] & np.isin(class_map[s], c.TEMPORARY))
        before = int((alpha > 0).sum())
        alpha[blocked] = 0
        after = int((alpha > 0).sum())
        state = 'restored'
        if after < .35 * before:
            alpha[:] = 0
            state = 'dropped: mostly on paint or a temporary area'
        canvas, total = out[typ]
        update = alpha > total[s]
        canvas[s][update] = c.u8(base[s][update] * gain)
        total[s][update] = alpha[update]
        ledger.append(dict(id=i, type=typ, box=row['box'], pixels=row['pixels'], state=state,
                           alpha_pixels=after, excluded_pixels=before - after, gain=[round(float(g), 3) for g in gain]))
    return out, ledger


def box_layer(base, cleared, class_map, boxes, units: c.Units, holes=None):
    """Daylight detail put back inside places a review said had lost real condition.

    Inside each box, on pavement and condition classes only and well clear of paint and removed objects, the
    layer carries the daylight photo's fine detail on the plate's own broad tone (photo x blurred plate /
    blurred photo), with a soft edge, so the box does not show as a patch. `holes` (places a review called a
    leftover) are never restored. Condition is darker than the pavement around it and paint is lighter or
    tinted, so detail that would come back clearly lighter or more coloured than the frame is left out: a
    marking the map missed must not return through a restore.
    """
    h, w = class_map.shape
    rgb = np.zeros_like(base)
    alpha = np.zeros((h, w), np.uint8)
    allowed = np.isin(class_map, (CODE['pavement'], *c.CONDITION))
    allowed &= ~c.dilate(np.isin(class_map, (CODE['paint'], *c.TEMPORARY)), units.pm(1.2))
    allowed &= ~c.dilate(np.isin(class_map, (*c.KEPT, CODE['ground_fixture'])), units.pm(.6))
    if holes is not None:
        allowed &= ~holes
    pad, sigma = units.pm(24), float(units.pm(12))     # broad enough that a stain keeps its own contrast
    ledger = []
    for row in boxes:
        x0, y0, x1, y1 = row['box']
        l, t, r, b = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        s = np.s_[t:b, l:r]
        m = np.zeros((b - t, r - l), bool)
        m[max(0, y0 - t):y1 - t, max(0, x0 - l):x1 - l] = True
        m &= allowed[s]
        if m.sum() < units.area(.5):
            ledger.append(dict(box=row['box'], state='nothing to restore: the box is on paint, a removed object or a fixture', alpha_pixels=0))
            continue
        ok = allowed[s]
        low = lambda im: np.dstack([c.masked_blur(im[s][..., i].astype(np.float32), ok, sigma)[0] for i in range(3)])
        px = c.u8(base[s].astype(np.float32) * np.clip(low(cleared) / np.maximum(low(base), 16), .7, 1.4))
        lab = lambda im: cv.GaussianBlur(cv.cvtColor(np.ascontiguousarray(im), cv.COLOR_BGR2LAB).astype(np.float32),
                                         (0, 0), max(1.0, units.pm(.25)))
        d = lab(px) - lab(cleared[s])
        tint = np.hypot(d[..., 1], d[..., 2])
        spread = lambda v: 1.4826 * float(np.median(np.abs(v[ok] - np.median(v[ok])))) if ok.any() else 2.0
        paintlike = (d[..., 0] > max(6.0, 3.0 * spread(d[..., 0]))) | (tint > max(6.0, float(np.median(tint[ok])) + 4.0 * spread(tint)))
        refused = m & c.dilate(paintlike & m, units.pm(.4))
        m &= ~refused
        a = c.inward(m, units.pm(1.6))
        update = a > alpha[s]
        rgb[s][update] = px[update]
        alpha[s][update] = a[update]
        ledger.append(dict(box=row['box'], state='restored', alpha_pixels=int((a > 0).sum()),
                           lighter_or_tinted_pixels_left_out=int(refused.sum()), note=row.get('note', '')[:120]))
    return (rgb, alpha), ledger


def ground_layers(base, cleared, class_map, ground, units: c.Units):
    """Whole ground fixtures from the daylight photo (ring-gain matched, soft edge)."""
    h, w = class_map.shape
    lot = class_map != CODE['outside']
    forbidden = np.isin(class_map, (CODE['paint'], *c.TEMPORARY))
    canvas, total = np.zeros_like(base), np.zeros((h, w), np.uint8)
    pad = units.pm(3.6)
    ledger = []
    for g in ground:
        x, y, r, b = g['box']
        l, t, a, z = max(0, x - pad), max(0, y - pad), min(w, r + pad), min(h, b + pad)
        s = np.s_[t:z, l:a]
        m = np.zeros((z - t, a - l), bool)
        m[y - t:b - t, x - l:r - l] = g['mask']
        hidden = float((m & forbidden[s]).sum() / max(1, m.sum()))
        ring = c.dilate(m, units.pm(2.7)) & ~c.dilate(m, units.pm(1.0)) & lot[s] & ~forbidden[s]
        state = 'restored whole'
        if hidden > .40 or ring.sum() < 20:
            state = f'not restored: {hidden:.0%} hidden by paint or a temporary object'
            ledger.append(dict(id=g['id'], type=g['type'], box=g['box'], pixels=g['pixels'], state=state))
            continue
        gain = np.clip(np.median(cleared[s][ring], axis=0) / np.maximum(1, np.median(base[s][ring], axis=0)), .85, 1.15)
        alpha = cv.GaussianBlur(c.dilate(m, units.pm(.4)).astype(np.float32), (0, 0), max(1.0, units.pm(.4)))
        alpha[m] = 1
        alpha[forbidden[s] | ~lot[s]] = 0
        alpha = c.u8(alpha * 255)
        update = alpha > total[s]
        canvas[s][update] = c.u8(base[s][update] * gain)
        total[s][update] = alpha[update]
        if hidden > 0:
            state = f'restored, {hidden:.0%} left to the plate where paint or an object covered it'
        ledger.append(dict(id=g['id'], type=g['type'], box=g['box'], pixels=g['pixels'], state=state,
                           gain=[round(float(v), 3) for v in gain]))
    return (canvas, total), ledger


def fixture_layer(base, class_map, units: c.Units, sure=None):
    """Kept fixtures and wires, exact daylight pixels, with a narrow halo of the daylight photo's own
    clean pavement so the plate's softer copy of the same fixture cannot show beside it.

    `sure` marks places where the operator says a fixture stands in front of a removed object and the plate
    has no drawing of it: there the photo's pixels are used whatever surrounds them.
    """
    kept = np.isin(class_map, c.KEPT)
    removed = np.isin(class_map, c.TEMPORARY)
    sure = np.zeros(class_map.shape, bool) if sure is None else sure
    # A wire seen against a removed object carries that object's colour along its edges: there the plate's own
    # drawing of the wire is used, not the photo's.
    kept &= ~((class_map == CODE['wire']) & c.dilate(removed, units.pm(1.5)) & ~sure)
    # A fixture standing in front of a removed object (a lamp pole across a parked truck) is mapped there only
    # in fragments, each edged with the object's colour, while the plate drew the whole fixture in that place.
    # Where most of the surroundings were removed the plate's drawing is used, not the photo's fragments.
    k = 2 * units.pm(4) + 1
    kept &= ~((class_map == CODE['fixture']) & (cv.blur(removed.astype(np.float32), (k, k)) >= .5) & ~sure)
    # A kept speck of a few pixels is the rim of something the map removed (a dark run first taken for a pole
    # and then dropped but for a pixel). Left in, it would paste a blob of the photo around itself.
    kept = c.remove_small(kept, units.area(.5))
    clean = np.isin(class_map, (CODE['pavement'], *c.CONDITION, CODE['ground_fixture']))
    halo = c.dilate(kept, units.pm(1.3)) & clean
    d = cv.distanceTransform((~kept).astype(np.uint8), cv.DIST_L2, 5)
    ramp = np.clip(1 - (d - units.pm(.5)) / max(1, units.pm(.8)), 0, 1)
    alpha = np.where(kept, 1.0, np.where(halo, ramp, 0.0)).astype(np.float32)
    return base, c.u8(alpha * 255)


def presence(base, slab, mask, ring):
    """Is a daylight feature still visible in the slab? Signed contrast retention plus structural agreement."""
    if mask.sum() < 6 or ring.sum() < 8:
        return dict(ratio=None, correlation=None, present=False)
    g = cv.cvtColor(base, cv.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    k = cv.cvtColor(slab, cv.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    a = float(np.median(g[mask]) - np.median(g[ring]))
    b = float(np.median(k[mask]) - np.median(k[ring]))
    support = c.dilate(mask, 2)
    hp = lambda im: (im - cv.GaussianBlur(im, (0, 0), 2))[support]
    p, q = hp(g), hp(k)
    ncc = float(np.dot(p, q) / max(np.linalg.norm(p) * np.linalg.norm(q), .01))
    ratio = b / a if abs(a) >= 4 else None
    ok = ncc >= .50 and (ratio is None or ratio >= .50)
    return dict(ratio=round(ratio, 3) if ratio is not None else None, correlation=round(ncc, 3), present=bool(ok))


def count_present(base, slab, class_map, rows, ground, units: c.Units):
    """Count every condition item and ground fixture found in the daylight photo and still present in a slab."""
    h, w = class_map.shape
    pad = units.pm(3.2)
    kept_feature = np.isin(class_map, (*c.CONDITION, CODE['ground_fixture'], *c.KEPT))
    forbidden = np.isin(class_map, (CODE['paint'], *c.TEMPORARY))
    table = {}
    missing = []
    items = [(row['type'], row['box'], row['mask'], f"C{i:04d}") for i, row in enumerate(rows, 1) if row['type'] in TYPES]
    items += [('ground_fixture', g['box'], g['mask'], g['id']) for g in ground]
    for typ, (x, y, r, b), mask, ident in items:
        l, t, a, z = max(0, x - pad), max(0, y - pad), min(w, r + pad), min(h, b + pad)
        s = np.s_[t:z, l:a]
        m = np.zeros((z - t, a - l), bool)
        m[y - t:b - t, x - l:r - l] = mask
        ring = c.dilate(m, units.pm(2.7)) & ~c.dilate(m, units.pm(.9)) & ~kept_feature[s] & ~forbidden[s]
        obs = presence(base[s], slab[s], m, ring)
        row = table.setdefault(typ, dict(found=0, present=0))
        row['found'] += 1
        row['present'] += int(obs['present'])
        if not obs['present']:
            missing.append(dict(id=ident, type=typ, box=[x, y, r, b], **obs))
    return table, missing
