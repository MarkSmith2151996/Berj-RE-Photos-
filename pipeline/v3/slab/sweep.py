"""Stage 4: screen the whole lot for leftovers and repair them with nearby same-depth pavement.

Two screens run over every pavement pixel that is not a kept fixture or a
restored condition item:

* the existing paint screen (`lines.wipe.scan`), unchanged, with the map's
  classes deciding what it may touch;
* a support screen: any structure in the slab (dark, bright or coloured
  against the local pavement) must be backed by real structure at the same
  place in the daylight photo, outside paint and temporary areas. Anything
  else is a leftover: paint, a vehicle ghost, a shadow remnant, a smear, a
  seam or an invented mark.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np

from . import common as c
from .common import CODE
from .mapping import CHROMA, Z_DARK, _back, _reference_frame

KINDS = ('paint', 'vehicle_ghost', 'shadow', 'temporary', 'seam', 'smear')


def _hysteresis(weak, strong, minimum):
    n, cc = cv.connectedComponents(weak.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(weak)
    hit = np.zeros(n, bool)
    hit[np.unique(cc[strong & weak])] = True
    hit[0] = False
    return c.remove_small(hit[cc], minimum)


def screen(slab, daylight, class_map, units: c.Units, seams=None, force=None, protect_extra=None):
    """Return {kind: mask} of actionable leftovers, the mask of pixels a repair may touch, and a count ledger.

    In a place where something was removed the plate is the only source, and it
    may rightly have drawn the part of a fixture that stood behind or in front of
    the removed object (a pole, a wire, a curb). A body there counts as a
    leftover unless it is joined to a kept fixture or to what lies outside the
    outline, directly or along an upright run; thin lines there are left alone.
    Cracks do not anchor anything.
    """
    from ..lines import wipe
    lot = class_map != CODE['outside']
    box = c.bbox(lot, pad=units.pm(6))
    s = c.sl(box)
    cm = class_map[s]
    L = lot[s]
    kept = np.isin(cm, (*c.KEPT, CODE['ground_fixture']))
    cond = np.isin(cm, c.CONDITION)
    protect = c.dilate(kept | cond, units.pm(.5))
    permit = c.erode(L, units.pm(2.4)) & ~protect        # the outline is not trusted to the pixel
    if protect_extra is not None:                        # places a review said the sweep had damaged...
        keep_out = protect_extra[s]
        if force is not None:                            # ...unless a later review pointed at a leftover there
            keep_out = keep_out & ~force[s]
        permit &= ~keep_out
    forbidden = np.isin(cm, (CODE['paint'], *c.TEMPORARY))
    removed = np.isin(cm, c.TEMPORARY)
    Ps = c.Pavement(slab[s], L, units, exclude=c.dilate(kept, units.pm(.6)))
    Pv = c.Pavement(daylight[s], L, units, exclude=c.dilate(forbidden | kept, units.pm(.8)))
    # Whatever dark line the daylight photo shows where nothing was removed is real (a wire, a crack), mapped
    # or not; neither it nor the strip of pavement between two such lines is a leftover.
    witness = (Pv.z < -Z_DARK) & L & ~c.dilate(removed, units.pm(.7))
    permit &= ~c.dilate(witness, units.pm(1.0))
    real = L & ~c.dilate(forbidden, units.pm(.7))
    tol = units.pm(.8)
    # Paint is never dark: a dark line the daylight photo shows inside a paint zone (a crack or a wire
    # crossing a marking) is real. Only where an object stood is the photo no witness at all.
    support_dark = c.dilate((Pv.z < -1.2) & L & ~c.dilate(removed, units.pm(.7)), tol)
    support_bright = c.dilate((Pv.z > 1.0) & real, tol)
    support_colour = c.dilate((Pv.chroma > CHROMA * .7) & real, tol)
    minimum = units.area(.45)
    dark = _hysteresis((Ps.z < -Z_DARK) & permit & ~support_dark, Ps.z < np.where(removed, -2.8, -3.4), minimum)
    bright = _hysteresis((Ps.z > 1.8) & permit & ~support_bright, Ps.z > 3.0, minimum)
    colour = _hysteresis((Ps.chroma > CHROMA) & permit & ~support_colour, Ps.chroma > CHROMA * 1.45, minimum)
    unsupported = dark | bright | colour

    # Anchoring inside removed zones.
    zone = c.dilate(removed, units.pm(1.0)) & L
    structure = ((np.abs(Ps.z) > Z_DARK * .8) | (Ps.chroma > CHROMA * .8)) & (L | c.dilate(L, units.pm(1.0)))
    structure = cv.morphologyEx(structure.astype(np.uint8), cv.MORPH_CLOSE, c.ellipse(1)) > 0
    body = cv.morphologyEx(structure.astype(np.uint8), cv.MORPH_OPEN, c.ellipse(units.pm(.9))) > 0
    thin = structure & ~body
    fixture = np.isin(cm, c.KEPT)

    def joined(mask, anchor):
        n, cc = cv.connectedComponents(mask.astype(np.uint8), connectivity=8)
        hit = np.zeros(n, bool)
        hit[np.unique(cc[anchor & mask])] = True
        hit[0] = False
        return hit[cc]

    # A thin line where something was removed is left alone: it is nearly always a wire the plate carried
    # across, and erasing a wire is worse than leaving a hairline (the review can still point at one).
    # A body is kept if it is joined to a kept fixture or to what lies outside the outline, directly or along
    # an upright run (a lamp head on the part of its pole that crosses a removed car). Wires and other slanted
    # lines do not carry the link, or every ghost under a wire would be kept.
    from .mapping import _upright
    upright = _upright(structure & c.dilate(zone, units.pm(2)), units)
    link = c.dilate(body, 1) | c.dilate(upright, 1) | c.dilate(fixture, 2) | ~L
    anchored = thin | (joined(link, c.dilate(fixture, 2) | ~L) & (c.dilate(body, 1) | c.dilate(upright, 1)))
    anchored = c.dilate(anchored, 1) & zone
    unsupported &= ~anchored

    # Existing paint screen, at the scale it was tuned for.
    old_paint = cm == CODE['paint']
    ref, f = _reference_frame(slab[s], units)
    scan = wipe.scan(ref, _reference_frame(L, units)[0], _reference_frame(old_paint, units)[0],
                     np.zeros(ref.shape[:2], bool), white_ribbons=True)
    scan = _back(scan, L.shape) & L & ((Ps.z > .5) | (Ps.chroma > CHROMA * .8))     # paint is never dark
    scan_protected = scan & ~permit
    # A screen hit the daylight photo backs with real non-paint structure is condition, not paint.
    scan_backed = scan & permit & (support_bright | support_colour | support_dark) & ~c.dilate(old_paint, units.pm(.8))
    scan_action = scan & permit & ~scan_backed & ~anchored

    target = (unsupported | scan_action) & permit
    if force is not None:                               # places a reviewer pointed at
        target |= force[s] & permit & structure
    seam_zone = np.zeros_like(L) if seams is None else c.dilate(seams[s], units.pm(1.6))
    zones = (
        ('paint', c.dilate(old_paint, units.pm(1.0))),
        ('vehicle_ghost', cm == CODE['vehicle']),
        ('shadow', cm == CODE['shadow']),
        ('temporary', cm == CODE['temporary']),
        ('seam', seam_zone),
    )
    remaining = target.copy()
    kinds = {}
    for name, where in zones:
        # A leftover takes the label of the zone most of it sits in.
        m = np.zeros_like(target)
        for bx, mm, area in c.components(remaining, 1):
            x, y, r, b = bx
            if (where[y:b, x:r] & mm).sum() >= .3 * area:
                m[y:b, x:r] |= mm
        kinds[name] = m
        remaining &= ~m
    kinds['smear'] = remaining

    def full(m):
        out = np.zeros(lot.shape, bool)
        out[s] = m
        return out

    ledger = dict(scanned_pixels=int(permit.sum()),
                  paint_screen=dict(candidates=int(scan.sum()), on_kept_or_condition_or_edge=int(scan_protected.sum()),
                                    backed_by_daylight_condition=int(scan_backed.sum()), actionable=int(scan_action.sum())),
                  support_screen=dict(dark=int(dark.sum()), bright=int(bright.sum()), coloured=int(colour.sum())),
                  anchored_to_kept_fixture=int(anchored.sum()),
                  actionable_pixels=int(target.sum()),
                  by_kind={k: int(v.sum()) for k, v in kinds.items()},
                  components={k: int(cv.connectedComponents(v.astype(np.uint8))[0] - 1) for k, v in kinds.items()})
    return {k: full(v) for k, v in kinds.items()}, full(permit), ledger


def repair(im, targets, allowed, dirty, units: c.Units):
    """Replace target pixels with a tone-matched patch from clean pavement at the same depth.

    Copied from lines.wipe.wipe and changed: targets are given (no internal
    screen), offsets and chunk sizes are width-relative and reach further for
    larger leftovers, same-row donors are preferred, and a chunk with no clean
    donor is left alone and reported instead of being smeared.
    """
    unit = units.pm
    target = c.dilate(targets, unit(.8)) & allowed
    unsafe = c.dilate(target, unit(.6)) | ~allowed | dirty
    h, w = target.shape
    total = np.zeros((h, w, 3), np.float32)       # donors are cross-faded where neighbouring chunks meet
    weight = np.zeros((h, w), np.float32)
    offsets = [(dx, dy) for d in map(unit, (2, 3.4, 5.5, 8, 12, 20, 30, 44, 64))
               for dx, dy in ((d, 0), (-d, 0), (d, d // 4), (-d, -d // 4), (d, -d // 4), (-d, d // 4), (0, d // 2), (0, -d // 2))]
    depths = cv.distanceTransform(target.astype(np.uint8), cv.DIST_L2, 5)
    side, pad = unit(18), unit(1.2)
    n, labels, stats, _ = cv.connectedComponentsWithStats(target.astype(np.uint8), connectivity=8)
    ledger = []
    for k in range(1, n):
        x, y, bw, bh, _ = (int(v) for v in stats[k])
        for z in range(y, y + bh, side):
            for u in range(x, x + bw, side):
                cw, ch = min(side, x + bw - u), min(side, y + bh - z)
                cell = labels[z:z + ch, u:u + cw] == k
                if not cell.any():
                    continue
                a, b, c2, d = max(0, u - pad), max(0, z - pad), min(w, u + cw + pad), min(h, z + ch + pad)
                s = np.s_[b:d, a:c2]
                m = labels[s] == k                      # this leftover inside the padded window
                ring = c.dilate(m, unit(1.0)) & ~unsafe[s]
                source = im[s].astype(np.float32)
                best = None
                for dx, dy in offsets:
                    if a + dx < 0 or c2 + dx > w or b + dy < 0 or d + dy > h:
                        continue
                    t = np.s_[b + dy:d + dy, a + dx:c2 + dx]
                    bad = unsafe[t]
                    valid = ring & ~bad
                    if bad[m].any() or valid.sum() < 12:
                        continue
                    patch = im[t].astype(np.float32)
                    error = (source - patch)[valid][::max(1, int(valid.sum()) // 160)]
                    tone = np.median(error, axis=0)
                    score = np.mean(np.abs(error - tone)) + .26 * np.max(np.abs(tone)) + .05 * abs(dy) + .006 * abs(dx)
                    if best is None or score < best[0]:
                        best = (score, patch + tone, dx, dy)
                if best is None:
                    ledger.append(dict(box=[u, z, u + cw, z + ch], donor_shift=None, pixels=int(cell.sum())))
                    continue
                _, patch, dx, dy = best
                # Full weight in the chunk's core, falling off across the padding it shares with its neighbours.
                wy = np.clip((np.minimum(np.arange(d - b), np.arange(d - b)[::-1]) + .5) / (2 * pad), .02, 1)
                wx = np.clip((np.minimum(np.arange(c2 - a), np.arange(c2 - a)[::-1]) + .5) / (2 * pad), .02, 1)
                wgt = np.outer(wy, wx).astype(np.float32) * m
                total[s] += patch * wgt[..., None]
                weight[s] += wgt
                ledger.append(dict(box=[u, z, u + cw, z + ch], donor_shift=[dx, dy], pixels=int(cell.sum())))
    done = weight > 1e-4
    donor = c.u8(total / np.maximum(weight, 1e-4)[..., None])
    opacity = np.where(done, np.rint(255 * np.clip(depths / unit(.6), 0, 1)), 0).astype(np.uint8)
    out = im.copy()
    out[done] = c.blend(im, donor, opacity)[done]
    return out, opacity, ledger


def run(slab, daylight, class_map, units: c.Units, *, passes: int = 3, seams=None, force=None, protect=None, progress=None):
    """Screen, repair, screen again; repeat while the count keeps falling (at most `passes`)."""
    kinds, permit, first = screen(slab, daylight, class_map, units, seams, force, protect)
    report = dict(before=first, passes=[])
    current, count = slab, first['actionable_pixels']
    lot = class_map != CODE['outside']
    protected = np.isin(class_map, (*c.KEPT, CODE['ground_fixture'], *c.CONDITION))
    for i in range(passes):
        if count == 0:
            break
        target = np.zeros_like(permit)
        for m in kinds.values():
            target |= m
        fixed, opacity, patches = repair(current, target, permit, c.dilate(protected, units.pm(.6)) | c.dilate(target, units.pm(1.2)), units)
        again, _, ledger = screen(fixed, daylight, class_map, units, seams, force, protect)
        row = dict(index=i + 1, repaired_pixels=int(np.count_nonzero(opacity)), chunks=len(patches),
                   chunks_without_clean_donor=sum(1 for p in patches if p['donor_shift'] is None),
                   after=ledger)
        report['passes'].append(row)
        if progress:
            progress(f'pass {i + 1}: {count} -> {ledger["actionable_pixels"]} actionable px')
        if ledger['actionable_pixels'] >= count:
            row['kept'] = False        # no improvement: discard this pass
            break
        row['kept'] = True
        current, kinds, count = fixed, again, ledger['actionable_pixels']
    report['after_pixels'] = count
    report['after_by_kind'] = {k: int(v.sum()) for k, v in kinds.items()}
    changed = np.any(current != slab, axis=2) & lot
    return current, changed, kinds, report
