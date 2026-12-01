"""Copy evidenced paint into a removal mask; never synthesize a symbol or text.

Input dict: source_image (immutable BGR8); paint_mask (visible verified binary
paint); optional forbidden (binary). Each segment has id, kind, a 3x3 homography
(native to local rectified), visible source polygons in native pixels, and each
observed strip's rectified axis as two points. Two-sided entries supply two
strips. Pattern entries supply four ordered neighbouring strips delimiting
three contiguous stalls and one independently bounded target axis. A hatch or
crosswalk also requires a visible native outline. Returns (image, changes, flags).
"""
import cv2 as cv
import numpy as np

try:
    from .local_fill import validate
except ImportError:
    from local_fill import validate


def warp(points, homography):
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ homography.T
    if not np.isfinite(q).all() or (np.abs(q[:, 2]) < 1e-6).any():
        raise ValueError('invalid perspective projection')
    return q[:, :2] / q[:, 2:]


def polygon(shape, points):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError('invalid evidence polygon')
    mask = np.zeros(shape, np.uint8)
    cv.fillPoly(mask, [np.int32(np.rint(p))], 1)
    return mask != 0


def _segment(source, visible, allowed, entry):
    H = np.asarray(entry['homography'], dtype=float)
    if H.shape != (3, 3) or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-10:
        raise ValueError('no valid rectification')
    strips = entry['strips']
    pattern = entry.get('rule', 'two_sided') == 'pattern'
    if (pattern and len(strips) != 4) or (not pattern and len(strips) != 2):
        raise ValueError('insufficient visible strips')
    axes = np.asarray([s['axis'] for s in strips], dtype=float)
    if axes.shape != (len(strips), 2, 2) or not np.isfinite(axes).all():
        raise ValueError('invalid visible axes')
    d = axes[:, 1]-axes[:, 0]
    lengths = np.linalg.norm(d, axis=1)
    if min(lengths) < 8:
        raise ValueError('visible axis too short')
    along = d[0]/lengths[0]
    across = np.array([-along[1], along[0]])
    if np.any(np.abs((d@across)/lengths) > .045):
        raise ValueError('visible ends diverge in rectified view')
    pos = axes.mean(axis=1) @ across
    intervals = np.sort(axes @ along, axis=1)
    if pattern:
        gaps = np.diff(pos)
        pitch = float(np.median(gaps))
        if abs(pitch) < 8 or np.max(np.abs(gaps-pitch)) > abs(pitch)*.08:
            raise ValueError('three neighbouring spacings do not agree')
        axis = np.asarray(entry['target_axis'], dtype=float)
        if axis.shape != (2, 2) or not np.isfinite(axis).all():
            raise ValueError('invalid bounded target-axis support')
        offset = float(axis.mean(axis=0)@across)
        if (abs((axis[1]-axis[0])@across) > 2 or
                min(abs(offset-pos[0]+pitch), abs(offset-pos[-1]-pitch)) > abs(pitch)*.08):
            raise ValueError('target is not the adjacent confirmed lattice position')
        lo, hi = np.sort(axis@along)
        if lo < intervals[:, 0].max()-2 or hi > intervals[:, 1].min()+2 or hi <= lo:
            raise ValueError('hidden target extends beyond common observed strip length')
        rule = 'three_confirmed_stalls' if entry['kind'] in ('stall_line','blue_line') else 'three_confirmed_pattern_intervals'
    else:
        if abs(pos[0]-pos[1]) > 2.5:
            raise ValueError('visible ends do not line up in rectified view')
        order = np.argsort(intervals[:, 0]); i, j = order
        lo, hi = intervals[i, 1], intervals[j, 0]
        offset = float(np.mean(pos))
        if hi <= lo:
            raise ValueError('no bounded two-sided gap')
        rule = 'two_sided_aligned'

    xy = [np.column_stack(np.nonzero(visible & polygon(visible.shape, s['polygon'])))[:, ::-1] for s in strips]
    if min(map(len, xy)) < 18:
        raise ValueError('too few verified source paint pixels')
    src_bgr = [source[p[:, 1], p[:, 0]] for p in xy]
    labs = np.stack([np.median(cv.cvtColor(p[None], cv.COLOR_BGR2LAB)[0], axis=0) for p in src_bgr])
    if np.max(np.linalg.norm(labs - labs[0], axis=1)) > 19:
        raise ValueError('visible paint colors disagree')
    if entry['kind']=='blue_line' and min(np.median(p[:, 0].astype(float)-p[:, 2]) for p in src_bgr) < 12:
        raise ValueError('blue paint not verified on source strips')

    rect = [warp(p,H) for p in xy]
    widths = [np.quantile(p@across-o,[.08,.92]) for p,o in zip(rect,pos)]
    half_a, half_b = np.max(np.stack(widths)[:,0]), np.min(np.stack(widths)[:,1])
    if half_b-half_a < .8 or half_b-half_a > 32:
        raise ValueError('observed widths do not agree')

    if entry['kind'] in ('hatch', 'crosswalk'):
        allowed = allowed & polygon(allowed.shape, entry['outline'])
    py, px = np.nonzero(allowed)
    dst = warp(np.c_[px,py], H)
    t, s = dst@along, dst@across-offset
    pick = (t > lo) & (t < hi) & (s >= half_a) & (s <= half_b)
    py, px, t, s = py[pick], px[pick], t[pick], s[pick]
    if not len(px):
        raise ValueError('no eligible destination pixels in the gap')
    if not pattern:
        gap_guard = 5.
        if min(t)-lo > gap_guard or hi-max(t) > gap_guard:
            raise ValueError('anchors do not reach both removal edges')

    # Map texture coordinates back into the observed strip; nearest pixel must
    # belong to the same verified source polygon, otherwise skip it.
    inverse = np.linalg.inv(H)
    selected = np.zeros(len(px), bool)
    sx, sy = np.zeros(len(px), int), np.zeros(len(px), int)
    for k in (range(len(strips)) if pattern else (int(i),int(j))):
        a,b = intervals[k]
        span = min(24., (b-a)-4.)
        st = b-2-np.mod(t-lo,span) if not pattern and k==i else a+2+np.mod(hi-t,span)
        coords = np.rint(warp(st[:,None]*along+(s+pos[k])[:,None]*across, inverse)).astype(int)
        qx,qy = coords.T
        good = (qx>=0)&(qy>=0)&(qy<len(source))&(qx<source.shape[1])&~selected
        indices = np.flatnonzero(good)
        support = polygon(visible.shape, strips[k]['polygon']) & visible
        indices = indices[support[qy[indices],qx[indices]]]
        selected[indices] = True
        sx[indices], sy[indices] = qx[indices], qy[indices]
    if selected.sum()<max(8,.8*len(px)):
        raise ValueError('insufficient source texture coverage')
    px,py,sx,sy = (a[selected] for a in (px,py,sx,sy))
    trace = np.c_[px,py,sx,sy].tolist()
    return py, px, source[sy,sx], {'id':entry['id'], 'kind':entry['kind'], 'rule':rule,
        'confidence':'high_geometry_and_verified_paint', 'pixels':len(trace),
        'pixel_columns':['dst_x','dst_y','source_x','source_y'], 'source_pixels':trace}


def restore_markings(image: np.ndarray, removal_mask: np.ndarray, markings_map: dict):
    """Return repaired BGR8, serializable marking changes, and review flags."""
    validate(image, removal_mask)
    out = image.copy()
    changes, flags = [], list(markings_map.get('flags', []))
    if not removal_mask.any():
        return out, changes, flags
    source = markings_map['source_image']
    paint = markings_map['paint_mask']
    validate(source, paint)
    validate(image, paint)
    forbidden = markings_map.get('forbidden', np.zeros_like(removal_mask))
    validate(image, forbidden)
    allowed = (removal_mask != 0) & (forbidden == 0)
    visible = (paint != 0) & (removal_mask == 0)
    for entry in markings_map.get('segments', []):
        if entry.get('kind') not in ('stall_line','blue_line','hatch','crosswalk'):
            flags.append({'id':entry.get('id'), 'reason':'symbols, text and unclassified markings are never drawn'})
            continue
        if entry.get('rule','two_sided') not in ('two_sided','pattern'):
            flags.append({'id':entry.get('id'), 'reason':'unknown evidence rule'})
            continue
        try:
            support = entry.get('source_label_mask')
            py,px,pixels,detail = _segment(source, visible if support is None else visible & support,
                                           allowed, entry)
        except (KeyError, ValueError, np.linalg.LinAlgError) as err:
            flags.append({'id':entry.get('id'), 'reason':str(err)})
            continue
        out[py,px] = pixels
        allowed[py,px] = False
        changes.append(detail)
    return out, changes, flags
