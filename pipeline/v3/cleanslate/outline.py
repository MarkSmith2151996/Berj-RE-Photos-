"""Native supervised pavement segmentation and typed-boundary QA."""
import cv2 as cv
import numpy as np

from .concrete import dilate


def polygon(shape, points, origin=(0, 0)):
    out = np.zeros(shape, np.uint8)
    cv.fillPoly(out, [np.asarray(points, np.int32)-origin], 1)
    return out.astype(bool)


def rim(mask):
    return mask & ~cv.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def trace_outline(src, seed, zones, grass):
    """Replace seed labels in reviewed zones, snapping curb labels to coherent native edges.

    Building-side traces are authoritative pixel annotations: never snap them to a
    nearby vehicle or an inner roof edge. Inset applies only to curb/grass traces.
    """
    lot = seed.copy()
    gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
    for zone in zones:
        fence = polygon(seed.shape, zone['window'])
        seg = np.zeros_like(seed)
        for p in zone.get('pavement', []):
            seg |= polygon(seed.shape, p)
        for p in zone.get('islands', []):
            seg &= ~polygon(seed.shape, p)
        if zone.get('snap') and seg.any():
            x, y, w, h = cv.boundingRect(fence.astype(np.uint8))
            s = np.s_[y:y+h,x:x+w]
            a = seg[s].astype(np.uint8)
            # A two-pixel search only in the local ambiguous band. Definite labels
            # constrain GrabCut; weak evidence leaves the supervised trace intact.
            if min(a.shape) > 8 and a.any() and (~seg[s]).any():
                k = np.ones((5, 5), np.uint8)
                inner, outer = cv.erode(a, k)>0, cv.dilate(a, k)>0
                guide = np.where(a, cv.GC_PR_FGD, cv.GC_PR_BGD).astype(np.uint8)
                guide[inner] = cv.GC_FGD; guide[~outer] = cv.GC_BGD
                edge = cv.Canny(gray[s], 40, 100)>0
                if inner.any() and (~outer).any():
                    cv.grabCut(src[s].copy(), guide, None, None, None, 1, cv.GC_INIT_WITH_MASK)
                    changed = dilate(edge, 2)
                    seg[s] = np.where(changed, guide%2, a)>0
            gap = zone.get('inset', 2)
            if gap:
                core = cv.erode(seg.astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*gap+1,)*2))>0
                seg &= core | ~cv.erode(fence.astype(np.uint8), np.ones((2*gap+3,)*2,np.uint8)).astype(bool)
        lot[fence] = seg[fence]
    lot &= ~grass
    return lot


def distance_qa(old, new, traces):
    """Distance from independent wall/curb polylines to nearest outline rim."""
    transforms = [cv.distanceTransform((~rim(m)).astype(np.uint8), cv.DIST_L2, 5) for m in (old,new)]
    heat = np.zeros(old.shape, np.uint8); rows=[]
    for row in traces:
        m = np.zeros(old.shape,np.uint8)
        cv.polylines(m,[np.asarray(row['points'], np.int32)],False,1,1)
        on=m>0; cap=3 if row['type']=='building' else 6
        vals=[]
        for dist in transforms:
            d=dist[on]; vals.append(dict(p50=round(float(np.median(d)),2),p90=round(float(np.percentile(d,90)),2),over=int((d>cap).sum()),samples=int(d.size)))
        heat[on] = np.minimum(transforms[1][on]*15+30,255)
        rows.append({**row,'threshold_px':cap,'before':vals[0],'after':vals[1]})
    return heat, rows
