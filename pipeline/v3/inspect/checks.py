"""Coordinate-free checks. All boxes are half-open native xyxy."""
import cv2 as cv
import numpy as np

from ..cleanslate.concrete import dilate


def overlap(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def area(b):
    return (b[2]-b[0])*(b[3]-b[1])


def components(mask, minimum=1):
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype('uint8'), 8)
    for i, (x,y,w,h,n) in enumerate(stats[1:], 1):
        if n >= minimum:
            yield (int(x),int(y),int(x+w),int(y+h)), labels[y:y+h,x:x+w] == i


def sl(box):
    x,y,r,b = box
    return np.s_[y:b,x:r]


def flag(kind, box, score, check, **evidence):
    return dict(type=kind, box=list(map(int,box)), score=round(float(score),4), check=check, **evidence)


def outline(row, shape):
    p = np.asarray(row['polygon'],np.int32)
    x,y,w,h = cv.boundingRect(p)
    x,y,r,b = max(0,x),max(0,y),min(shape[1],x+w),min(shape[0],y+h)
    q = np.zeros((max(0,b-y),max(0,r-x)),np.uint8)
    if q.size:
        cv.fillPoly(q,[(p-[x,y]).astype(np.int32)],1)
    return (x,y,r,b),q>0


def objects(base, result, allowed, targets, leftovers, tuned):
    residual = cv.absdiff(base, result).max(2)
    body_change = residual > (10 if tuned else 5)
    exact = residual != 0
    result_flags, ledger = [], []
    for row in targets:
        box,m = outline(row,allowed.shape)
        if not m.any(): continue
        s = sl(box)
        fraction, exact_fraction = float(body_change[s][m].mean()),float(exact[s][m].mean())
        state = 'kept' if fraction < .05 else 'changed' if fraction > .95 else 'partial'
        ledger.append(dict(id=row['id'],box=box,changed=fraction,exact_changed=exact_fraction,state=state))
        if state == 'partial':
            result_flags.append(flag('partial_object',box,min(fraction,1-fraction)*2,'base_outline',object_id=row['id'],changed=fraction))
    vicinity = dilate(allowed, 44)
    for row in leftovers:
        box,m = outline(row,allowed.shape)
        if not m.any() or not vicinity[sl(box)][m].any(): continue
        s = sl(box)
        # A re-detected object with no edits in its outline may be a whole keep,
        # but can still be reported as a removal candidate, not a partial.
        if body_change[s][m].mean() > .05 or not any(overlap(box,q['box'])>.5*area(box) for q in ledger):
            result_flags.append(flag('object_leftover',box,row['conf'],'result_yolo'))
    return result_flags,ledger


def ridge(gray):
    """Dark directional ridges: second differences on four normals, at two scales."""
    g = cv.GaussianBlur(gray.astype(np.float32),(0,0),.85)
    out = np.zeros_like(g)
    for step in (2,4):
        for dx,dy in ((step,0),(0,step),(step,step),(step,-step)):
            response = (np.roll(g,(dy,dx),(0,1)) + np.roll(g,(-dy,-dx),(0,1)))*.5-g
            np.maximum(out, response, out=out)
    out[:4] = out[-4:] = 0
    out[:,:4] = out[:,-4:] = 0
    return out


def trace(gray, usable):
    """Connect low-strength ridges only to strong evidence; link short oriented gaps."""
    rr = ridge(gray)
    weak = (rr >= 2.8) & usable
    linked = weak.copy()
    for deg in range(0,180,30):
        ker = np.zeros((11,11),np.uint8)
        dx,dy = np.rint(5*np.array([np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))])).astype(int)
        cv.line(ker,(5-dx,5-dy),(5+dx,5+dy),1)
        linked |= cv.morphologyEx(weak.astype('uint8'),cv.MORPH_CLOSE,ker)>0
    for box,m in components(linked & usable,36):
        s = sl(box)
        points = np.column_stack(np.nonzero(m))
        if len(points)<45 or max(m.shape)<52 or (rr[s][m]>=5.5).sum()<8: continue
        ev = np.linalg.eigvalsh(np.cov(points.T))
        if ev[-1] < 6*max(ev[0],1) or m.sum()/max(m.shape)>9: continue
        yield box,m & weak[s]


def pavement(base, result, active, paint, fixed, layers, tuned):
    gray = lambda im: cv.cvtColor(im,cv.COLOR_BGR2GRAY).astype('float32')
    g,h = gray(base),gray(result)
    use = active & ~dilate(fixed,5)
    true_outline = dilate(paint,6)
    rh = ridge(h)
    out = []
    for box,m in trace(g,use & ~true_outline):
        s=sl(box)
        rs = cv.dilate(rh[s],np.ones((3,3),np.uint8))
        recovered = float((rs[m]>=2.8).mean())
        if recovered < (.52 if tuned else .69):
            out.append(flag('broken_feature',box,1-recovered,'ridge_trace'))
    paint_edge = dilate(paint,4) & ~cv.erode(paint.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool)
    for box,m in components((rh>5) & paint_edge & use,20 if tuned else 13):
        if max(m.shape)>=16:
            out.append(flag('paint_trace',box,min(1,float(np.median(rh[sl(box)][m]))/15),'paint_edge_ridge'))
    if tuned:
        # Repeated dash geometry can be split at stripe intersections. Search
        # beyond the narrow paint rim, then require a gapped linear group.
        near=dilate(paint,21) & use
        dash=(rh>3.6) & near & ~paint
        for deg in range(0,180,30):
            ker=np.zeros((49,49),np.uint8)
            dx,dy=np.rint(24*np.array([np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))])).astype(int)
            cv.line(ker,(24-dx,24-dy),(24+dx,24+dy),1)
            links=cv.morphologyEx(dash.astype('uint8'),cv.MORPH_CLOSE,ker)>0
            for box,m in components(links,70):
                if not 60<=max(m.shape)<=380 or min(m.shape)>28: continue
                s=sl(box); coverage=(dash[s]&m).sum()/m.sum()
                if .20<=coverage<=.78:
                    out.append(flag('paint_trace',box,1-coverage,'paint_dash_chain'))
    hsv = cv.cvtColor(result,cv.COLOR_BGR2HSV)
    sat = hsv[:,:,1].astype('float32')
    saturation_residual = sat - cv.blur(sat,(51,51))
    for box,m in components(use & (sat>= (48 if tuned else 38)) & (saturation_residual> (23 if tuned else 17)),22):
        out.append(flag('color_bleed',box,float(np.median(saturation_residual[sl(box)][m]))/255,'local_saturation'))

    # Compare native texture and dark contrast against a surrounding window.
    smooth = cv.GaussianBlur(h,(0,0),2)
    fine = cv.blur(abs(h-smooth),(17,17))
    slow = cv.blur(fine,(121,121))
    local = cv.blur(h,(145,145))-cv.blur(h,(19,19))
    odd = use & (local>(16 if tuned else 12)) & ((fine>1.55*slow) | (local>27))
    for box,m in components(cv.morphologyEx(odd.astype('uint8'),cv.MORPH_CLOSE,np.ones((11,11),np.uint8))>0,145):
        if max(m.shape)>=30:
            out.append(flag('texture_stamp',box,min(1,float(np.median(local[sl(box)][m]))/38),'local_contrast'))

    # Long new lines in a narrow collar outside source fixture masks, and new
    # edge islands adjacent to a source fixture base (not inside the replay).
    band = dilate(fixed,34) & ~dilate(fixed,2) & active
    ed = cv.Canny(result,24,64)>0
    edbase = cv.Canny(base,24,64)>0
    new = ed & band & ~dilate(edbase,2)
    lines=cv.HoughLinesP(new.astype('uint8')*255,1,np.pi/180,24,minLineLength=32,maxLineGap=12)
    if lines is not None:
        for x,y,r,b in lines.reshape(-1,4):
            if abs(b-y)>2*abs(r-x):
                out.append(flag('fixture_ghost',(min(x,r)-8,min(y,b)-8,max(x,r)+9,max(y,b)+9),.65,'fixture_parallel_edge'))
    for box,m in components(cv.dilate(new.astype('uint8'),np.ones((5,5),np.uint8))>0,110):
        if min(m.shape)>=9 and max(m.shape)<=160:
            out.append(flag('fixture_ghost',box,.55,'fixture_edge_island'))

    edge_change = abs(cv.Laplacian(cv.GaussianBlur(h,(0,0),1.5),cv.CV_32F))-abs(cv.Laplacian(cv.GaussianBlur(g,(0,0),1.5),cv.CV_32F))
    edge_candidates=(edge_change > (4 if tuned else 3)) & dilate(active,4)
    for name,mask in layers:
        rim = dilate(mask,7) & ~cv.erode(mask.astype('uint8'),np.ones((9,9),np.uint8)).astype(bool)
        candidates = rim & edge_candidates
        for box,m in components(cv.dilate(candidates.astype('uint8'),np.ones((3,3),np.uint8))>0,48):
            if max(m.shape)>=15:
                out.append(flag('paste_seam',box,.6,'layer_rim',layer=name))
    if not tuned: return out
    # Thin noisy texture edges often register several times within one local
    # review window. Keep the strongest support per check per 128 px cell.
    ranked={}
    for f in out:
        b=f['box']; key=(f['check'],(b[0]+b[2])//256,(b[1]+b[3])//256)
        strength=f['score']*min(1,area(b)/1600)**.35
        if key not in ranked or strength>ranked[key][0]: ranked[key]=(strength,f)
    return [f for _,f in ranked.values()]
