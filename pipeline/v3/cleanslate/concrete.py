"""Mask-contained concrete clean plates, with auditable built-in generation."""
from __future__ import annotations

import json
import re
from pathlib import Path

import cv2 as cv
import numpy as np
from .whole_lot import codex, dump, sha

KEEP_GROUND = "KEEP EXACTLY AS THEY ARE: manholes, utility covers, drains, storm grates, concrete pads and panels, wheel stops, speed bumps and bollard bases, in their exact positions."

PROMPT = f"""Edit image 1, a daylight aerial photo of part of a parking lot. The flat gray areas are masked out: leave them exactly as they are. Make exactly one change: empty the pavement.
REMOVE completely: every car, SUV, pickup, van and truck (including the green garbage truck), every person, trash and debris on the pavement, the shadow of every removed object, and every painted parking stripe, stall line, hatched area, arrow and painted symbol.
FILL every removed area with the lot's own pavement, continued naturally from the open pavement right next to it: the same weathered gray tone and brightness, the same fine grain, the same soft uneven wear and mottling. It must look like a real photograph of an older empty lot, not freshly paved. Do not add new cracks, stains, puddles, patches, tire marks, lines or objects.
KEEP EXACTLY AS THEY ARE: curbs, sidewalks, grass islands, light poles and their bases, overhead wires, cart corrals and all of their shadows; the daylight lighting, white balance and colors.
{KEEP_GROUND}
Do not crop, zoom, rotate, shift or change the framing. Photorealistic, high detail."""


# The same instruction for any property photo: no property-specific objects, no assumed pavement
# colour or age (the fill follows the pavement the photo shows), nothing invented, and what
# stood behind a removed object is continued from its visible parts.
PROMPT_GENERAL = f"""Edit image 1, a daylight photo of part of a parking lot. The flat gray areas are masked out: leave them exactly as they are. Make exactly one change: empty the pavement.
REMOVE completely: every car, SUV, pickup, van and truck, every person wherever they stand (on the pavement, a walkway, a sidewalk or the street) with anything they carry, every donation bin, clothing drop box and traffic cone, trash and debris on the pavement, the shadow of every removed object, and every painted parking stripe, stall line, hatched area, arrow and painted symbol on the pavement.
FILL every removed area with the lot's own pavement, continued naturally from the open pavement right next to it in image 1: exactly its tone, brightness and colour, its grain, its wear and mottling. Do not make the pavement lighter, grayer, older or newer than it is in image 1. Where a removed person or object stood on a sidewalk, a walkway or grass, continue that sidewalk, walkway or grass instead. Where a removed vehicle, person or object stood in front of a wall, storefront, door, curb, wheel stop, grass edge or walkway, continue that wall, storefront, door, curb, wheel stop, grass edge or walkway behind it from its visible parts. Do not add new cracks, stains, puddles, patches, tire marks, lines or objects: no manhole, drain, grate, curb, wheel stop, awning, sign or pole that is not visible in image 1.
KEEP EXACTLY AS THEY ARE: buildings, storefronts, signs and their text, curbs and painted curbs, sidewalks, grass islands, light poles and their bases, sign posts, utility boxes, hydrants, wheel stops, overhead wires and all of their shadows; the daylight lighting, white balance and colors.
{KEEP_GROUND}
Do not crop, zoom, rotate, shift or change the framing. Photorealistic, high detail."""
assert 'garbage truck' not in PROMPT_GENERAL and 'weathered' not in PROMPT_GENERAL


def spot_prompt(target: str) -> str:
    return (f"Retouch only this local parking-lot defect: {target}. "
            "Match the neighboring weathered pavement, shadow, and grain. Preserve the exact roof, wall, curb, sidewalk, grass, wires, fixtures and photo framing. "
            "Remove visible vehicle fragments and their shadows completely where requested; do not remove trees' shadows.\n"
            f"{KEEP_GROUND}")

PRESET = dict(gray=128, edge=14, condition_sigma=24, condition_feather=3,
              feature_scale=1449, ransac=3.0, ecc_iterations=40,
              seam_feather=180, max_generations=10)


def image(path: Path, flags: int = cv.IMREAD_COLOR) -> np.ndarray:
    pixels = cv.imread(str(path), flags)
    if pixels is None:
        raise FileNotFoundError(path)
    return pixels


def write(path: Path, pixels: np.ndarray) -> None:
    if not cv.imwrite(str(path), pixels):
        raise OSError(path)


def u8(pixels: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(pixels, 0, 255)).astype(np.uint8)


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    # Distance transform keeps cost bounded even for broad context corridors.
    return cv.distanceTransform((~mask).astype('uint8'), cv.DIST_L2, 5) <= radius


def inward(mask: np.ndarray, radius: int) -> np.ndarray:
    d = cv.distanceTransform(mask.astype('uint8'), cv.DIST_L2, 5)
    t = np.clip(d / radius, 0, 1)
    return u8(255 * t * t * (3 - 2*t))


def blend(dst, src, alpha):
    a = alpha[...,None].astype(np.uint16)
    return ((dst.astype(np.uint16)*(255-a)+src.astype(np.uint16)*a+127)//255).astype(np.uint8)


class Stack:
    """Write native RGBA crops with signed offsets and straight alpha."""

    def __init__(self, dest, base):
        self.dest=dest; self.frame=base.copy(); self.layers=[]
        (dest/'layers').mkdir(parents=True,exist_ok=True)

    def add(self, name, rgb, alpha, origin=(0,0), *, visible=True):
        x,y,w,h=cv.boundingRect(alpha)
        if not w: return
        sl=np.s_[y:y+h,x:x+w]; a=alpha[sl]; pixels=rgb[sl].copy(); pixels[a==0]=0
        filename=f'layers/{len(self.layers)+1:02d}_{name}.png'
        write(self.dest/filename,np.dstack((pixels,a)))
        x+=origin[0]; y+=origin[1]
        if visible:
            dst=np.s_[y:y+h,x:x+w]; self.frame[dst]=blend(self.frame[dst],pixels,a)
        self.layers.append(dict(name=name,path=filename,xy=[x,y],alpha_pixels=int(np.count_nonzero(a)),visible=visible))


def frame_43(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x, y, r, b = map(int,box)
    n = max((r-x+3)//4, (b-y+2)//3)
    left, top = (x+r-4*n)//2, (y+b-3*n)//2
    return left, top, left+4*n, top+3*n


def crop(im: np.ndarray, box: tuple[int, int, int, int], fill: int = 0) -> np.ndarray:
    x,y,r,b = box
    h,w = im.shape[:2]
    l,t,a,z = max(0,x),max(0,y),min(w,r),min(h,b)
    result = np.full((b-y,r-x)+im.shape[2:], fill, im.dtype)
    if a > l and z > t:
        result[t-y:z-y,l-x:a-x] = im[t:z,l:a]
    return result


def prepare(base: np.ndarray, context: np.ndarray, fixed: np.ndarray, box: tuple[int, int, int, int], dest: Path) -> None:
    """Record a padded 4:3 crop, masked and fixed-point helpers."""
    dest.mkdir(parents=True, exist_ok=True)
    box = frame_43(box)
    raw = crop(base, box, PRESET['gray'])
    allowed = crop(context, box)
    write(dest/'input.png', np.where(allowed[..., None], raw, PRESET['gray']))
    write(dest/'fixed.png', crop(fixed & context, box).astype('uint8')*255)
    dump(dest/'crop.json', {'xyxy':box,'input_sha256':sha(dest/'input.png'),'fixed_sha256':sha(dest/'fixed.png')})


def generate(job: Path, attempt: str, prompt: str = PROMPT, alternate: Path | None = None) -> None:
    """Use the built-in tool once; accept only a matching logged call."""
    source = (alternate or job/'input.png').resolve()
    dest = (job/attempt).resolve()
    dest.mkdir()
    raw = dest/'raw.png'
    args = {'referenced_image_paths':[str(source)],'transparent_background':False,'prompt':prompt}
    dump(dest/'request.json', {**args,'input_sha256':[sha(source)]})
    instruction = ('Use the built-in image tool exactly once. Call `await tools.image_gen__imagegen('
                   +json.dumps(args)+')` in functions.exec (set yield_time_ms to 120000). '
                   'If the built-in image tool is surfaced directly, pass the same arguments and use the exact prompt. '
                   'Copy the returned PNG byte-for-byte to '+json.dumps(str(raw))+
                   '. Do not rescale, alter, or regenerate it. If unavailable, stop. Never use an API or CLI fallback.')
    codex(dest,[source],instruction,vision=False)
    info = json.loads((dest/'cli.json').read_text())
    session = info['session']
    log = next((Path.home()/'.codex/sessions').rglob(f'*{session}.jsonl'), None) if session else None
    calls, excerpt = [], []
    if log:
        for line in log.open():
            p = json.loads(line).get('payload',{})
            if p.get('type') not in ('custom_tool_call','function_call'):
                continue
            text = p.get('input',p.get('arguments',''))
            matches = list(re.finditer(r'\bimage_gen__imagegen\s*\(\s*',text))
            if not matches and p.get('name') in ('image_gen','imagegen','image_gen__imagegen'):
                matches = [re.match('',text)]
            for hit in matches:
                excerpt.append(line)
                try:
                    actual,_ = json.JSONDecoder().raw_decode(text[hit.end():])
                    exact = all(actual[k] == args[k] for k in ('prompt','referenced_image_paths'))
                except (ValueError,TypeError,KeyError):
                    exact = False
                calls.append(exact)
    (dest/'tool_call_excerpt.jsonl').write_text(''.join(excerpt))
    dump(dest/'receipt.json',dict(info,log_found=bool(log),calls=calls,
                                 accepted=raw.is_file() and calls==[True],
                                 output_sha256=sha(raw) if raw.is_file() else None))


def align(reference, fixed, generated):
    """Homography from annotated fixed landmarks only; bounded masked ECC."""
    h,w = reference.shape[:2]
    sw = min(w,PRESET['feature_scale']); sh = round(h*sw/w)
    scale = np.diag([w/sw,h/sh,1.])
    gray = lambda im:cv.resize(cv.cvtColor(im,cv.COLOR_BGR2GRAY),(sw,sh),interpolation=cv.INTER_AREA)
    ref, gen = gray(reference), gray(generated)
    m = cv.resize(fixed.astype('uint8'),(sw,sh),interpolation=cv.INTER_NEAREST)
    sift = cv.SIFT_create(nfeatures=8000,contrastThreshold=.012)
    kr,dr = sift.detectAndCompute(ref,m)
    kg,dg = sift.detectAndCompute(gen,dilate(m>0,18).astype('uint8'))
    if dr is None or dg is None or len(dg)<2:
        raise ValueError('No fixed features to fit')
    pairs = [a for pair in cv.BFMatcher().knnMatch(dr,dg,k=2) if len(pair)==2
             for a,b in [pair] if a.distance<.76*b.distance]
    dst = np.float32([kr[a.queryIdx].pt for a in pairs]); src = np.float32([kg[a.trainIdx].pt for a in pairs])
    if len(pairs)<8:
        raise ValueError(f'Only {len(pairs)} fixed feature matches')
    H,inliers = cv.findHomography(src,dst,cv.RANSAC,PRESET['ransac']/(w/sw))
    if H is None or inliers.sum()<8:
        raise ValueError('Insufficient fixed-feature consensus')
    sel = inliers.ravel()>0
    if cv.contourArea(cv.convexHull(dst[sel])) < sw*sh*.003:
        raise ValueError('Fixed-feature matches are too spatially concentrated')
    def errors(matrix):
        pred = cv.perspectiveTransform(src[sel,None],matrix)[:,0]
        return np.linalg.norm((pred-dst[sel])*[w/sw,h/sh],axis=1)
    initial = errors(H)
    stats = dict(matches=len(pairs),inliers=int(sel.sum()),ecc='not converged',
                 ransac_median=float(np.median(initial)),ransac_p90=float(np.percentile(initial,90)))
    warped = cv.warpPerspective(gen,H,(sw,sh))
    try:
        cc, E = cv.findTransformECC(ref,warped,np.eye(3,dtype=np.float32),cv.MOTION_HOMOGRAPHY,
                  (cv.TERM_CRITERIA_COUNT|cv.TERM_CRITERIA_EPS,PRESET['ecc_iterations'],1e-5),m,5)
        candidate = np.linalg.inv(E)@H
        ae = errors(candidate)
        corners = np.float32([[[0,0],[sw-1,0],[sw-1,sh-1],[0,sh-1]]])
        delta = np.linalg.norm(cv.perspectiveTransform(corners,candidate)-cv.perspectiveTransform(corners,H),axis=2).max()
        stats.update(ecc_score=float(cc),ecc='rejected: landmark error or extrapolation')
        if np.percentile(ae,90)<=max(1.1*np.percentile(initial,90),1.) and delta<5:
            H = candidate; stats['ecc']='accepted'
    except (cv.error,np.linalg.LinAlgError):
        pass
    residual = errors(H)
    native_H = scale@H@np.linalg.inv(scale)
    # Resample raw output exactly once, avoiding intermediate upscale blur.
    gh,gw = generated.shape[:2]
    S = np.diag([w/gw,h/gh,1.])
    A = native_H@S
    coverage = cv.warpPerspective(np.ones((gh,gw),np.uint8),A,(w,h),flags=cv.INTER_NEAREST)>0
    pixels = cv.warpPerspective(generated,A,(w,h),flags=cv.INTER_CUBIC)
    stats.update(matrix=A.tolist(),median=float(np.median(residual)),p90=float(np.percentile(residual,90)))
    return pixels,coverage,stats


def merge_tiles(shape, tiles, lot, *, feather=None):
    """Feather overlaps after robust tile color-offset matching on common pavement.

    ``feather`` is the seam ramp in native pixels; omitted, the 5280-tuned preset applies.
    """
    feather = PRESET['seam_feather'] if feather is None else feather
    total = np.zeros(shape,np.float32); weights = np.zeros(shape[:2],np.float32)
    gains = []
    for (x,y,r,b), im, valid in tiles:
        h,w=lot.shape
        l,t,a,z=max(0,x),max(0,y),min(w,r),min(h,b)
        dst=np.s_[t:z,l:a]; src=np.s_[t-y:z-y,l-x:a-x]
        border=cv.copyMakeBorder(valid.astype('uint8'),1,1,1,1,cv.BORDER_CONSTANT,value=0)
        ramp = cv.distanceTransform(border,cv.DIST_L2,5)[1:-1,1:-1][src]
        ramp = np.minimum(1,ramp/feather)
        im=im[src].astype(np.float32); weight=weights[dst]
        overlap=(ramp>.15)&(weight>.15)&lot[dst]
        offset=np.zeros(3,np.float32)
        if overlap.sum()>=200:
            # Subsample broad overlaps; local high-frequency texture has minimal influence on median tone.
            samp=total[dst][overlap][::5]/weight[overlap][::5,None]-im[overlap][::5]
            offset=np.clip(np.median(samp,axis=0),-24,24)
        gains.append(dict(bgr_offset=offset.tolist(),overlap_pixels=int(overlap.sum())))
        total[dst] += (im+offset)*ramp[...,None]
        weight += ramp
    return u8(total/np.maximum(weights[...,None],1e-8)),weights>0,gains


TYPES = ('cracks','joints','patches','stains','puddles')


def gaussian(values, sigma):
    """Approximate broad local tone on a quarter-scale grid."""
    if sigma<5:
        return cv.GaussianBlur(values,(0,0),sigma)
    h,w=values.shape[:2]
    wh=(max(1,w//4),max(1,h//4))
    return cv.resize(cv.GaussianBlur(cv.resize(values,wh,interpolation=cv.INTER_AREA),
                                    (0,0),sigma/4),(w,h),interpolation=cv.INTER_LINEAR)


def conditions(base, open_pavement, water):
    """Return type/id/box/tight outline tuples in local pavement coordinates."""
    gray = cv.cvtColor(base,cv.COLOR_BGR2GRAY).astype(np.float32)
    valid = open_pavement & ~water
    s=PRESET['condition_sigma']
    tone=gaussian(gray*valid,s)/np.maximum(gaussian(valid.astype('float32'),s),.03)
    residual=gray-tone
    reliable=valid & (gaussian(valid.astype('float32'),s)>.50)
    dark=(residual < -6) & reliable
    # Close single-pixel interruptions without crossing the exclusion masks.
    dark=cv.morphologyEx(dark.astype('uint8'),cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3))).astype(bool)&reliable
    rows=[]
    for seeds,kind in ((dark,None),(water & open_pavement,'puddles')):
        n,labs,stats,_=cv.connectedComponentsWithStats(seeds.astype('uint8'),8)
        for i,(x,y,w,h,area) in enumerate(stats[1:],1):
            if area < (22 if kind else 15): continue
            x,y,w,h,area=map(int,(x,y,w,h,area))
            sl=np.s_[y:y+h,x:x+w]; mask=labs[sl]==i
            typ=kind
            if not typ:
                pts=np.column_stack(np.nonzero(mask)[::-1]).astype('float32')
                ev,vec=np.linalg.eigh(np.cov(pts.T))
                extent=np.ptp(pts@vec[:,-1]); linearity=float(ev[-1]/max(.25,ev[0]))
                if extent>=19 and (area/max(extent,1)<7 or linearity>10):
                    typ='joints' if extent>=42 and linearity>42 else 'cracks'
                elif area>=45:
                    inner=cv.erode(mask.astype('uint8'),np.ones((3,3),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0)>0
                    edge=np.median(residual[sl][mask & ~inner])
                    typ='patches' if edge < -13 else 'stains'
                else:
                    continue
            rows.append((typ,(x,y,x+w,y+h),mask,area))
    return rows


def condition_layers(base, cleared, open_pavement, elements, ring_allowed=None, *, old_paint=None):
    """Transfer original pixels with a component-local robust ring gain."""
    outputs={k:(np.zeros_like(base),np.zeros(base.shape[:2],np.uint8)) for k in TYPES+('paint',)}
    features=np.zeros(open_pavement.shape,bool)
    for typ,(x,y,r,b),mask,area in elements:
        if typ!='paint': features[y:b,x:r] |= mask
    for typ,(x,y,r,b),mask,area in elements:
        if old_paint is not None and typ=='paint':
            continue
        p=19
        l,t,a,z=max(0,x-p),max(0,y-p),min(base.shape[1],r+p),min(base.shape[0],b+p)
        sl=np.s_[t:z,l:a]; m=np.zeros((z-t,a-l),bool); m[y-t:b-t,x-l:r-l]=mask
        dm=dilate(m,2); ring=dilate(m,17) & ~dilate(m,5) & ~features[sl]
        ring &= (open_pavement if ring_allowed is None else ring_allowed)[sl]
        gain=np.ones(3,np.float32)
        if ring.sum()>=20:
            gain=np.clip(np.median(cleared[sl][ring],axis=0)/np.maximum(24,np.median(base[sl][ring],axis=0)),.68,1.40)
        feather=inward(dm,PRESET['condition_feather']); feather[~open_pavement[sl]]=0
        if old_paint is not None:
            # An explicitly typed, dark crack/joint core is condition, even
            # where it intersects a marking. Its feather cannot restore paint.
            core = m if typ in ('cracks','joints') else np.zeros_like(m)
            feather[old_paint[sl] & ~core] = 0
        canvas,alpha=outputs[typ]; update=feather>alpha[sl]
        canvas[sl][update]=u8(base[sl][update]*gain); alpha[sl][update]=feather[update]
    return outputs
