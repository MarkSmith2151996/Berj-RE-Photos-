"""Native Fraser cases and mask-only inputs for all contenders."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..remover import fraser_center as r
from ..remover.rowfit import Row, fit_row
from ..yardstick import experiment as audit, fakehole as f

V1 = 'review/RE-002/V1.png'
CASES = (*audit.SITES, 'site1_3x', 'plain_v1', 'hatch_v1', 'wire_v1', 'single', 'pair', 'truck')
REAL = {'single': (33,), 'pair': (63,64), 'truck': (65,)}
SEED = 27027


@dataclass
class Case:
    name: str
    source: str
    kind: str
    x: int
    y: int
    hole: np.ndarray
    shadow: np.ndarray
    keep: np.ndarray
    paint: np.ndarray
    reject: np.ndarray
    trace: np.ndarray
    tracks: list
    profiles: list
    row: Row | None = None
    yr: tuple | None = None
    ddx: int | None = None
    fixed: tuple | None = None
    strip: tuple | None = None
    hatch: np.ndarray | None = None
    shadow_gain: dict | None = None
    structure_known: bool = True
    real: bool = False
    row_legacy: dict | None = None

    @property
    def depth(self):
        return self.y + np.arange(self.hole.shape[0])


def draw_tracks(shape, tracks, width=4):
    m = np.zeros(shape, 'uint8')
    for _, xy, _ in tracks:
        cv2.polylines(m, [np.rint(xy).astype('int32')], False, 1, width)
    return m.astype(bool)


def masks(image, hole, keep, shadow, trace):
    l = f.lab_l(image)
    bright = f.paint(l) & ~f.dil(hole | keep, 5)
    # Reject dark objects and pavement defects from the newer clean donor methods.
    w = (~(hole | keep | shadow)).astype('float32')
    local = cv2.GaussianBlur(l*w,(0,0),8) / np.maximum(cv2.GaussianBlur(w,(0,0),8), .0001)
    suspect = (local-l > 3.2) | (l < 24) | (l > 68)
    return bright, f.dil(bright | suspect | trace | shadow | keep | hole, 3)


def sampled_profiles(image, blocked, segments, x, y):
    """Derive BGR ridge widths/contrast only from the visible portions of a traced line."""
    profiles = []
    for label, xy, pol in segments:
        if len(xy) < 2:
            continue
        vec = xy[-1]-xy[0]
        norm = np.array([-vec[1], vec[0]])/np.linalg.norm(vec)
        q = np.rint(xy[None]+np.arange(-6,7)[:,None,None]*norm).astype(int)
        xx, yy = q[...,0], q[...,1]
        ok = ((xx>=0)&(xx<image.shape[1])&(yy>=0)&(yy<image.shape[0])).all(axis=0)
        xx, yy = xx[:,ok], yy[:,ok]
        safe = ~blocked[yy,xx].any(axis=0)
        if safe.sum() < 12:
            continue
        samples = image[yy[:,safe], xx[:,safe]].astype('float32')
        a = samples - np.median(samples[[0,1,-2,-1]],axis=0)
        a = np.clip(a,0,45) if pol>0 else np.clip(a,-55,0)
        a[[0,-1]] = 0
        profiles.append((label, xy, norm, a, pol, []))
    return profiles


def line(label, start, end, p, x, y):
    a,b = np.array([start,end],float)-(x,y)
    return label, np.linspace(a,b,int(np.linalg.norm(a-b))+1), p


def fake(name):
    specs = dict(audit.SITES)
    site = list(specs['site1']); site[3:5] = (139,83); site[5] = 300
    specs['site1_3x'] = tuple(site)
    specs.update(plain_v1=(V1,2190,2450,50,27,140,None,None,None,(),0,None),
                 hatch_v1=(V1,2741,2933,36,24,145,None,None,None,(),0,None),
                 wire_v1=(V1,2890,2707,47,24,160,None,None,None,(),0,None))
    src,cx,cy,hw,hh,ddx,dx,dy,xr,inter,slope,yr = specs[name]
    if name in audit.SITES:
        truth, erased, h, (x,y,*_) = audit.prepare(name)
    else:
        x,y = cx-hw-170,cy-hh-170
        truth = cv2.imread(src)[y:cy+hh+170,x:cx+hw+170].copy()
        h = np.zeros(truth.shape[:2],'uint8')
        cv2.ellipse(h,(cx-x,cy-y),(hw,hh),-8,0,360,1,-1)
        cv2.ellipse(h,(cx-x-hw//3,cy-y+hh//2),(hw*2//3,hh*2//3),-8,0,360,1,-1)
        h = h.astype(bool); erased = truth.copy(); erased[h] = 0
    empty = np.zeros_like(h)
    row = fit_row(erased,h,cx-x,[b-y for b in inter],slope,(xr[0]-x,xr[1]-x)) if inter else None
    tracks = row.tracks() if row else []
    if name == 'wire_v1':
        tracks = [line(label, a,b,p,x,y) for label,a,b,p,_ in r.STUBS if label=='wire-upper-a' or label=='wire-upper-b']
        # Use ridge offsets measured in the two visible spans, not the hidden pixels.
        l = f.lab_l(erased); ridge = f.band(l,.55,3)
        adjusted=[]
        for k,xy,p in tracks:
            xx = np.arange(x+15,x+h.shape[1]-15)-x
            yy = np.interp(xx, xy[:,0], xy[:,1]); keep = ~f.dil(h,15)
            votes=[]
            for left in (True,False):
                ids=xx[(xx<cx-x-60) if left else (xx>cx-x+60)]
                vals=[]
                for delta in range(-14,15):
                    j=np.rint(yy[np.searchsorted(xx,ids)]+delta).astype(int)
                    valid=(j>=0)&(j<l.shape[0]); j,i=j[valid],ids[valid]
                    vals.append(np.mean(np.where(keep[j,i], -ridge[j,i], 0)) if len(j) else -1)
                votes.append(np.argmax(vals)-14)
            adjusted.append((k,np.c_[xx, yy+np.interp(xx,[cx-x-95,cx-x+95],votes)],p))
        tracks=adjusted
    if name == 'hatch_v1':
        tracks = [line(label,a,b,1,x,y) for label,a,b in (
            ('hatch-upper-edge',(2640,2928),(2779,2881)),
            ('hatch-diagonal-1',(2700,2903),(2777,2933)),
            ('hatch-diagonal-2',(2618,2920),(2778,2977)),
            ('hatch-end',(2777,2881),(2787,3050)))]
    trace = draw_tracks(h.shape,tracks)
    paint, reject = masks(erased,h,empty,empty,trace)
    profiles = sampled_profiles(erased, f.dil(h,12), tracks,x,y)
    lohi = {'site1':(2840,2900),'site1_2x':(2840,2900),'site1_3x':(2865,2925),
            'far_v1':(2232,2295),'near_v1':(4780,4835)}.get(name)
    kind = {'plain_v1':'plain','wire_v1':'wire','hatch_v1':'hatch','site1_3x':'large'}.get(name,'stall')
    return truth, erased, Case(name,src,kind,x,y,h,empty,empty,paint,reject,trace,tracks,profiles,row,
                        tuple(v-y for v in yr) if yr else None,ddx,(dx,dy) if dx is not None else None,
                        tuple(v-x for v in lohi) if lohi else None)


def real(name, mask_root: Path):
    original = cv2.imread(V1)[r.Y:r.YE,r.X:r.XE].copy()
    pole = r.poly(original.shape[:2],r.POLE); hatch = r.poly(pole.shape,r.HATCH)
    items = r.load_objects(mask_root,original,pole)
    ids = REAL[name]
    body,shadow = (np.logical_or.reduce([items[i][key] for i in ids]) for key in ('body','shadow'))
    keep = np.logical_or.reduce([o['body'] | o['shadow'] for i,o in items.items() if i not in ids]) | pole
    body &= ~keep; shadow &= ~(keep | body)
    all_shadow = np.logical_or.reduce([v['shadow'] for v in items.values()]); blocked = body | keep | all_shadow
    fit_input = original.copy(); fit_input[blocked] = 0
    row = fit_row(fit_input,blocked,2700-r.X,np.array([2431,2465,2504,2543,2585,2628,2675])-r.Y,
                  -.18,(2400-r.X,2779-r.X))
    profiles = r.line_profiles(fit_input,blocked)
    tracks = [(k,xy,p) for k,xy,_,_,p,_ in profiles]+row.tracks()
    trace = draw_tracks(body.shape,tracks)
    before_fill = original.copy(); before_fill[body] = 0
    lit,gain = r.brighten(before_fill,shadow,keep | body | (all_shadow & ~shadow),trace)
    yy,xx = np.where(body | shadow)
    x,y = max(0,xx.min()-155),max(0,yy.min()-150)
    sl = np.s_[y:yy.max()+151,x:xx.max()+156]
    h,s,k,t,hatch_local = [a[sl].copy() for a in (body,shadow,keep,trace,hatch)]
    lit_local = lit[sl].copy()
    paint,reject = masks(lit_local,h,k,s,t)
    # Keep donor windows on adjacent pavement; exclude building and sidewalk edges.
    abs_y = np.arange(h.shape[0])[:,None]+r.Y+y
    reject |= (abs_y < 2160) | (abs_y >= 3195)
    local_row = Row(row.origin-x,row.lines-(y,0),tuple(j-x for j in row.x_range),row.evidence)
    local_profiles = [(k,xy-(x,y),n,a,p,e) for k,xy,n,a,p,e in profiles]
    local_tracks = [(k,xy-(x,y),p) for k,xy,p in tracks]
    legacy = dict(original=original, frame=before_fill, o={'body':body,'shadow':shadow,'id':0},
                  forbidden=keep,all_shadow=all_shadow,traces=trace,profiles=profiles,row=row,hatch=hatch,
                  red=False,sl=sl)
    return original[sl].copy(), lit_local, Case(name,V1,'real',int(x+r.X),int(y+r.Y),h,s,k,paint,reject,t,
          local_tracks,local_profiles,local_row,(2408-r.Y-y,2676-r.Y-y),hatch=hatch_local,shadow_gain=gain,
          structure_known=False,real=True,row_legacy=legacy)
