"""Structure-only registration, quantitative QA, private comparison sheets."""
import argparse
import base64
import json
from pathlib import Path
import random
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .whole_lot import NATIVE, SIZE, codex, dump, lot_mask, sha
from ..yardstick.fakehole import band, dil, lab_l, paint
from ..yardstick.metrics import BANDS

# Coordinates in the exact 1449x1086 generator-input frame.
TRAIN = [(50,505,200,570),(201,501,390,588),(429,485,685,572), (738,501,901,581),
         (1007,521,1165,582),(920,398,1017,466),(1174,421,1196,478),
         (227,609,349,692),(425,651,490,725),(967,710,1086,829),
         (1221,746,1310,874),(1310,774,1410,887),(1369,950,1417,1038),
         (380,717,404,817),(1110,952,1129,1055),(700,567,724,711)]
HOLD = [(340,605,434,665),(455,622,522,707),(900,529,1005,574), (1110,714,1206,865),
        (1030,410,1155,468),(460,838,555,869),(858,767,915,837), (319,511,410,526)]
SIGNS = {'Family Dollar':(211,536,298,561),'Supervalu':(914,532,994,560),
         'Front storefronts':(206,624,389,667),'Fraser pylon':(459,622,519,717),
         'Savvy':(1183,782,1318,836)}
ZONES = {'buildings':[(225,493,424,560),(919,411,1178,455),(930,724,1060,809),(258,617,431,659)],
         'signs':list(SIGNS.values()),'sky':[(15,10,1430,336)],
         'trees':[(18,358,185,436),(721,355,883,407),(1260,363,1433,473)],
         'road':[(33,815,265,887),(243,917,525,976),(409,990,603,1058)]}
CROPS = {'truck':(581,692,822,853),'center':(613,561,1101,694)}


def mask(boxes, shape=SIZE[::-1]):
    m=np.zeros(shape,np.uint8)
    for x,y,x1,y1 in boxes:
        m[y:y1,x:x1]=255
    return m


def warp(im, h, size, interp=cv2.INTER_LINEAR):
    return cv2.warpPerspective(im,h,size,flags=interp)


def gradient(im):
    im=cv2.GaussianBlur(im.astype(np.float32),(0,0),.9)
    g=cv2.magnitude(cv2.Sobel(im,-1,1,0),cv2.Sobel(im,-1,0,1))
    return np.clip(g,0,np.percentile(g,98))


def pairs(sift, a, b, positions, source_mask):
    ka, da=sift.detectAndCompute(a,positions); kb, db=sift.detectAndCompute(b,source_mask)
    matches=cv2.BFMatcher().knnMatch(da,db,k=2)
    good=[m for ms in matches if len(ms)==2 for m,n in [ms] if m.distance<.76*n.distance]
    good=sorted(good,key=lambda m:m.distance)
    used=set(); x=[]; y=[]
    for m in good:
        p=kb[m.trainIdx].pt; q=ka[m.queryIdx].pt
        if m.trainIdx not in used and np.linalg.norm(np.subtract(p,q))<100:
            used.add(m.trainIdx); x.append(p); y.append(q)
    return np.float32(x),np.float32(y)


def align(out, loc):
    v1=cv2.imread(str(out/'V1_1449.png')); raw=cv2.imread(str(loc/'raw.png'))
    gh,gw=raw.shape[:2]
    norm=np.diag([SIZE[0]/gw,SIZE[1]/gh,1.]); native=np.diag([NATIVE[0]/SIZE[0],NATIVE[1]/SIZE[1],1.])
    a=cv2.cvtColor(v1,cv2.COLOR_BGR2GRAY); b=cv2.cvtColor(warp(raw,norm,SIZE),cv2.COLOR_BGR2GRAY)
    lot=cv2.resize(lot_mask(out.parent/'v3/fraser/lane1/lot.json'),SIZE,interpolation=cv2.INTER_NEAREST)>0
    fixed=mask(TRAIN); held=mask(HOLD); fixed[(held>0)|lot]=0; held[lot]=0
    sift=cv2.SIFT_create(contrastThreshold=.013)
    x,y=pairs(sift,a,b,fixed,cv2.dilate(fixed,np.ones((65,65),np.uint8)))
    h,inl=cv2.findHomography(x,y,cv2.RANSAC,2.5,maxIters=5000)
    if h is None or inl.sum()<12:
        raise RuntimeError('insufficient fixed structure inliers')
    # Keep held-out windows entirely out of optimization; input is already coarse-warped.
    ga=gradient(a); gb=gradient(warp(b,h,SIZE))
    try:
        ecc,w=cv2.findTransformECC(ga,gb,np.eye(3,dtype=np.float32),cv2.MOTION_HOMOGRAPHY,
                                    (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,70,1e-6),fixed,5)
        refined=np.linalg.inv(w)@h
        corners=np.float32([[0,0],[SIZE[0],0],[SIZE[0],SIZE[1]],[0,SIZE[1]]]).reshape(-1,1,2)
        delta=float(np.max(np.linalg.norm(cv2.perspectiveTransform(corners,w)-corners,axis=2)))
        use_ecc=delta<35
    except cv2.error:
        ecc=None; delta=None; use_ecc=False; refined=h
    # Held-out matches are in different structural windows; no RANSAC rejection here.
    # Search for descriptor correspondences near RANSAC prediction, independently of ECC.
    bx=warp(b,h,SIZE)
    hx,hy=pairs(sift,a,bx,held,cv2.dilate(held,np.ones((19,19),np.uint8)))
    elig=np.linalg.norm(hx-hy,axis=1)<16 if len(hx) else []
    hx=hx[elig]; hy=hy[elig]
    best=refined if use_ecc else h
    def residual(m):
        if not len(hx): return None
        p=cv2.perspectiveTransform(hx[:,None,:],m@np.linalg.inv(h))[:,0,:]
        e=np.linalg.norm((p-hy)*np.diag(native)[:2],axis=1)
        return {'median':float(np.median(e)),'p90':float(np.percentile(e,90))}
    hpx=native@best@norm; hpx/=hpx[2,2]
    cv2.imwrite(str(loc/'aligned.png'),warp(raw,hpx,NATIVE,cv2.INTER_CUBIC))
    cv2.imwrite(str(loc/'aligned_1449.png'),warp(raw,best@norm,SIZE,cv2.INTER_CUBIC))
    valid=warp(np.full(raw.shape[:2],255,np.uint8),best@norm,SIZE,cv2.INTER_NEAREST)>0
    xx,yy=SIZE[0]/2,SIZE[1]/2
    pts=np.float32([[xx,yy],[xx+1,yy],[xx,yy+1]])[:,None]
    pp=cv2.perspectiveTransform(pts,best)[:,0,:]
    sx,sy=np.linalg.norm(pp[1:]-pp[0],axis=1)
    dump(loc/'transform.json',dict(raw_to_V1_homography=hpx.tolist(),raw_size=[gw,gh],
          center_alignment_scale_xy=[float(sx),float(sy)],center_inferred_zoom_xy=[float(1/sx),float(1/sy)],
          missing_V1_area_fraction=float(1-valid.mean()),training_matches=len(x),training_inliers=int(inl.sum()),
          heldout_matches=len(hx),heldout_native_px=residual(best),pre_ecc_heldout_native_px=residual(h),
          ecc=ecc,ecc_applied=use_ecc,ecc_corner_shift_1449_px=delta,raw_sha256=sha(loc/'raw.png')))


def quality(out, loc):
    base=cv2.imread(str(out/'V1_1449.png')); aligned=cv2.imread(str(loc/'aligned_1449.png'))
    tr=json.loads((loc/'transform.json').read_text())
    native=cv2.imread(str(loc/'aligned.png')); lot=lot_mask(out.parent/'v3/fraser/lane1/lot.json')>0
    v1=cv2.imread(str(out.parent/'RE-002/V1.png'))
    lab=lambda im: cv2.cvtColor(im.astype(np.float32)/255,cv2.COLOR_BGR2LAB)
    delta=np.linalg.norm(lab(base)-lab(aligned),axis=2)
    valid=warp(np.ones(tr['raw_size'][::-1],np.uint8),np.diag([SIZE[0]/NATIVE[0],SIZE[1]/NATIVE[1],1.])@np.array(tr['raw_to_V1_homography']), SIZE,cv2.INTER_NEAREST)>0
    zones={name:float(np.median(delta[(mask(boxes)>0)&valid])) for name,boxes in ZONES.items()}
    def line_screen(im):
        l=lab_l(im); h,s,v=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2HSV))
        yellow=(h>=14)&(h<=41)&(s>=30)&(v>=100)
        bright=paint(l)
        picks=np.uint8(lot&(bright|(yellow&((l-cv2.GaussianBlur(l,(0,0),9))>1.2))))
        lines=cv2.HoughLinesP(picks*255,1,np.pi/360,27,minLineLength=29,maxLineGap=8)
        keep=np.zeros(picks.shape,np.uint8)
        for row in ([] if lines is None else lines.reshape(-1,4)):
            x,y,x1,y1=map(int,row)
            cv2.line(keep,(x,y),(x1,y1),1,9)
        line_like=(picks>0)&(keep>0)
        return {'bright_candidates':int((lot&bright).sum()),'thin_line_candidate_pixels':int(line_like.sum()),
                'yellow_thin_candidate_pixels':int((line_like&yellow).sum())},line_like
    old,_=line_screen(v1); now,lines=line_screen(native)
    preview=aligned.copy(); preview[cv2.resize(np.uint8(dil(lines,3)),SIZE,interpolation=cv2.INTER_AREA)>0]=(255,40,220)
    cv2.imwrite(str(loc/'paint_candidates.jpg'),preview)
    decisions=json.loads((out/'guide_decisions.json').read_text())
    targets=json.loads((out/'base_detections.json').read_text())['detections']
    polygons=[q['polygon'] for q in targets if q['id'] in decisions['include']]+[
        np.rint(np.array(q['polygon'])*np.divide(NATIVE,SIZE)).astype(int).tolist() if q.get('frame')=='1449'
        else q['polygon'] for q in decisions['add']]
    union=np.zeros(lot.shape,np.uint8)
    for p in polygons: cv2.fillPoly(union,[np.array(p,np.int32)],1)
    base_l=lab_l(v1); edit_l=lab_l(native)
    no_control=~lot|dil(union,16)|dil(paint(base_l),5)
    samples=[]
    for i,poly in enumerate(polygons):
        pp=np.array(poly,np.int32); x,y,w,h=cv2.boundingRect(pp)
        if w*h<1000: continue
        ys=slice(max(y-70,0),min(y+h+70,NATIVE[1])); xs=slice(max(x-70,0),min(x+w+70,NATIVE[0])); sl=np.s_[ys,xs]
        hole=np.zeros(edit_l[sl].shape,np.uint8); cv2.fillPoly(hole,[pp-[xs.start,ys.start]],1)
        support=dil(hole,55)&~no_control[sl]; support[:y-ys.start]=False; support[y+h-ys.start:]=False
        inner=~dil(~hole.astype(bool),4)&lot[sl]
        if min(inner.sum(),support.sum())<40: continue
        row={'center_1449':[round((x+w/2)*SIZE[0]/NATIVE[0]),round((y+h/2)*SIZE[1]/NATIVE[1])],
             'inside_px':int(inner.sum()),'ring_px':int(support.sum()),
             'median_L_signed':float(np.median(edit_l[sl][inner])-np.median(base_l[sl][support]))}
        for k,(a,b) in BANDS.items():
            num=band(edit_l[sl],a,b)[inner].std(); den=band(base_l[sl],a,b)[support].std()
            out_ring=band(edit_l[sl],a,b)[support].std()
            row[k]=float(num/den) if den>1e-8 else None
            row[k+'_vs_output_ring']=float(num/out_ring) if out_ring>1e-8 else None
        samples.append(row)
    magenta=int(((aligned[...,0]>1.5*aligned[...,1])&(aligned[...,2]>1.5*aligned[...,1])&
                 (aligned[...,0]>150)&(aligned[...,2]>150)&(cv2.resize(np.uint8(lot),SIZE)>0)).sum())
    dump(loc/'qa.json',dict(deltaE76_median=zones,base_line_screen=old,output_line_screen=now,
                           obvious_magenta_pixels=magenta,pavement=samples))


def sheets(out, names, *, blind=False):
    v1=Image.open(out/'V1_1449.png').convert('RGB')
    ims={n:Image.open(out/n/'aligned_1449.png').convert('RGB') for n in names}
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
    def compose(rows,gaps,path):
        width=max(sum(i.width for _,i in row)+gaps*(len(row)-1) for row in rows)
        height=sum(max(i.height for _,i in row)+32 for row in rows)+gaps*(len(rows)-1)
        canvas=Image.new('RGB',(width,height),'#171b21'); draw=ImageDraw.Draw(canvas); y=0
        for row in rows:
            x=0
            for label,im in row:
                draw.text((x+8,y+4),label,font=font,fill='white'); canvas.paste(im,(x,y+32)); x+=im.width+gaps
            y+=max(i.height for _,i in row)+32+gaps
        assert width<=1400
        canvas.save(path,quality=94,subsampling=0)
    def panel(im, box, max_width, upscale=2):
        if box: im=im.crop(box)
        f=min(max_width/im.width,upscale)
        return im.resize((round(im.width*f),round(im.height*f)),Image.Resampling.LANCZOS)
    if blind:
        keys=list(names); random.Random(2804).shuffle(keys)
        anonym={f'Plate {i+1}':k for i,k in enumerate(keys)}
        directory=out/'blind'; directory.mkdir()
        dump(out/'blind_key.json',anonym)
        blind_names={'Daylight reference':v1,**{k:ims[n] for k,n in anonym.items()}}
        views=[]
        for key,im in blind_names.items():
            views.append([(key,panel(im,None,465)),('Truck area',panel(im,CROPS['truck'],285,1.25)),
                          ('Center row',panel(im,CROPS['center'],490,1.25))])
        compose(views,8,directory/'anonymous.jpg')
        prompt=('Rank only the anonymously numbered plates best to worst: looks like a real photo of an empty lot, nothing else changed. '
                'Use Daylight reference as the original comparison, not as a candidate. Inspect leftover cars/people/paint, plausible asphalt, '
                'sign and fixed-structure fidelity, and color. Return JSON with rank (full plate labels) and notes (one entry per plate).')
        codex(directory,[directory/'anonymous.jpg'],prompt,vision=True)
        return
    def paired(box,max_width,path):
        compose([[('V1 daylight',panel(v1,box,max_width)),(n,panel(im,box,max_width))] for n,im in ims.items()],8,path)
    paired(None,695,out/'compare_full.jpg')
    for key,box in CROPS.items(): paired(box,695,out/f'compare_{key}.jpg')
    rows=[]
    cell=min(222, (1400-8*len(ims))//(len(ims)+1))
    def sign_panel(im, box):
        p=panel(im,box,cell)
        result=Image.new('RGB',(cell,p.height),'#171b21'); result.paste(p,(0,0)); return result
    for label,box in SIGNS.items():
        rows.append([(label+' / V1',sign_panel(v1,box))]+[(n,sign_panel(im,box)) for n,im in ims.items()])
    compose(rows,8,out/'compare_signs.jpg')


def deliver(out):
    repo='MarkSmith2151996/ourlian-review'
    assert json.loads(subprocess.check_output(['gh','repo','view',repo,'--json','isPrivate']))['isPrivate']
    receipt=out/'private_delivery.json'
    previous=json.loads(receipt.read_text()) if receipt.exists() else {}
    uploads={}
    for suffix in ('full','truck','center','signs'):
        p=out/f'compare_{suffix}.jpg'; endpoint=f'repos/{repo}/contents/RE-028/{p.name}'
        raw_get=['gh','api','-H','Accept: application/vnd.github.raw',endpoint]
        expected=p.read_bytes()
        old=subprocess.run(raw_get,capture_output=True)
        if old.stdout!=expected:
            payload={'message':f'RE-028 Fraser private review: {p.name}',
                     'content':base64.b64encode(expected).decode()}
            if old.returncode==0:
                import hashlib
                if hashlib.sha256(old.stdout).hexdigest()!=previous.get(p.name,{}).get('sha256'):
                    raise RuntimeError(f'refusing to replace unowned remote content: {p.name}')
                payload['sha']=hashlib.sha1(f'blob {len(old.stdout)}\0'.encode()+old.stdout).hexdigest()
            elif b'404' not in old.stderr:
                raise RuntimeError(f'lookup failed for {p.name}: {old.stderr.decode().strip()}')
            subprocess.run(['gh','api','-X','PUT',endpoint,'--input','-'],input=json.dumps(payload),text=True,check=True,capture_output=True)
            if subprocess.check_output(raw_get)!=expected:
                raise RuntimeError(f'upload readback failed for {p.name}')
        uploads[p.name]={'url':f'https://github.com/{repo}/blob/main/RE-028/{p.name}','sha256':sha(p),'width':Image.open(p).width,'bytes':p.stat().st_size}
        dump(receipt,{**previous,**uploads})


def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('mode');p.add_argument('names',nargs='*')
    a=p.parse_args(); out=a.out.resolve(); cv2.setNumThreads(4)
    if a.mode in ('align','quality'):
        assert len(a.names)==1
        (align if a.mode=='align' else quality)(out,out/a.names[0])
    elif a.mode in ('sheets','blind'):
        sheets(out,a.names,blind=a.mode=='blind')
    elif a.mode=='deliver':
        deliver(out)
    else:
        p.error('unknown mode')


if __name__=='__main__':
    main()
