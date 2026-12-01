"""Round-two orchestration. Publish only into the private round2/lane1 directory."""
import os
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
from find import FRAME, FROZEN_HASH, SHARED, ROOT, digest, image, readj, writej, save, iou, kernel, pad

X=SHARED/'v3/fraser'
BASE=ROOT/'review/RE-002/V1.png'
OUT=X/'round2/lane1'
CACHE=OUT/'.sam-work'


def model(stage, folder, *args):
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('instances.py')),stage,str(BASE),str(folder),*args],check=True)


def lot_mask(spec):
    mask=np.zeros(FRAME[::-1],np.uint8)
    cv2.fillPoly(mask,[np.int32(spec['polygon'])],1)
    for hole in spec['holes']: cv2.fillPoly(mask,[np.int32(hole)],0)
    return mask


def prepare():
    assert digest(BASE)==FROZEN_HASH
    OUT.mkdir(exist_ok=True,parents=True); CACHE.mkdir(exist_ok=True)
    spec=readj(X/'lane1/lot.json'); ridge=spec['holes'][1]
    ridge[2:4]=[[3700,2539],[4336,2639],[4565,2591]]
    spec['source']='RE-011 outer property boundary; Savvy north roof hole follows visible parapet, exposing parking strip.'
    if not (OUT/'lot.json').exists(): writej(OUT/'lot.json',spec)
    lot=lot_mask(readj(OUT/'lot.json'))
    model('detect',OUT)
    prior=readj(SHARED/'RE-007/gated-inventory.json'); old=readj(X/'lane1/inventory.json')['items']
    rows=[]
    def inside(box):
        x,y,r,b=box
        return bool(lot[y+(b-y)*3//4,(x+r)//2] or (lot[(y+b)//2,(x+r)//2] and lot[y:b,x:r].mean()>.4))
    for item in old:
        if not inside(item['bbox']): continue
        vis=item.get('vision',{}); cls=vis.get('class',item['class'])
        rows.append({'id':item['id'],'box':item['bbox'],'class':cls,'decision':decision(cls),'reason':cls,'source':'RE-011 detector inventory and cached visual identity'})
    for hit in readj(OUT/'strip-detection.json'):
        if not inside(hit['box']) or any(iou(r['box'],hit['box'])>.45 for r in rows): continue
        matches=sorted(((iou(p['box'],hit['box']),p['number']) for p in prior),reverse=True)
        n=matches[0][1] if matches[0][0]>.45 else max(r['id'] for r in rows)+1
        rows.append({'id':n,'box':hit['box'],'class':hit['class'],'reason':hit['class'],'decision':decision(hit['class']),'source':'new targeted YOLO11m-seg detection','confidence':hit['confidence']})
    for row in rows:
        a,b,c,d=row['box']; cx=(a+c)//2; cy=(b+d)//2
        x=min(FRAME[0]-768,max(0,(cx//384)*384-192)); y=min(FRAME[1]-768,max(0,(cy//384)*384-192))
        row['crop']=[x,y,x+768,y+768]
    rows.sort(key=lambda r:(r['crop'],r['id'])); writej(OUT/'jobs.json',rows)
    missing=[row for row in rows if not (CACHE/f"{row['id']}.json").exists()]
    for start in range(0,len(missing),20):
        path=CACHE/'batch.json'; writej(path,missing[start:start+20]); model('segment',CACHE,str(path))


def decision(cls):
    if cls in {'cart corral','utility pole','hydrant','sign','bollard','curb','wire','rooftop unit'}: return 'protected'
    if any(s in cls.lower().split() for s in ('car','truck','suv','pickup','van','minivan','vehicle','person','cart','litter','bus','bicycle','tricycle')): return 'remove'
    return 'unsure'


def body_mask(row, region):
    """Select one connected SAM outline agreeing with the box; fill internal holes only."""
    x,y,r,b=region; cx,cy,_,_=row['crop']; a,c,d,e=row['box']; n=row['id']
    rect=np.zeros((b-y,r-x),np.uint8); rect[c-y:e-y,a-x:d-x]=1
    options=[]
    for k,score in enumerate(readj(CACHE/f'{n}.json')):
        large=image(CACHE/f'{n}-{k}.png',0); m=np.zeros_like(rect)
        x0,y0=max(cx,x),max(cy,y); x1,y1=min(cx+large.shape[1],r),min(cy+large.shape[0],b)
        m[y0-y:y1-y,x0-x:x1-x]=large[y0-cy:y1-cy,x0-cx:x1-cx]>0
        _,labels=cv2.connectedComponents(m); votes=np.bincount(labels[rect>0]); votes[0]=0
        if not votes.any(): continue
        obj=(labels==votes.argmax()).astype('uint8'); inside=np.count_nonzero(obj&rect)
        fill=inside/rect.sum(); precision=inside/obj.sum()
        if fill<.09 or precision<.70 or score<.35: continue
        contour,_=cv2.findContours(obj,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(obj,contour,-1,1,cv2.FILLED)
        options.append((score+.20*precision+.10*fill,k,obj,score))
    if not options: return rect,'box fallback',None
    _,k,obj,score=max(options,key=lambda p:p[0]); return obj,'SAM2.1-large',score


def shadow_mask(rgb, body, allowed):
    """Estimate local asphalt color and direction from dark body-adjacent patches."""
    dist=cv2.distanceTransform(1-body,cv2.DIST_L2,5); lab=cv2.cvtColor(rgb,cv2.COLOR_BGR2LAB).astype('float32')
    area=int(body.sum()); reach=max(8,min(64,round(np.sqrt(area)*.45)))
    ring=(dist>reach*.7)&(dist<=reach*1.8)&allowed
    if ring.sum()<40: return np.zeros_like(body),None
    anchor=np.median(lab[ring],axis=0); deficit=anchor[0]-lab[:,:,0]
    dark=(dist>0)&(dist<=reach)&allowed&(deficit>max(12,anchor[0]*.13))&(np.linalg.norm(lab[:,:,1:]-anchor[1:],axis=2)<13)
    def attached(m):
        _,labels=cv2.connectedComponents(m.astype('uint8')); ids=np.unique(labels[(dist<=1.42)&(dist>0)]); return np.isin(labels,ids[ids!=0])
    dark=attached(cv2.morphologyEx(dark.astype('uint8'),cv2.MORPH_OPEN,kernel(2)))
    yy,xx=np.nonzero(body); Y,X0=np.indices(body.shape); theta=np.arctan2(Y-yy.mean(),X0-xx.mean()); sector=((theta+np.pi)*6/np.pi).astype(int)%12
    weight=np.bincount(sector[dark],weights=deficit[dark],minlength=12)
    if not weight.any(): return np.zeros_like(body),None
    direction=(np.argmax(weight+np.roll(weight,1)+np.roll(weight,-1))+.5)*np.pi/6-np.pi
    dark=attached(dark&(np.cos(theta-direction)>.15)); capped=np.zeros_like(body)
    for contour in cv2.findContours(dark.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        w,h=cv2.minAreaRect(contour)[1]; short,long=sorted([w,h]);
        if short<3 or (short<10 and long>6*short): continue
        cv2.drawContours(capped,[contour],-1,1,cv2.FILLED)
    coords=np.flatnonzero(capped&dark); capped[:]=0
    capped.flat[coords[np.argsort(dist.flat[coords],kind='stable')[:int(area*.60)]]]=1
    return attached(capped).astype('uint8'),round(float(np.degrees(direction)),2)


def publish():
    rows=sorted(readj(OUT/'jobs.json'),key=lambda r:r['id']); frame=image(BASE); lot=lot_mask(readj(OUT/'lot.json'))
    reviewed=OUT/'review/vision-observations.json'
    if reviewed.exists():
        review=readj(reviewed)
        if review['preview_sha256']!=digest(OUT/'jobs.json'): raise ValueError('Review does not match current inventory')
        obs={v['id']:v for v in review['rows']}
        for row in rows:
            v=obs.get(row['id'])
            if v and v['bbox']==row['box']: row.update(decision=v['decision'],reason=v['reason'],**{'class':v['class']})
    keep=image(X/'lane2/keep_mask.png',0)>0; paint=image(X/'lane2/markings_label.png',0)>0
    paved=np.zeros(FRAME[::-1],np.uint8)
    for path in sorted((SHARED/'RE-007/masks').glob('ade-*.meta.json')):
        tile=readj(path); a,c,d,e=tile['box']; ids=[int(k) for k,v in tile['labels'].items() if v.lower() in {'road','parking lot','parking'}]
        if ids: paved[c:e,a:d]|=np.isin(image(path.with_name(path.name.replace('.meta.json','.png')),0),ids).astype(np.uint8)
    assert paved.any(),'No ADE asphalt evidence available'
    paved=cv2.dilate(paved,kernel(3))!=0
    owner=np.zeros(FRAME[::-1],np.uint16); quality=np.full(FRAME[::-1],-np.inf,np.float32)
    for row in rows:
        # Ownership is only a tie-break for overlapping SAM predictions; never add box pixels to an outline.
        reg=pad(row['box'],.65,20); x,y,r,b=reg; sub=np.s_[y:b,x:r]; obj,source,score=body_mask(row,reg)
        a,c,d,e=row['box']; Y,X0=np.ogrid[y:b,x:r]; key=-(2*(X0-(a+d)/2)/(d-a))**2-(2*(Y-(c+e)/2)/(e-c))**2
        key+=(score or 0); take=(obj!=0)&(key>quality[sub]); owner[sub][take]=row['id']; quality[sub][take]=key[take]
        row.update(mask_source=source,sam_score=score,region=reg)
    del quality
    # Reserve grown margins and shadows for the nearest owning body. Break exact ties by ID.
    alloc=owner.copy(); best=np.full(FRAME[::-1],np.inf,np.float32); masks={}
    for row in rows:
        x,y,r,b=row['region']; sub=np.s_[y:b,x:r]; n=row['id']; body=(owner[sub]==n).astype('uint8'); assert body.any(),n
        allowed=(lot[sub]!=0)&~keep[sub]&((owner[sub]==0)|(owner[sub]==n)); dist=cv2.distanceTransform(1-body,cv2.DIST_L2,5)
        grown=cv2.dilate(body,kernel(4)).astype(bool)&allowed; shadow,angle=shadow_mask(frame[sub],body,allowed&~paint[sub]&paved[sub]);
        if row['decision']!='remove': grown=body.astype(bool); shadow[:]=0; angle=None
        take=(grown|(shadow>0))&(dist<best[sub]); alloc[sub][take]=n; best[sub][take]=dist[take]
        masks[n]=(grown,shadow); row.update(shadow_direction_deg=angle,grow_px=4 if row['decision']=='remove' else 0)
    for folder in ('body','envelope'): (OUT/folder).mkdir(exist_ok=True)
    for row in rows:
        x,y,r,b=row.pop('region'); sub=np.s_[y:b,x:r]; n=row['id']; raw=owner[sub]==n; grown,shadow=masks[n]; exclusive=alloc[sub]==n
        env=(grown|(shadow>0))&exclusive
        # Count only pixels the shadow adds beyond the grow.
        row.update(body_px=int(raw.sum()),shadow_px=int((env&~grown).sum()),envelope_px=int(env.sum()),grown_px=int((grown&exclusive).sum()))
        for folder,m in [('body',raw),('envelope',env)]:
            row[folder]=f'{folder}/item_{n}.png'; full=np.zeros(FRAME[::-1],np.uint8); full[sub]=m*255
            if not cv2.imwrite(str(OUT/row[folder]),full,[cv2.IMWRITE_PNG_BILEVEL,1,cv2.IMWRITE_PNG_COMPRESSION,1]): raise OSError(row[folder])
    writej(OUT/'items.json',rows)


def main():
    import argparse,shutil
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--stage',choices=('prepare','publish','all'),default='all'); args=p.parse_args()
    cv2.setNumThreads(2)
    if args.stage in ('all','prepare'): prepare()
    if args.stage in ('all','publish'):
        publish()
        from verify import verify
        verify(OUT); shutil.rmtree(CACHE)


if __name__=='__main__': main()
