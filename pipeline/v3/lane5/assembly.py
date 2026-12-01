"""Build a masked layer per option. Unjudged/uncertain objects are retained."""
from pathlib import Path
import cv2
import numpy as np
from .common import V1,X,digest,image,load,png,reserve
from .gates import judge


def select(run,item,invroot,keep):
    from checks.leftover import check_leftover
    from lane4.local_fill import fill_patch,fill_lama
    iid=item['id'];frame=image(run/'windows.png');mask=image(run/f'masks/{iid}.png',True)
    env=image(invroot/item['mask'],True);k=image(keep,True);x,y,w,h=cv2.boundingRect(mask)
    row={'id':iid,'layers':[],'issues':[],'reason':'No approved candidate'}
    if not w:return row
    label=cv2.imread(str(X/'lane2/markings_label.png'),-1);mapping=load(X/'lane2/markings_map.json')
    if item.get('symbol_overlap') or item.get('hatched_overlap'):row['reason']='Complex markings';return row
    if label is None or label.shape!=env.shape:raise ValueError('Invalid markings label frame')
    # Without a resolved class for an overlapping mark, retain rather than guess.
    if np.any((label!=0) & (env!=0)):
        row['reason']='Envelope touches mapped paint; retain pending line/symbol review';return row
    if iid==36 or iid==50:
        row['reason']='Fraser corral / hatch risk identified in prior evidence; retain';return row
    out=run/f'items/{iid}';sl=np.s_[y:y+h,x:x+w];alpha=mask[sl];passed=[]
    def consider(name,crop):
        if crop.shape!=(h,w,3) or crop.dtype!=np.uint8:raise ValueError('Candidate dimensions/type mismatch')
        result=frame.copy();np.copyto(result[sl],crop,where=(alpha!=0)[...,None]);p=out/f'{name}.png';png(p,np.dstack((result[sl],alpha)))
        r=check_leftover(result,env,out/name,item_id=iid,ring_exclude=k);row['layers'].append({'name':name,'origin':[x,y],'path':str(p),'check':str(out/name/'metrics.json')})
        if r['pass']:passed.append((r['metrics']['low_band_abs_p95'],name,p))
    for name,fn in [('patch',fill_patch),('lama',fill_lama)]:
        try:consider(name,fn(frame.copy(),mask)[sl])
        except (RuntimeError,ValueError,OSError,ImportError) as exc:row['issues'].append(f'{name}: {exc}')
    if digest(run/'base.png')==digest(V1):
        for j,c in enumerate(load(run/'candidate-index.json').get('crops',[])):
            a,b,u,v=c['bbox'];
            if not(a<=x and b<=y and u>=x+w and v>=y+h):continue
            for n,entry in enumerate(c['candidates']):
                if not entry.get('path'):continue
                im=cv2.imread(str(X/'lane3'/entry['path']))
                if im is not None and im.shape[:2]==(v-b,u-a):consider(f'gpt-{j}-{n}',im[y-b:y-b+h,x-a:x-a+w])
    for attempt in range(3):
        if len(passed)>=2 or (attempt==0 and digest(run/'base.png')==digest(V1)): 
            if len(passed)>=2:break
            continue
        key=f'item-{iid}-fill-{attempt}';a=max(0,x-96);b=max(0,y-96);u=min(frame.shape[1],x+w+96);v=min(len(frame),y+h+96)
        if not reserve(run,'fill',key):continue
        from lane3.gpt_fill import generate
        r=generate(frame,[{'crop_id':key,'box':[a,b,u,v],'output_dir':out/'generated','mask':mask[b:v,a:u]}],'c',1)[0]
        if r['registered']:consider(key,cv2.imread(r['registered'])[y-b:y-b+h,x-a:x-a+w])
        else:row['issues'].append(r.get('blocked','generation failed'))
    if len(passed)>=2:
        choices={}
        for _,name,p in sorted(passed)[:2]:
            im=frame.copy();im[sl]=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)[...,:3];choices[name]=im
        box=[max(0,x-48),max(0,y-48),min(frame.shape[1],x+w+48),min(len(frame),y+h+48)]
        win=judge(run,f'item-{iid}-blind',choices,[box],'Which removal leaves realistic asphalt and intact markings with no vehicle, shadow, seam, or invented structure?')
        if win:row.update(winner=win,reason='Passed leftover and independent blind review')
    return row
