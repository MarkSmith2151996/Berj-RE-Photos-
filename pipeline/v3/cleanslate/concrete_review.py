"""Fraser review recipe; all client assets and generated files stay in the exchange."""
from __future__ import annotations

import argparse
import base64
import json
import random
import subprocess
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from . import concrete as c
from .concrete import Stack, blend
from .whole_lot_review import SIGNS, CROPS
from .whole_lot import NATIVE, SIZE


def native(points):
    return np.rint(np.asarray(points)*np.divide(NATIVE,SIZE)).astype(np.int32)

BOXES = {'L1':(0,430,1449,1086), 'W':(0,497,570,918),
         'C':(402,491,998,938), 'NE':(825,449,1449,917),
         'SE':(692,700,1449,1086)}
TILES = ('W','C','NE','SE')


def rect(box):
    return tuple(native(np.asarray(box).reshape(2,2)).ravel())


def overlay(base, masks, path):
    from PIL import Image, ImageDraw
    im = base.copy()
    for title, mask, color in masks:
        im[mask] = c.u8(im[mask]*.55+np.asarray(color)*.45)
    im = cv.resize(im,(1392,round(im.shape[0]*1392/im.shape[1])),interpolation=cv.INTER_AREA)
    result = Image.new('RGB',(im.shape[1],im.shape[0]+25),'#161922')
    result.paste(Image.fromarray(im[:,:,::-1]),(0,25))
    ImageDraw.Draw(result).text((7,6),'   |   '.join(t for t,_,_ in masks), fill='white')
    result.save(path,quality=93,subsampling=0)


def setup(out, base_path):
    base = c.image(base_path)
    previous = out.parent/'RE-030/masks'
    m = {k:c.image(previous/f'{k}.png',0)>0 for k in ('lot','grass','keep','body','shadow','paint','puddle','removal')}
    lot0 = m['lot'].copy()
    lot = lot0 & ~m['grass']
    for box in SIGNS.values():
        x,y,r,b=rect(box); lot[y:b,x:r]=False
    # Context sides facing the road and detached storefronts preserve the
    # outlines from the pavement side; avoid using unverified building pixels.
    exclusion = m['removal'] | m['body'] | m['shadow']
    keep = m['keep'] & ~c.dilate(m['body'],3)
    m.update(lot=lot, keep=keep & lot, occluded=exclusion)
    # Retain front grass and its bounding curb/sidewalk, detached-island
    # fixtures, plus the lot itself. Be conservative along building frontages.
    context = lot | (m['grass'] & c.dilate(lot,170))
    edge = c.dilate(lot,12) & ~lot
    front = np.zeros(lot.shape,np.uint8)
    cv.fillPoly(front,[native([(0,683),(440,820),(619,895),(973,1018),(1449,1070),(1449,1086),(0,1086)])],1)
    edge &= (front>0) | c.dilate(m['grass'],9)
    context |= edge | (keep & (lot | c.dilate(m['grass'],28)))
    fixed = ((edge | m['grass']) & c.dilate(lot,28) | m['keep']) & ~c.dilate(exclusion,6)
    m.update(context=context,fixed=fixed & context)
    (out/'masks').mkdir(exist_ok=True)
    for k,a in m.items(): c.write(out/'masks'/f'{k}.png',a.astype('uint8')*255)
    overlay(base,[('blue: lot',lot,(255,115,30)),('pink: object/shadow exclusion',exclusion,(170,25,255)),
                  ('cyan: keep inside lot',m['keep'],(255,245,0)),('yellow: paint',m['paint'] & lot,(0,220,255))],out/'masks_overlay.jpg')
    cover = np.zeros(lot.shape,bool)
    for k,box in BOXES.items():
        nbox = rect(box)
        c.prepare(base,context,fixed,nbox,out/'generation'/k)
        if k in TILES:
            x,y,r,b = c.frame_43(nbox)
            cover[max(0,y):b,max(0,x):r] = True
    c.dump(out/'setup.json',dict(base_sha256=c.sha(base_path),lot_before=int(lot0.sum()),lot_after=int(lot.sum()),
              cut_lot_pixels=int((lot0 & ~lot).sum()), uncovered_l2=int((lot & ~cover).sum()),
              pixels={k:int(v.sum()) for k,v in m.items()},preset=c.PRESET))


def load(path):
    return json.loads(path.read_text())


def plate(out, source, masks, name):
    if name=='A':
        path=out.parent/'RE-028/A2/aligned.png'
        return c.image(path),dict(source=str(path),source_sha256=c.sha(path))
    tiles=[]; stats={}
    for k in ('L1',) if name=='L1' else TILES:
        job=out/'generation'/k
        errors=[]
        for receipt in sorted(job.glob('*/receipt.json'),reverse=True):
            if not load(receipt)['accepted']: continue
            box=tuple(load(job/'crop.json')['xyxy']); generated=c.image(receipt.parent/'raw.png')
            try:
                reference=load(receipt.parent/'request.json')['referenced_image_paths'][0]
                im,valid,t=c.align(c.image(Path(reference)),c.image(job/'fixed.png',0)>0,generated)
            except ValueError as e:
                errors.append(str(e)); continue
            t.update(receipt=str(receipt.relative_to(out)),generated_size=list(generated.shape[1::-1]),rejected_attempts=errors)
            stats[k]=t; tiles.append((box,im,valid)); break
        else:
            stats[k]={'blocked':errors or ['No audited built-in generation']}
    c.dump(out/f'{name}_alignment.json',stats)
    if len(tiles)!=(1 if name=='L1' else len(TILES)):
        raise ValueError(f'{name} missing one or more aligned tiles; see alignment receipt')
    result,covered,gains=c.merge_tiles(source.shape,tiles,masks['lot'])
    gaps=masks['lot'] & ~covered
    # At the outer raster edge, a sound transform may leave a sliver uncovered.
    # Retain V1 there rather than fabricate extrapolated data.
    result[gaps]=source[gaps]
    return result,dict(alignment=stats,tone=gains,uncovered_lot=int(gaps.sum()))


def extract(base,m):
    x,y,w,h=cv.boundingRect(m['lot'].astype('uint8')); sl=np.s_[y:y+h,x:x+w]
    q={k:v[sl] for k,v in m.items()}; v=base[sl]
    clean=q['lot'] & ~c.dilate(q['occluded'] | q['keep'],5)
    open_area=clean & ~c.dilate(q['paint'],3)
    elements=c.conditions(v,open_area,q['puddle']); paint=q['paint'] & clean
    n,labs,stats,_=cv.connectedComponentsWithStats(paint.astype('uint8'),8)
    for i,(a,b,ww,hh,area) in enumerate(stats[1:],1):
        a,b,ww,hh,area=map(int,(a,b,ww,hh,area))
        elements.append(('paint',(a,b,a+ww,b+hh),labs[b:b+hh,a:a+ww]==i,area))
    return (x,y),sl,open_area,clean,elements


DISCLOSURE='Digitally altered, marketing rendering: vehicles, people and debris removed; parking lines removed; pavement condition kept from the original photo.'
PALETTE={'cracks':(230,80,230),'joints':(255,220,35),'patches':(35,35,250),'stains':(20,165,255),'puddles':(255,125,20)}


def build(out,base_path,name):
    from PIL import Image
    base=c.image(base_path)
    m={k:c.image(out/'masks'/f'{k}.png',0)>0 for k in ('lot','occluded','keep','paint','puddle')}
    cleared,plate_report=plate(out,base,m,name)
    dest=out/name
    st=Stack(dest,base); alpha=c.inward(m['lot'],c.PRESET['edge'])
    st.add('Cleared lot',cleared,alpha)
    c.write(dest/'cleared_only.png',st.frame)
    origin,sl,open_area,clean,elements=extract(base,m)
    rgb=base[sl]
    counts=Counter(k for k,*_ in elements)
    if name=='A':
        colors={k:np.zeros(m['lot'].shape,bool) for k in c.TYPES}
        rows=[]; ox,oy=origin
        for j,(typ,(x,y,r,b),mask,area) in enumerate(elements,1):
            rows.append(dict(id=j,type=typ,xyxy=[x+ox,y+oy,r+ox,b+oy],pixels=area))
            if typ!='paint': colors[typ][y+oy:b+oy,x+ox:r+ox] |= mask
        c.dump(out/'condition_elements.json',rows)
        overlay(base,[(k,colors[k],color) for k,color in PALETTE.items()],out/'conditions_overlay.jpg')
    # Conditions cannot borrow pixels from paint, shadow cutouts or fixtures;
    # paint receives its own wider source-visible mask and stays switched off.
    painted=[e for e in elements if e[0]=='paint']
    layers=c.condition_layers(rgb,cleared[sl],open_area,[e for e in elements if e[0]!='paint'])
    paint=c.condition_layers(rgb,cleared[sl],clean,painted,ring_allowed=open_area)["paint"]
    for k in c.TYPES:
        st.add(k.title(),*layers[k],origin=origin)
    closed=st.frame.copy()
    st.add('Paint (source visible only)',*paint,origin=origin,visible=False)
    depth=[]; gray=[]
    for im in (rgb,cleared[sl]):
        g=cv.cvtColor(im,cv.COLOR_BGR2GRAY).astype(np.float32)
        gray.append(g-cv.GaussianBlur(g,(0,0),1.3))
    robust=open_area & ~m['puddle'][sl] & (np.abs(gray[0])<8)
    for yy in np.array_split(np.arange(len(robust)),4):
        valid=robust[yy]; n=int(valid.sum())
        if n:
            ref=float(np.std(gray[0][yy][valid])); test=float(np.std(gray[1][yy][valid]))
            depth.append(dict(y=[int(yy[0])+origin[1],int(yy[-1])+origin[1]],pixels=n,ratio=test/max(.001,ref)))
    fine=c.u8(closed[sl].astype('float32')+np.clip(gray[0],-6,6)[...,None]); ga=c.inward(robust,4)
    st.add('Fine grain (source visible only)',fine,ga,origin=origin,visible=False)
    st.add('Keep — source visible fixtures and shadows',base,m['keep'].astype('uint8')*255)
    c.write(dest/'master.png',st.frame)
    im=Image.open(dest/'master.png'); im.resize((2048,round(im.height*2048/im.width)),Image.Resampling.LANCZOS).save(dest/'2048.jpg',quality=92,subsampling=0)
    (dest/'disclosure.txt').write_text(DISCLOSURE+'\n')
    change=np.any(base!=st.frame,axis=2)
    signs={k:int(change[y:b,x:r].sum()) for k,box in SIGNS.items() for x,y,r,b in [rect(box)]}
    check=dict(plate=plate_report,changed_outside_lot=int((change & ~m['lot']).sum()),signs=signs,
               element_counts={k:counts.get(k,0) for k in c.TYPES+('paint',)},sharpness=depth,layer_order=st.layers)
    c.dump(dest/'checks.json',check)
    assert not check['changed_outside_lot'] and not any(signs.values())
    assert np.array_equal(restack(base,dest),c.image(dest/'master.png'))


def restack(base,dest):
    frame=base.copy()
    for row in load(dest/'checks.json')['layer_order']:
        if not row.get('visible',True): continue
        px=c.image(dest/row['path'],cv.IMREAD_UNCHANGED); x,y=row['xy']; h,w=px.shape[:2]
        view=frame[y:y+h,x:x+w]; view[:]=blend(view,px[:,:,:3],px[:,:,3])
    return frame


def available(out):
    return [k for k in ('A','L1','L2') if (out/k/'master.png').is_file()]


def psd(out,base_path):
    from PIL import Image
    from psd_tools import PSDImage
    from psd_tools.api.layers import Group,PixelLayer
    from psd_tools.constants import Compression
    builds=available(out)
    loadrgb=lambda p:Image.open(p).convert('RGB')
    doc=PSDImage.frompil(loadrgb(out/builds[0]/'master.png').convert('RGBA'))
    PixelLayer.frompil(loadrgb(base_path),doc,name='Frozen daylight V1',compression=Compression.ZIP)
    for k in builds:
        group=Group.new(doc,k); group.visible=k==builds[0]
        for row in load(out/k/'checks.json')['layer_order']:
            x,y=row['xy']
            layer=PixelLayer.frompil(Image.open(out/k/row['path']).convert('RGBA'),group,
                                     name=row['name'],left=x,top=y,compression=Compression.ZIP)
            layer.visible=row.get('visible',True)
    doc._update_record()
    path=out/'Fraser_RE-031.psd'
    with path.open('wb') as f: doc._record.write(f)
    doc=PSDImage.open(path)
    assert np.array_equal(np.asarray(doc.topil().convert('RGB')),np.asarray(loadrgb(out/builds[0]/'master.png')))
    base=np.asarray(doc[0].topil().convert('RGB'))
    proof={}
    for group in list(doc)[1:]:
        rgb=base.copy(); hidden=[]
        for layer in group:
            if not layer.visible:
                hidden.append(layer.name); continue
            x,y,r,b=layer.bbox; px=np.asarray(layer.topil().convert('RGBA'))
            rgb[y:b,x:r]=blend(rgb[y:b,x:r],px[:,:,:3],px[:,:,3])
        n=int(np.any(rgb!=np.asarray(loadrgb(out/group.name/'master.png')),axis=2).sum())
        proof[group.name]=dict(pixel_differences=n,hidden=hidden,visible=group.visible)
        assert n==0 and len(hidden)==2
    c.dump(out/'psd_verify.json',proof)


SHEETS=('masks_overlay','conditions_overlay','compare_full','compare_truck','compare_center','compare_cracks','compare_signs')
WINDOWS={**CROPS,'cracks':(444,792,597,869),'east':(1184,536,1280,592),'savvy':(1059,863,1170,952),'corrals':(946,601,1090,679)}


def sheets(out,base_path):
    from PIL import Image,ImageDraw,ImageFont
    builds=available(out)
    ims={'V1':Image.open(base_path).convert('RGB'),**{k:Image.open(out/k/'master.png').convert('RGB') for k in builds}}
    def panel(im, box, w):
        if box: im=im.crop(box)
        return im.resize((w,round(im.height*w/im.width)),Image.Resampling.LANCZOS)
    def join(rows,path):
        w=max(sum(i.width+4 for _,i in r)-4 for r in rows)
        h=sum(max(i.height for _,i in r)+26 for r in rows)
        result=Image.new('RGB',(w,h),'#181b22'); d=ImageDraw.Draw(result); y=0
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
        for row in rows:
            x=0
            for label,im in row:
                d.text((x+3,y+4),label,fill='white',font=font); result.paste(im,(x,y+23)); x+=im.width+4
            y+=max(i.height for _,i in row)+26
        result.save(path,quality=94,subsampling=0)
    pw=(1392-4*(len(ims)-1))//len(ims)
    for name in ('full','truck','center'):
        box=rect(WINDOWS[name]) if name!='full' else None
        join([[(k,panel(im,box,pw)) for k,im in ims.items()]],out/f'compare_{name}.jpg')
    join([[(f'{k}: {title}',panel(im,rect(box),pw)) for k,im in ims.items()] for title,box in SIGNS.items()],out/'compare_signs.jpg')
    box=rect(WINDOWS['cracks'])
    join([[('V1',panel(ims['V1'],box,460)),(f'{k}: cleared only',panel(Image.open(out/k/'cleared_only.png'),box,460)),
           (f'{k}: + condition',panel(ims[k],box,460))] for k in builds],out/'compare_cracks.jpg')
    blind=out/'blind'; blind.mkdir(exist_ok=True)
    order=builds.copy(); random.Random(311403).shuffle(order)
    key=dict(zip('XYZ',order)); c.dump(out/'blind_key.json',key)
    for zone in ('truck','center','cracks'):
        join([[(label,panel(ims[k],rect(WINDOWS[zone]),460)) for label,k in key.items()]],blind/f'{zone}.jpg')
    zoom=out/'native_200'; zoom.mkdir(exist_ok=True)
    ledger=load(out.parent/'RE-030/mask_ledger.json')
    for target in ledger['prior_targets']:
        x,y,r,b=target['bbox']; box=(max(0,x-14),max(0,y-14),min(5280,r+14),min(3956,b+14))
        crops=[(k,im.crop(box)) for k,im in ims.items()]
        join([[(k,im.resize((im.width*2,im.height*2),Image.Resampling.NEAREST))] for k,im in crops],zoom/f'{target["id"]}.jpg')


def deliver(out):
    from PIL import Image
    repo='MarkSmith2151996/ourlian-review'
    view=json.loads(subprocess.check_output(['gh','repo','view',repo,'--json','isPrivate,defaultBranchRef']))
    assert view['isPrivate'] and view['defaultBranchRef']['name']=='main'
    proof={}
    for name in SHEETS:
        path=out/f'{name}.jpg'; width=Image.open(path).width; assert width<=1400
        data=path.read_bytes(); endpoint=f'repos/{repo}/contents/RE-031/{path.name}'
        raw=['gh','api','-H','Accept: application/vnd.github.raw',endpoint]
        existing=subprocess.run(raw,capture_output=True)
        if existing.returncode and b'404' in existing.stderr:
            payload=dict(message=f'RE-031 Fraser private review: {path.name}',content=base64.b64encode(data).decode())
            subprocess.run(['gh','api','-X','PUT',endpoint,'--input','-'],input=json.dumps(payload),text=True,check=True,capture_output=True)
        assert subprocess.check_output(raw)==data
        proof[path.name]=dict(sha256=c.sha(path),width=width,url=f'https://github.com/{repo}/blob/main/RE-031/{path.name}')
        c.dump(out/'private_delivery.json',proof)


def dispatch(a,out,p):
    if a.mode=='build': build(out,a.base,a.name)
    elif a.mode=='restack': c.write(out/a.name/'restacked.png',restack(c.image(a.base),out/a.name))
    elif a.mode=='psd': psd(out,a.base)
    elif a.mode=='sheets': sheets(out,a.base)
    elif a.mode=='deliver': deliver(out)
    elif a.mode=='blind':
        from .whole_lot import codex
        blind=(out/'blind').resolve()
        codex(blind,[blind/f'{k}.jpg' for k in ('truck','center','cracks')],
              'Rank the anonymous columns in these three sheets by how much they look like a real photo with nothing edited. '
              'Give a single overall ranking and zone-specific evidence: pavement texture, halos, clipped objects, curbs/fixtures, and seams. '
              'Base the ranking only on the three attached images. Do not read files or look up any key. Reply directly without tool calls.',vision=True)
    elif a.mode=='detect':
        from .whole_lot import detect
        d=out/a.name
        detect(d/'master.png',c.image(out/'masks/lot.png',0)>0,out.parent/'RE-028/yolo11x-seg.pt',d/'detections.json')
    else: p.error('Unknown stage')


def main():
    cv.setNumThreads(4)
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('out',type=Path); p.add_argument('mode'); p.add_argument('name',nargs='?')
    p.add_argument('--base',type=Path,default=Path('review/RE-002/V1.png'))
    p.add_argument('--attempt',default='attempt1')
    p.add_argument('--unmasked',action='store_true')
    a=p.parse_args(); out=a.out.resolve()
    if a.mode=='setup': setup(out,a.base)
    elif a.mode=='generate':
        if len(list((out/'generation').glob('*/*/request.json'))) >= c.PRESET['max_generations']:
            p.error('Generation budget exhausted')
        job=out/'generation'/a.name
        alternate=None
        if a.unmasked:
            alternate=job/'input_unmasked.png'
            c.write(alternate,c.crop(c.image(a.base),tuple(load(job/'crop.json')['xyxy']),c.PRESET['gray']))
        c.generate(job,a.attempt,alternate=alternate)
    else: dispatch(a,out,p)


if __name__=='__main__': main()
