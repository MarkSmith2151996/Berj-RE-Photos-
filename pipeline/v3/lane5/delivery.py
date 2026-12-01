"""Private native-scale review crops, layered master and disclosure."""
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from protection import ZONES
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer

from .common import CFG, ORIGINAL, V1, load, save


def review(run, items, base, final):
    out = run/'delivery'
    out.mkdir(exist_ok=True)
    with Image.open(ORIGINAL) as src, Image.open(final) as after:
        w,h = src.size
        thumb = lambda im: im.resize((1024,round(1024*h/w)), Image.Resampling.LANCZOS)
        a,b = thumb(src),thumb(after)
        sheet = Image.new('RGB',(2048,a.height+24),'white')
        sheet.paste(a,(0,24)); sheet.paste(b,(1024,24))
        draw = ImageDraw.Draw(sheet); draw.text((5,4),'Original',fill='black'); draw.text((1029,4),'Final',fill='black')
        sheet.save(out/'before-after.jpg', quality=95)
        marked = after.copy(); draw = ImageDraw.Draw(marked)
        winners = {i['id'] for i in load(run/'assembly.json') if i.get('winner')}
        for item in items:
            box = item['bbox']; color = 'lime' if item['id'] in winners else 'yellow'
            draw.rectangle(box, outline=color,width=6)
            draw.text(box[:2],f"{item['id']} {'removed' if item['id'] in winners else 'kept'}",font_size=34,fill=color,stroke_width=2,stroke_fill='black')
        marked.thumbnail((2048,2048)); marked.save(out/'decision-sheet.jpg',quality=95)
        srcs = [src,Image.open(V1),Image.open(base),after]
        boxes = {name:[int(x*w),int(y*h),int(u*w),int(v*h)] for name,(x,y,u,v,_) in ZONES.items()}
        boxes.update({'corral-36':i['bbox'] for i in items if i['id']==36})
        for name,(x,y,u,v) in boxes.items():
            size = CFG['review_crop']; x = max(0,min(w-size,(x+u-size)//2)); y=max(0,min(h-size,(y+v-size)//2))
            sheet = Image.new('RGB',(size*4,size+24),'white')
            for j,(label,im) in enumerate(zip(('Original','V1','Selected base','Final'),srcs)):
                sheet.paste(im.crop((x,y,x+size,y+size)),(size*j,24)); ImageDraw.Draw(sheet).text((size*j+4,4),label,fill='black')
            folder=out/'native-crops'; folder.mkdir(exist_ok=True); sheet.save(folder/f'{name}.png')
        for im in srcs[1:3]: im.close()
        for label,width in [('2048',2048),('4000',4000),('full',w)]:
            after.resize((width,round(h*width/w)), Image.Resampling.LANCZOS).save(out/f'final_{label}.jpg',quality=95,subsampling=0)
    shutil.copyfile(ORIGINAL,out/'original.jpg')


def layered(run, base, window, final, keep):
    psd=PSDImage.new('RGB',tuple(CFG['frame']))
    def layer(name, im, x=0,y=0, visible=True):
        result=PixelLayer.frompil(im,psd,name=name,left=x,top=y); result.visible=visible
    def difference(name,a,b):
        from PIL import ImageChops
        old,new=Image.open(a),Image.open(b)
        diff=np.any(np.asarray(old)!=np.asarray(new),axis=2)
        alpha=Image.fromarray(diff.astype('uint8')*255); box=alpha.getbbox()
        if box:
            crop=new.crop(box); crop.putalpha(alpha.crop(box)); layer(name,crop,*box[:2])
        else: layer(name,Image.new('RGBA',(1,1)))
        old.close();new.close()
    layer('Daylight base',Image.open(base));difference('Window and lamp changes',base,window)
    for item in load(run/'assembly.json'):
        for c in sorted(item.get('layers',[]),key=lambda r:r['name']==item.get('winner')):
            layer(f"{item['id']} {c['name']}",Image.open(c['path']),*c['origin'],visible=c['name']==item.get('winner'))
    difference('Restored markings',run/'filled.png',run/'assembled.png')
    k=Image.open(keep); box=k.getbbox()
    if box:
        top=Image.open(base).crop(box);top.putalpha(k.crop(box));layer('Keep — protected source pixels',top,*box[:2])
    layer('Golden hour — medium (whole-frame weather enhancement)',Image.open(final))
    dest=run/'delivery/Fraser.psd';psd.save(dest)
    reopened=PSDImage.open(dest)
    if len(reopened)!=len(psd) or reopened.size!=psd.size: raise ValueError('PSD verification failed')
    save(run/'psd.json',{'layers':[l.name for l in reopened],'size':list(reopened.size)})
