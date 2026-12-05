"""Human review exports built from the exact recorded crops and selections."""
from PIL import Image, ImageColor, ImageDraw, ImageFont
import numpy as np

from .core import COLORS, Round, card
from .outline import Outline, SETTLEMENT, edge


def overlay(photo, lot, attribution, dest):
    import cv2 as cv

    canvas = photo.copy()
    rim = edge(lot)
    for i,color in enumerate(SETTLEMENT.values(),1):
        pixels = cv.dilate((rim & (attribution==i)).astype('uint8'),np.ones((5,5),'uint8')) != 0
        canvas[pixels] = ImageColor.getrgb(color)
    canvas[rim & (attribution==0)] = ImageColor.getrgb(SETTLEMENT['unresolved'])
    im = Image.fromarray(canvas)
    im.thumbnail((2200,2200),Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype('DejaVuSans.ttf',20)
    d.rectangle((12,12,205,145),fill='#171717')
    for i,(key,color) in enumerate(SETTLEMENT.items()):
        y = 19+i*30
        d.line((20,y+12,47,y+12),fill=color,width=4)
        d.text((56,y),key,font=font,fill='white')
    im.save(dest,quality=94)


def sheets(photo, masks, sectors, rows, final, fallback, output):
    by_id = {s.id:s for s in sectors}
    scale = photo.shape[1]/5280
    for mode in ('votes','redo'):
        subset = [r for r in rows if r[mode]]
        for first in range(0,max(1,len(subset)),5):
            cards = []
            for r in subset[first:first+5]:
                sec = by_id[r['id']]
                if mode == 'votes':
                    opts = {k:v[sec.region] for k,v in masks.items()}
                    votes = ' | '.join(f"{v['agent']}: {v['vote'] or 'missing'}"+
                                       (' (discarded)' if v['discard'] else '') for v in r['votes'])
                    title = f"{sec.id} — {votes} — {r['settlement']}: {r['winner']}"
                else:
                    opts = {'Before':masks[fallback][sec.region],'After':final[sec.region]}
                    title = f"{sec.id} — {r['redo']['outcome']} — {r['settlement']}: {r['winner']}"
                entries = [(k,k,COLORS[i%len(COLORS)]) for i,k in enumerate(opts)]
                cards.append(card(photo,Round(sec,opts),Outline(),scale,title,entries,width=360))
            w = max(1000,*(im.width for im in cards)) if cards else 1000
            im = Image.new('RGB',(w,max(100,sum(c.height+8 for c in cards))),'#171717')
            y = 0
            for c in cards:
                im.paste(c,(0,y))
                y += c.height+8
            if not cards:
                ImageDraw.Draw(im).text((16,25),f'No sectors in {mode} phase.',fill='white')
            im.save(output/f'{mode}-sheet-{first//5+1:02}.jpg',quality=88)
