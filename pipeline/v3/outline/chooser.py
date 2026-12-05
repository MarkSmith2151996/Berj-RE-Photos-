"""Per-stretch evidence, negative-control vision review and native mask assembly."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .lot_outline_lines import TYPES, mask, px, take
from .vision import FONT, RULES, ask, crop

METHODS = ('map','lines','tracer')
METHOD_COLORS = ((255,0,255),(255,229,0),(0,255,255))
COLORS = {'certified line':(255,217,30),'methods agree':(65,230,109),
          'chosen by checker':(40,208,255),'uncertified':(248,69,180)}


def calibration(cs, traces):
    result = {}
    for name, samples in traces.items():
        result[name] = {}
        for t in (1,2,4):
            differences, den = [],0
            for c,(q,ok) in zip(cs,samples):
                ix = (c['src']>=2)&(c['typ']==t)
                den += np.count_nonzero(ix)
                differences.extend(np.linalg.norm(q[ix&ok]-c['q'][ix&ok],axis=1))
            d = np.asarray(differences)
            result[name][TYPES[t]] = dict(median=float(np.median(d)) if len(d) else None,
                p90=float(np.percentile(d,90)) if len(d) else None, matched=len(d), eligible=int(den))
    # Coverage penalty: abstentions cannot win merely by tracing one easy roof.
    def score(name):
        rows = list(result[name].values()); n = sum(r['eligible'] for r in rows)
        return sum((r['median'] or 0)*r['matched']+35*(r['eligible']-r['matched']) for r in rows)/max(1,n)
    return min(traces,key=score), result


def lsd_index(segs,s):
    d = segs[:,2:]-segs[:,:2]; raw = []; dirs = []
    for a,v in zip(segs[:,:2],d):
        length = np.linalg.norm(v)
        count = max(2,round(length/(3*s)))
        raw.extend(a+np.linspace(0,1,count)[:,None]*v)
        dirs.extend([v/length]*count)
    return (cKDTree(np.asarray(raw)),np.asarray(dirs)) if raw else (None,None)


def evaluate(q,n,t,prob,lab,index,s):
    near,far = q-2.5*s*n,q+2.5*s*n
    sharp = float(np.median(np.linalg.norm(take(lab,near)[:,0]-take(lab,far)[:,0],axis=1)))
    tree,dirs = index
    coverage = 0.
    if tree is not None:
        d,j = tree.query(q,k=min(6,len(dirs)))
        if d.ndim==1: d,j = d[:,None],j[:,None]
        coverage = float(((d<=4*s)&(abs((dirs[j]*n[:,None]).sum(2))<=.27)).any(1).mean())
    far_class = {1:1,2:2,4:3}.get(t)
    p_in = float(np.median(take(prob,q-8*s*n)[:,0,0]))
    p_out = float(np.median(take(prob,q+8*s*n)[:,0,far_class])) if far_class else 0.
    return dict(line_coverage=coverage,sharpness_lab=sharp,lot_inside=p_in,expected_outside=p_out)


def checker(img, jobs, root, s, cap, workers):
    root.mkdir(parents=True,exist_ok=True)
    import random
    rng = random.Random(35)
    batches = []
    for i in range(0,len(jobs),4):
        if len(batches)>=cap: break
        group = jobs[i:i+4]; control = max(group,key=lambda j:j['scores'][j['choice']]['sharpness_lab'])
        batches.append([(r,False) for r in group]+[(control,True)])
    prompt = (RULES+'\nEach panel has a C ID and shows up to three candidates A/B/C over the same image. '
              'Choose the line that follows the true pavement boundary for the central span, before the 3px inset. '
              'If none fits, or the correct boundary is not visible, answer "none". Look closely; do not pick the '
              'least bad candidate. Return only JSON, one key per panel, e.g. {"C000":"B","C001":"none"}. '
              'Do not use tools or image generation.')
    wins, audit = {},[]
    def one(pair):
        i,batch = pair
        rng = random.Random(35+i)
        rng.shuffle(batch)
        bdir = root/f'batch-{i:03}'; bdir.mkdir(exist_ok=True)
        paths, tags = [],{}
        for j,(r,bad) in enumerate(batch):
            tag = f'C{i*5+j:03}'; paths.append(bdir/f'{tag}.jpg')
            tile,origin,z = crop(img,r['candidates'][0].mean(0),px(250,s),3)
            panel = Image.new('RGB',(tile.width,tile.height+32),'#161616'); panel.paste(tile,(0,0))
            draw = ImageDraw.Draw(panel)
            order = [k for k,x in enumerate(r['scores']) if x is not None]; rng.shuffle(order)
            for k,source in enumerate(order):
                q = r['candidates'][source]
                if bad: q = r['candidates'][0]+(45+16*k)*s*r['normal']
                line = [tuple(pt) for pt in (q-origin)*z]
                draw.line(line,fill=METHOD_COLORS[k],width=3)
                draw.text((145+40*k,tile.height+3),chr(65+k),font=FONT,fill=METHOD_COLORS[k])
            draw.text((5,tile.height+3),tag,font=FONT,fill='white'); panel.save(paths[-1],quality=94)
            tags[tag] = r,bad,order
        response = ask(bdir,paths,prompt)
        accepted = all(response.get(k)=='none' for k,(_,bad,_) in tags.items() if bad)
        records = []
        for tag,(r,bad,order) in tags.items():
            ans = response.get(tag); source = None
            if accepted and not bad and isinstance(ans,str) and len(ans)==1 and ans in 'ABC':
                k = ord(ans)-65
                if k<len(order): source = order[k]
            records.append(dict(batch=i,id=tag,stretch=r['id'],planted_wrong=bad,response=ans,
                              batch_accepted=accepted,choice=METHODS[source] if source is not None else None,
                              ordered_methods=[METHODS[x] for x in order]))
        return records
    with ThreadPoolExecutor(workers) as pool:
        audit = [r for group in pool.map(one,enumerate(batches)) for r in group]
    wins = {r['stretch']:METHODS.index(r['choice']) for r in audit if r['choice']}
    picked = [r for r in audit if r['choice']]
    for i in range(0,len(picked),12):
        group = picked[i:i+12]; sheet = Image.new('RGB',(1250,330*((len(group)+3)//4)), '#181818')
        draw = ImageDraw.Draw(sheet)
        for j,r in enumerate(group):
            x,y = (j%4)*312,(j//4)*330
            with Image.open(root/f"batch-{r['batch']:03}"/f"{r['id']}.jpg") as tile:
                sheet.paste(tile.resize((304,304)),(x,y))
            draw.text((x,y+305),f"{r['stretch']} · {r['response']} = {r['choice']}",font=FONT,fill='white')
        sheet.save(root.parent/f'checker-{i//12+1:02}.jpg',quality=90)
    (root/'audit.json').write_text(json.dumps(audit,indent=2))
    return wins,audit


def choose(img,cs,trace,prob,lab,segs,root,cap=34,inset=3,workers=4):
    s = img.shape[1]/5280; index = lsd_index(segs,s)
    rows, jobs = [],[]; geom = [c['ps'].copy() for c in cs]
    for ci,(c,(tr,ok)) in enumerate(zip(cs,trace)):
        # Split on class/support changes and changes in direction, with bounded arc length.
        n = len(c['ps']); p = c['ps']
        vertices = cv.approxPolyDP(p.reshape(-1,1,2),5*s,True)[:,0]
        corners = [int(np.argmin(np.square(p-v).sum(1))) for v in vertices] if not c['small'] else []
        breaks = sorted({0,n,*corners,*((np.flatnonzero(np.diff(c['typ']))+1).tolist())})
        for a,b in zip(breaks,breaks[1:]):
            for ix in np.array_split(np.arange(a,b),max(1,int(np.ceil((b-a)/px(135,s))))):
                t = int(c['typ'][ix[0]]); normal = c['nrm'][ix]
                candidates = [p[ix],c['q'][ix],tr[ix]]
                enabled = [True,bool((c['src'][ix]>=2).mean()>=.7),bool(ok[ix].mean()>=.85)]
                scores = []
                for k,q in enumerate(candidates):
                    if not enabled[k]: scores.append(None); continue
                    evidence = evaluate(q,normal,t,prob,lab,index,s)
                    agree = [METHODS[j] for j,qq in enumerate(candidates) if k!=j and enabled[j]
                             and np.percentile(np.linalg.norm(q-qq,axis=1),90)<=4*s]
                    evidence['agree']=agree
                    evidence['score'] = (.35*evidence['line_coverage']+.22*min(evidence['sharpness_lab']/22,1)
                       +.15*evidence['lot_inside']+.18*evidence['expected_outside']+.10*bool(agree))
                    scores.append(evidence)
                ranks = sorted((k for k in range(3) if enabled[k]),key=lambda k:-scores[k]['score'])
                k = ranks[0]; ev = scores[k]; cert = 'uncertified'
                close = (len(ranks)>1 and not ev['agree'] and
                         ev['score']-scores[ranks[1]]['score']<=.12)
                eligible = len(ix)>=px(20,s) and not c['border'][ix].any() and t in (1,2,4)
                if eligible and not close:
                    if ev['line_coverage']>=.55 and ev['lot_inside']>=.5 and ev['expected_outside']>=.45:
                        cert = 'certified line'
                    elif ev['agree'] and ev['sharpness_lab']>=6 and ev['lot_inside']>=.45:
                        cert = 'methods agree'
                row = dict(id=f'S{len(rows):04}',ci=ci,ix=ix,edge_type=TYPES[t],scores=scores,choice=k,
                           certification=cert,normal=normal,candidates=candidates,inset=round(inset*s,4) if t in (1,4) else 0,
                           length=float(np.linalg.norm(np.roll(p,-1,axis=0)[ix]-p[ix],axis=1).sum()))
                if eligible and close and len(ix)>px(36,s): jobs.append(row)
                rows.append(row)
    wins,audit = checker(img,sorted(jobs,key=lambda r:-r['length']),root/'checker',s,cap,workers)
    for r in rows:
        if r['id'] in wins: r['choice']=wins[r['id']]; r['certification']='chosen by checker'
        ci,ix,k = r['ci'],r['ix'],r['choice']
        geom[ci][ix] = r['candidates'][k]-r['inset']*r['normal']
    # Ease offsets only at hard splice seams; don't globally blur building lines.
    for ci,c in enumerate(cs):
        q,p = geom[ci],c['ps']; delta = q-p
        jumps = np.linalg.norm(np.roll(delta,1,axis=0)-delta,axis=1)>5*s
        if jumps.any():
            win = np.logical_or.reduce([np.roll(jumps,i) for i in range(-px(4,s),px(4,s)+1)])
            q[win] = (p+gaussian_filter1d(delta,2*s,axis=0,mode='wrap'))[win]
    ledger = []; shares = defaultdict(lambda: dict.fromkeys(COLORS,0.0))
    for r in rows:
        q = geom[r['ci']][r['ix']]; share = shares[r['edge_type']]; share[r['certification']]+=r['length']
        ledger.append(dict(id=r['id'],edge_type=r['edge_type'],certification=r['certification'],
            source=METHODS[r['choice']],evidence=dict(zip(METHODS,r['scores'])),length=round(r['length'],2),
            inset_px=r['inset'],midpoint=q[len(q)//2].tolist(),points=np.round(q,2).tolist()))
    (root/'stretches.json').write_text(json.dumps(ledger,separators=(',',':')))
    return geom,rows,{t:{k:round(v/max(sum(r.values()),1),4) for k,v in r.items()} for t,r in shares.items()},audit


def overlays(img,cs,trace,geom,rows,root):
    shape = img.shape[:2]; s = shape[1]/5280
    for k,name in enumerate((*METHODS,'final')):
        out = img.copy()
        if name == 'final':
            paths = [(geom[r['ci']][r['ix']],COLORS[r['certification']]) for r in rows]; legend = COLORS
            polys = geom
        else:
            polys = [c['ps'] for c in cs] if k==0 else [c['q'] for c in cs] if k==1 else [q for q,_ in trace]
            support = [np.ones(len(c['ps']),bool) for c in cs] if k==0 else [c['src']>=2 for c in cs] if k==1 else [ok for _,ok in trace]
            paths = []
            for pts,ok in zip(polys,support):
                for ix in np.split(np.arange(len(pts)),np.flatnonzero(np.diff(ok))+1):
                    paths.append((pts[ix],METHOD_COLORS[k] if ok[ix[0]] else (165,165,165)))
            legend = {name:METHOD_COLORS[k],**({'map fallback':(165,165,165)} if k else {})}
        for pts,color in paths:
            if len(pts): cv.polylines(out,[np.round(pts).astype(np.int32)],False,color[::-1],px(4,s),cv.LINE_AA)
        width = min(shape[1],1900); preview = cv.resize(out,(width,round(shape[0]*width/shape[1])),interpolation=cv.INTER_AREA)
        preview = Image.fromarray(cv.cvtColor(preview,cv.COLOR_BGR2RGB)); d=ImageDraw.Draw(preview)
        for i,(label,color) in enumerate(legend.items()):
            y=12+i*28; d.rectangle((10,y,215,y+27),fill='#222222'); d.line((17,y+13,41,y+13),fill=color,width=4)
            d.text((49,y+1),label,font=FONT,fill='white')
        preview.save(root/('overlay.jpg' if k==3 else f'overlay-{name}.jpg'),quality=94)
        cv.imwrite(str(root/('lot.png' if k==3 else f'lot-{name}.png')),mask([dict(c,q=q) for c,q in zip(cs,polys)],shape))
