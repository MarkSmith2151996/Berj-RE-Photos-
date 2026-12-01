"""Render native-scale best-of evidence and run blinded Codex comparisons."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

from .run import BASE, OUT, load

PROMPT = ('Read-only blind review. No tools, photo edits, image generation, or inspection of files. '
          'Use the attached images only. Each pair is a numbered native-resolution V1 source crop and '
          'its shuffled A/B/C candidates. Rank the candidates best to worst for the numbered temporary '
          'vehicle/person removal, realistic asphalt, unchanged permanent features, and correct parking '
          'stripe continuation. Nearby retained vehicles are not automatically a defect. Reject visible '
          'remnants, seams, fabricated markings, or damaged permanent features. If uncertain, pass=false. '
          'Return JSON only: {"items":[{"id":19,"rank":["A","B","C"],"pass":false,"reason":"specific visible evidence"}]}. '
          'Use the actual item numbers and visible candidate labels, exactly once each.')


def render(iid):
    from PIL import Image, ImageDraw
    from .gpt_fill import read
    from pipeline.v3.checks.blind_compare import blind_compare

    rows = load(OUT/'ranked.json')[str(iid)][:3]
    if not rows:
        return
    root = OUT/'review'
    root.mkdir(exist_ok=True)
    folder = root/f'item-{iid:02}'
    folder.mkdir(exist_ok=True)
    a,b,c,d = rows[0]['leftover']['metrics']['bbox']
    source = Image.open(OUT/rows[0]['source']).convert('RGB')
    source_with_label = Image.new('RGB',(max(source.width, 100),source.height+24),'white')
    source_with_label.paste(source,(0,24))
    ImageDraw.Draw(source_with_label).text((5,5),f'Item {iid} / V1', fill='black')
    source_with_label.save(folder/'source.png')
    views = [('V1', source)]
    for typ, row in [('BEST',rows[0]), ('WORST', load(OUT/'ranked.json')[str(iid)][-1])]:
        views.append((f'{typ} {row["variant"]} / {row["size"]}', Image.open(OUT/row['review']).convert('RGB')))
    sheet = Image.new('RGB', (sum(max(126,im.width)+8 for _,im in views), max(im.height for _,im in views)+30),'white')
    x=0
    for label, im in views:
        ImageDraw.Draw(sheet).text((x+4,5),label,fill='black')
        sheet.paste(im,(x+4,24)); x+=max(126,im.width)+8
    sheet.save(folder/'best-worst-100pct.png')
    if len(rows)<2:
        return
    base = read(BASE)
    options = {}
    for r in rows:
        if [a,b,c,d] != r['leftover']['metrics']['bbox']:
            raise ValueError(f'Mixed scoring envelopes for {iid}')
        option = base.copy()
        option[b:d,a:c] = read(OUT/r['review'])
        options[r['review']] = option
    blind_compare(options, [(a,b,c,d)], folder/'blind', root/f'private-key-{iid:02}.json')


def run_vision(ids):
    from .gpt_fill import call
    root=OUT/'review'
    panels=[]
    for i in ids:
        folder = root/f'item-{i:02}'
        panels.extend([folder/'source.png',folder/'blind/blind-100pct.png'])
    dest = root/('vision-'+'-'.join(map(str,ids))+'.json')
    if not dest.with_suffix('.receipt.json').exists():
        call(panels, PROMPT+' The item numbers in attachment order are '+', '.join(map(str,ids))+'.',dest,vision=True,timeout=180)


def aggregate():
    from .gpt_fill import dump
    root=OUT/'review'
    ranked=load(OUT/'ranked.json')
    lookup={r['review']:r for rows in ranked.values() for r in rows}
    items={}; errors=[]; seconds=[]
    for receipt in sorted(root.glob('vision-*.receipt.json')):
        rec=load(receipt)
        seconds.append(rec['seconds'])
        file=Path(rec['output'])
        expected={int(i) for i in file.stem.split('-')[1:]}
        try:
            if not rec['accepted'] or rec['tool_calls']:
                raise ValueError('Failed vision session or unexpected imagegen call')
            text=file.read_text().strip()
            data=json.loads(text.removeprefix('```json').removeprefix('```').removesuffix('```').strip())
            if {i['id'] for i in data['items']} != expected or len(data['items']) != len(expected):
                raise ValueError('Vision response item IDs do not match input')
            for i in data['items']:
                key=load(root/f'private-key-{i["id"]:02}.json')['labels']
                if sorted(i['rank'])!=sorted(key) or type(i['pass']) is not bool or not i['reason']:
                    raise ValueError(f'Invalid verdict for {i["id"]}')
            for i in data['items']:
                key=load(root/f'private-key-{i["id"]:02}.json')['labels']
                row=lookup[key[i['rank'][0]]]
                items[str(i['id'])]=dict(i, winner=row['review'], variant=row['variant'], size=row['size'], group=row['group'],
                                         leftover_pass=row['leftover']['pass'], identity_pass=row['identity']['pass'],
                                         native_comparison=f'review/item-{i["id"]:02}/blind/blind-100pct.png')
        except (ValueError, KeyError, TypeError, OSError) as exc:
            errors.append({'receipt':str(receipt), 'error':str(exc)})
    summary={'vision_sessions':len(seconds),'sum_session_seconds':sum(seconds),'valid_items':len(items),
             'errors':errors,'visual_wins':dict(Counter(f"{r['group']} / {r['variant']} / {r['size']}" for r in items.values())),
             'vision_pass_ids':[i for i,r in items.items() if r['pass']],
             'joint_pass_ids':[i for i,r in items.items() if r['pass'] and r['leftover_pass'] and r['identity_pass']], 'items':items}
    dump(root/'vision-summary.json',summary)
    index=['# Per-item clean-plate review (100%)','', '| Item | Scored | Blind winner | Best/worst by numeric screen |','|---|---:|---|---|']
    for i, rows in ranked.items():
        q=items.get(i)
        winner=f"[{q['variant']} / {q['size']}]({q['winner']})" if q else '—'
        best=f'[Compare](review/item-{int(i):02}/best-worst-100pct.png)' if rows else 'Blocked'
        index.append(f'| {i} | {len(rows)} | {winner} | {best} |')
    (OUT/'best-of.md').write_text('\n'.join(index)+'\n')
    print({k:v for k,v in summary.items() if k!='items'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['all','item','aggregate','vision']);p.add_argument('ids',nargs='*',type=int)
    a=p.parse_args()
    if a.action=='all':
        started=time.monotonic()
        ids=[int(i) for i,r in sorted(load(OUT/'ranked.json').items(),key=lambda r:int(r[0])) if r]
        for i in ids:
            subprocess.run([sys.executable,'-B','-m',__spec__.name,'item',str(i)],check=True)
        comparable=[i for i in ids if (OUT/'review'/f'item-{i:02}'/'blind/blind-100pct.png').is_file()]
        groups = [comparable[j:j+3] for j in range(0,len(comparable),3)]
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda g:subprocess.run([sys.executable,'-B','-m',__spec__.name,'vision',*map(str,g)],check=True),groups))
        aggregate()
        print(f'Review wall seconds: {time.monotonic()-started:.2f}',flush=True)
    elif a.action=='item':
        render(a.ids[0])
    elif a.action=='vision':
        run_vision(a.ids)
    else:
        aggregate()
