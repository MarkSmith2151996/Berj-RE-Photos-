"""Subscription Codex CLI and artifact validation. No paid API fallback."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import cv2
import numpy as np

from .judges import BLIND_PROMPT

SIDE = 1254


def dump(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def invoke(directory, image, prompt, dest, *, vision):
    env = {k:v for k,v in os.environ.items() if k not in ('OPENAI_API_KEY','CODEX_API_KEY')}
    cmd=['codex','exec','--ignore-user-config','--skip-git-repo-check','--json','--color','never',
         '-s','read-only' if vision else 'workspace-write','-C',str(directory),'-i',str(image),
         '-o',str(dest),'-c','model_reasoning_effort="low"']
    if not vision:
        cmd += ['--enable','image_generation']
    start=time.monotonic()
    try:
        result=subprocess.run([*cmd,prompt],env=env,capture_output=True,text=True,timeout=95 if vision else 160)
        out,err,code=result.stdout,result.stderr,result.returncode
    except subprocess.TimeoutExpired as exc:
        out=exc.stdout.decode(errors='replace') if exc.stdout else ''
        err='Codex timeout'; code=-1
    dest.with_suffix('.events.jsonl').write_text(out)
    dest.with_suffix('.stderr.txt').write_text(err)
    session=next((v['thread_id'] for s in out.splitlines() if s.startswith('{') and
                  (v:=json.loads(s)).get('type')=='thread.started'),None)
    return {'session':session,'exit':code,'seconds':time.monotonic()-start,'image_sha256':sha(image)}


def calls(session):
    if not session:
        return None
    log=next(Path.home().joinpath('.codex/sessions').rglob(f'*{session}.jsonl'),None)
    if not log:
        return None
    return [a.get('input',a.get('arguments','')) for z in log.open()
            if (a:=json.loads(z).get('payload',{})).get('type') in ('custom_tool_call','function_call') and
            re.search(r'(?:\bimage_gen__imagegen\s*\(|^image_gen$)',a.get('input','')+'\n'+a.get('name',''))]


def prepare_gpt(directory, case):
    directory.mkdir(parents=True,exist_ok=True)
    yy,xx=np.where(case.hole)
    frame=cv2.imread(case.source)
    x=int(np.clip(case.x+(xx.min()+xx.max())//2-SIDE//2,0,frame.shape[1]-SIDE))
    y=int(np.clip(case.y+(yy.min()+yy.max())//2-SIDE//2,0,frame.shape[0]-SIDE))
    crop=frame[y:y+SIDE,x:x+SIDE].copy()
    crop[yy+case.y-y,xx+case.x-x]=0
    assert cv2.imwrite(str(directory/'crop.png'),crop)
    dump(directory/'crop.json',{'x':x,'y':y,'side':SIDE,'hole_px':int(case.hole.sum())})


def generate(directory):
    dest=directory/'plate.png'; ref=directory/'crop.png'; receipt=directory/'receipt.json'
    if receipt.exists():
        return
    # One launch per case; leave a durable attempt marker even if the shell is interrupted.
    dump(receipt,{'accepted':False,'reason':'attempt started but no audited receipt'})
    prompt=('Edit the attached square native photo crop. Replace only the central pure black missing patch with '
            'naturally mottled asphalt matching adjacent pavement. Preserve the exact framing and square 1254x1254 '
            'dimensions. No new cracks, stains or objects. Keep the visible surroundings unchanged.')
    args=json.dumps({'referenced_image_paths':[str(ref)],'transparent_background':False,'prompt':prompt})
    instruction=('Use the built-in image tool exactly once. Call `await tools.image_gen__imagegen('+args+
                 ')` in functions.exec (set yield_time_ms to 120000). Copy the returned PNG byte-for-byte to '+str(dest)+
                 '. Do not rescale, alter or regenerate it. If unavailable, stop. Never use an API or CLI fallback.')
    info=invoke(directory,ref,instruction,directory/'generation.message',vision=False)
    raw=calls(info['session']); info['builtin_calls']=len(raw) if raw is not None else None
    info['call_arguments']=raw
    p=cv2.imread(str(dest)) if dest.exists() else None
    info['size_wh']=list(p.shape[1::-1]) if p is not None else None
    accepted=info['builtin_calls']==1 and p is not None and all(abs(v-SIDE)<=4 for v in p.shape[:2])
    info['accepted']=bool(accepted)
    info['reason']=None if accepted else 'missing one-call audit receipt or output outside ±4 px'
    if p is not None:
        info['output_sha256']=sha(dest)
    dump(receipt,info)


def gpt_plate(root, case, image):
    from .methods import Unavailable
    if root is None or not (root/case.name/'receipt.json').exists():
        raise Unavailable('no GPT generation receipt')
    directory=root/case.name
    receipt=json.loads((directory/'receipt.json').read_text())
    if not receipt['accepted']:
        raise Unavailable(f"GPT: {receipt['reason']}; size {receipt.get('size_wh')}")
    meta=json.loads((directory/'crop.json').read_text())
    path=directory/'plate.png'
    if sha(path)!=receipt['output_sha256'] or sha(directory/'crop.png')!=receipt['image_sha256']:
        raise Unavailable('GPT crop or plate hash mismatch')
    p=cv2.imread(str(path)).astype('float32'); h,w=p.shape[:2]
    # Only center crop/replicate-pad, never resize.
    top,left=max(0,(h-SIDE)//2),max(0,(w-SIDE)//2)
    p=p[top:top+SIDE,left:left+SIDE]
    dy,dx=SIDE-p.shape[0],SIDE-p.shape[1]
    p=cv2.copyMakeBorder(p,dy//2,dy-dy//2,dx//2,dx-dx//2,cv2.BORDER_REPLICATE)
    H,W=image.shape[:2]
    x,y=case.x-meta['x'],case.y-meta['y']
    sx=np.arange(x,x+W); sy=np.arange(y,y+H)
    use=(sy[:,None]>=0)&(sy[:,None]<SIDE)&(sx>=0)&(sx<SIDE)
    if not use[case.hole].all():
        raise Unavailable('GPT crop fails to enclose whole target')
    return p[sy.clip(0,SIDE-1)[:,None],sx.clip(0,SIDE-1)],use,{'gpt_session':receipt['session'],
             'gpt_seconds':receipt['seconds'],'gpt_size_wh':receipt['size_wh']}


def blind(directory, image, ids):
    directory.mkdir(parents=True,exist_ok=True)
    prompt=BLIND_PROMPT+' The IDs in the grid are '+', '.join(ids)+'.'
    dest=directory/'vision.message'
    info=invoke(directory,image,prompt,dest,vision=True)
    try:
        raw=dest.read_text(); a=raw.index('{'); b=raw.rindex('}')+1
        obj=json.loads(raw[a:b]); ranking=obj['rank']; flags=obj['pass']; notes=obj['notes']
        assert info['exit']==0 and info['session']
        assert sorted(ranking)==sorted(ids) and set(flags)<=set(ids) and set(notes)==set(ids)
        info.update(obj)
    except (ValueError,KeyError,TypeError,OSError,AssertionError) as exc:
        info['error']=f'No valid complete blind verdict ({type(exc).__name__})'
    dump(directory/'vision.json',info)
    return info
