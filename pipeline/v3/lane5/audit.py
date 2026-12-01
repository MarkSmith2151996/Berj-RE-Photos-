"""Read-only delivery audit; writes summary next to the task's run."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lane5.common import CFG, ORIGINAL, X, digest, image, load, save
from PIL import Image
from psd_tools import PSDImage
import cv2
import numpy as np


def audit(run):
    d=run/'delivery';state=load(run/'stages.json'); psd=PSDImage.open(d/'Fraser.psd')
    im=image(run/'grade-medium.png'); base=image(run/'assembled.png')
    saturation=lambda a:cv2.cvtColor(a,cv2.COLOR_BGR2HSV)[...,1]
    cases={name:list(Image.open(d/name).size) for name in ('final_2048.jpg','final_4000.jpg','final_full.jpg')}
    errors=[]
    if digest(ORIGINAL)!=digest(d/'original.jpg'):errors.append('original copy mismatch')
    delta=int(np.count_nonzero(saturation(im)<saturation(base)))
    if delta:errors.append('saturation loss')
    mismatch=int(np.count_nonzero(np.any(np.asarray(psd.topil().convert('RGB'))!=im[:,:,::-1],axis=2)))
    if mismatch:errors.append('PSD preview differs from master')
    if [v[0] for v in cases.values()] != [2048,4000,CFG['frame'][0]]:errors.append('delivery size')
    ledger=load(run/'calls.json');rows=load(run/'assembly.json');claims={k:sum(r['kind']==k for r in ledger) for k in CFG['budget']}
    result={'errors':errors,'dimensions':cases,'layers':[l.name for l in psd], 'PSD_preview_mismatch_pixels':mismatch,'saturation_decreased_pixels':delta,'seconds':{s:r['seconds'] for s,r in state.items()},'budget_reserved':claims,'removed':[r['id'] for r in rows if r.get('winner')],'retained':sum(not r.get('winner') for r in rows),'reports_missing':[f'RE-{n:03}' for n in range(11,16) if not (X.parents[1]/f'RE-{n:03}/report.md').exists()]}
    save(run/'audit.json',result);print(result);return bool(errors)

if __name__=='__main__':sys.exit(audit(Path(sys.argv[1])))
