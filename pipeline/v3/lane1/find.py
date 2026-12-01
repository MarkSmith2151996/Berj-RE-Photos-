"""Fraser lane 1: native frame utilities and round-two CLI."""
import hashlib
import json
from pathlib import Path
import cv2

ROOT=Path(__file__).resolve().parents[3]
SHARED=Path('/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals')
FRAME=(5280,3956)
FROZEN_HASH='14fce25b15e65571a98cfb8626745eee83a1c5c68a549d8cefab54c318254252'


def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def readj(path): return json.loads(path.read_text())


def writej(path,obj):
    tmp=path.with_suffix('.json.tmp'); tmp.write_text(json.dumps(obj,indent=2)+'\n'); tmp.replace(path)


def image(path, mode=cv2.IMREAD_COLOR):
    result=cv2.imread(str(path),mode|cv2.IMREAD_IGNORE_ORIENTATION)
    if result is None: raise OSError(path)
    return result


def save(path,mat):
    if not cv2.imwrite(str(path),mat): raise OSError(path)


def iou(a,b):
    ar=lambda q:(q[2]-q[0])*(q[3]-q[1]); inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/max(1,ar(a)+ar(b)-inter)


def kernel(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))


def pad(box,fraction=.3,minimum=12):
    x,y,r,b=box; px=max(minimum,round((r-x)*fraction)); py=max(minimum,round((b-y)*fraction))
    return max(0,x-px),max(0,y-py),min(FRAME[0],r+px),min(FRAME[1],b+py)


if __name__=='__main__':
    from round2 import main
    main()
