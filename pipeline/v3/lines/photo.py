"""Shared per-photo inputs and private stage artifacts."""
from dataclasses import dataclass
import json
from pathlib import Path
import cv2 as cv
import numpy as np


def decode(path, gray=False):
    a=cv.imread(str(path),cv.IMREAD_GRAYSCALE if gray else cv.IMREAD_COLOR)
    if a is None: raise FileNotFoundError(path)
    return a


def dump(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def save(path, data):
    options=[cv.IMWRITE_JPEG_QUALITY,93] if path.suffix=='.jpg' else []
    if not cv.imwrite(str(path),data,options): raise OSError(path)


@dataclass
class Photo:
    image: Path
    slab: Path
    outline: Path
    keep: Path
    original: Path
    out: Path
    recipe: Path | None = None
    occlusion: Path | None = None
    paint: Path | None = None
    reference: Path | None = None

    def load(self):
        src,slab=map(decode,(self.image,self.slab))
        lot=decode(self.outline,True)>127; keep=decode(self.keep,True)>127
        if not (src.shape==slab.shape and src.shape[:2]==lot.shape==keep.shape):
            raise ValueError('Image, slab, outline and keep must share the native frame')
        return src,slab,lot,keep

    def get_mask(self,path,shape):
        if path is None: return np.zeros(shape,bool)
        mask=decode(path,True)>127
        if mask.shape!=shape: raise ValueError(f'Mask does not match native frame: {path}')
        return mask

    def data(self):
        return json.loads(self.recipe.read_text()) if self.recipe else {}
