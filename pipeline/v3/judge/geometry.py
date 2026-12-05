"""Adapt native polylines to registered candidates, without mixing in preset rules."""
from collections.abc import Iterable

import cv2 as cv
import numpy as np


def rasterize_polylines(shape: tuple[int,int], paths: Iterable, *, filled: bool = False) -> np.ndarray:
    """Rasterize x/y vertices. Filled closed rings use the even-odd hole rule."""
    out = np.zeros(shape,np.uint8)
    curves = []
    for path in paths:
        xy = np.asarray(path,dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1]!=2 or len(xy)<(3 if filled else 2) or not np.isfinite(xy).all():
            raise ValueError('A polyline must contain finite x/y vertices')
        curves.append(np.round(xy).astype(np.int32))
    if filled and curves:
        cv.fillPoly(out,curves,255)
    elif curves:
        cv.polylines(out,curves,False,255,1)
    return out
