"""Native thin-strip evidence, separate from drawing and comparison metrics."""
import cv2 as cv
import numpy as np


class PaintMap:
    def __init__(self, photo, ground, frame, settings, layers=None):
        s = settings
        h, w = photo.shape[:2]
        x, y, u, v = frame or (0, 0, w, h)
        pad = s.photo_pad_px if frame else 0
        x, y, u, v = max(0,x-pad), max(0,y-pad), min(w,u+pad), min(h,v+pad)
        if not (x < u and y < v):
            raise ValueError('Frame does not intersect photo')
        self.origin = np.array([x,y])
        self.ground = ground
        self.masked = layers is not None
        crop = photo[y:v,x:u]
        lab = cv.cvtColor(crop, cv.COLOR_BGR2LAB)
        top = cv.morphologyEx(lab[:,:,0], cv.MORPH_TOPHAT,
                              cv.getStructuringElement(cv.MORPH_ELLIPSE, (s.top_hat_px,)*2))
        shape = tuple(np.maximum(1,np.rint(np.array(crop.shape[1::-1])*s.background_scale)).astype(int))
        size = (u-x,v-y)
        flat = top < s.flat_threshold
        if layers is not None:
            lot, hidden = (p[y:v,x:u] for p in layers)
            eligible = lot & ~hidden
            flat &= eligible
        else:
            lot = eligible = np.ones(top.shape, bool)

        def pavement(small):
            bg = cv.resize(cv.medianBlur(small,s.background_median_px),size,interpolation=cv.INTER_LINEAR)
            # Exact channel medians from histograms, without allocating all flat RGB samples.
            refs = []
            for i in range(3):
                hist = np.bincount(bg[:,:,i][flat], minlength=256).cumsum()
                n = int(hist[-1])
                refs.append(np.searchsorted(hist, [(n+1)//2,n//2+1]).mean() if n else 0.)
            good = eligible.copy()
            if not flat.any():
                return np.zeros_like(good)
            for i, ref in enumerate(refs):
                good &= abs(bg[:,:,i].astype(np.float32)-ref) < s.pavement_lab_delta[i]
            return good

        def small(img):
            if min(crop.shape[:2])*s.background_scale >= 1:
                return cv.resize(img,None,fx=s.background_scale,fy=s.background_scale,interpolation=cv.INTER_AREA)
            return cv.resize(img,shape,interpolation=cv.INTER_AREA)

        inner = pavement(small(lab))
        inner = cv.erode(inner.astype(np.uint8),np.ones((s.pavement_erosion_px,)*2,np.uint8)).astype(bool)
        top[~inner] = 0
        self.hit = (cv.dilate(top,np.ones((s.paint_dilation_px,)*2,np.uint8)) > s.paint_threshold) & eligible
        self.bare = pavement(cv.cvtColor(small(crop),cv.COLOR_BGR2LAB))
        self.lot = lot

    def at(self, points):
        shape = points.shape[:-1]
        px = self.ground.to_photo(points.reshape(-1,2))-self.origin
        h,w = self.hit.shape
        ok = np.isfinite(px).all(axis=1) & (px >= -.5).all(axis=1) & (px < [w-.5,h-.5]).all(axis=1)
        xy = np.zeros_like(px,dtype=int)
        xy[ok] = np.rint(px[ok]).astype(int)
        x,y = xy.T
        return tuple((p[y,x] & ok).reshape(shape) for p in (self.bare,self.hit,self.lot))
