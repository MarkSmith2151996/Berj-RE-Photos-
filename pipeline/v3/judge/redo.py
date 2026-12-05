"""Outline redo: native crop repaint, line/trace rebuild, then return to the judge."""
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
from PIL import Image

from pipeline.v3.outline.__main__ import MAP_PROMPT
from pipeline.v3.outline.lot_outline_lines import mask, read_map, run
from pipeline.v3.outline.vision import trace


class OutlineRedo:
    def __init__(self, image, backend, root, fallback, workers=4):
        self.image, self.backend, self.root, self.fallback, self.workers = image,backend,root,fallback,workers

    def _one(self, case):
        s = case.sector
        folder = self.root/s.id
        folder.mkdir(parents=True,exist_ok=True)
        native = folder/'crop.png'
        photo = self.image[s.region]
        h,w = photo.shape[:2]
        side = max(h,w)
        top,left = (side-h)//2,(side-w)//2
        padded = cv.copyMakeBorder(photo,top,side-h-top,left,side-w-left,cv.BORDER_REPLICATE)
        Image.fromarray(padded).save(native)
        prompt = MAP_PROMPT + (' Keep every visible detail aligned with its precise position in the input crop, '
                              'including where each boundary crosses the edge of the crop. No framing changes.')
        try:
            path, audit = self.backend.repaint(folder,native,prompt)
            detail = dict(outcome='no repaint',generation=audit)
            if path is None:
                return case,None,detail
            idx = read_map(path)
            if abs(idx.shape[1]/idx.shape[0]-1) > .06:
                return case,None,dict(detail,outcome='repaint aspect ratio mismatch')
            if not hasattr(cv,'ml'):
                return case,None,dict(detail,outcome='OpenCV cv2.ml unavailable; use an RTrees-enabled build')
            idx = cv.resize(idx,(side,side),interpolation=cv.INTER_NEAREST)[top:top+h,left:left+w]
            scale = self.image.shape[1]/5280
            bgr = cv.cvtColor(photo,cv.COLOR_RGB2BGR)
            cs,_,_,_ = run(bgr,idx,np.zeros((h,w),bool),scale=scale)
            query = lambda root,imgs,text: self.backend.vision(root,imgs,text)[0]
            tr = trace(bgr,cs,'fine',folder/'trace',workers=1,cap=5,query=query,scale=scale)
            def raster(points):
                rows = []
                for c,q in zip(cs,points):
                    inset = 3*scale*np.isin(c['typ'],[1,4])*(~c['border'])
                    rows.append(dict(c,q=q-inset[:,None]*c['nrm']))
                return mask(rows,(h,w))
            mapped, lined, traced = raster([c['ps'] for c in cs]), raster([c['q'] for c in cs]), raster([q for q,_ in tr])
            opts = {self.fallback:case.options[self.fallback], 'repaint map':mapped, 'redo lines':lined}
            if any(ok.any() for _,ok in tr):
                opts['redo tracer'] = traced
            for key,value in opts.items():
                cv.imwrite(str(folder/(key.replace(' ','-')+'.png')),value)
            return case,opts,dict(detail,outcome='repaint candidates ready',trace_support=int(sum(ok.sum() for _,ok in tr)),
                                  native_size=[w,h])
        except (ValueError,OSError,cv.error) as exc:
            return case,None,dict(outcome='redo error',error=str(exc))

    def __call__(self, cases):
        # Reserve limited generations in priority order before scheduling parallel inference.
        # Compare with prior reservations on replay; the backend also enforces the hard cap.
        n = self.backend.limits['generation']
        with ThreadPoolExecutor(self.workers) as pool:
            yield from pool.map(self._one,cases[:n])
        for case in cases[n:]:
            yield case,None,{'outcome':'generation cap reached'}
