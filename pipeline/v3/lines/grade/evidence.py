"""Measure visible paint independently of the ballot, using the native strip detector."""
import cv2 as cv
import numpy as np

from ..autotrace import paint, shape
from ..lead.jobs import resolution
from ..place2.merge import lookup
from ...slab.common import CODE


def pavement(photo, reference, cfg):
    """Estimate asphalt colour from this photo's classified unblocked pavement."""
    lab = cv.cvtColor(photo, cv.COLOR_BGR2Lab)
    smooth = cv.medianBlur(lab, cfg.pavement_window_px | 1).astype(np.float32)
    ref = smooth[reference]
    if len(ref) < cfg.min_samples:
        raise ValueError('No usable pavement colour reference in sector ROI')
    centre = np.median(ref, axis=0)
    spread = np.maximum(1.4826 * np.median(abs(ref-centre), axis=0), cfg.pavement_lab_floor)
    return np.all(abs(smooth-centre) <= cfg.pavement_mad_scale*spread, axis=-1)


class Evidence:
    def __init__(self, photo, ground, region, layers, cfg):
        self.cfg = cfg
        margin = cfg.max_shift_ft + cfg.paint_band_ft
        x0,y0,x1,y1 = region.bounds
        bounds = x0-margin,y0-margin,x1+margin,y1+margin
        roi = paint.roi_of_box(ground, bounds, photo.shape)
        x,y,u,v = roi
        cls, lot, objects, wires, hard = layers
        if any(a.shape[:2] != photo.shape[:2] for a in layers):
            raise ValueError('Masks and photo must use the same native pixel frame')
        block = paint.blocked_masks(roi, cls, wires, objects)
        lc = cls[y:v,x:u]
        block['non_lot'] = ~lot[y:v,x:u] | hard[y:v,x:u] | (lc == CODE['ground_fixture'])
        reference = (lc == CODE['pavement']) & ~np.logical_or.reduce(list(block.values()))
        surface = pavement(photo[y:v,x:u], reference, cfg)
        # Detect strips before the appearance test so they do not bias the pavement estimator.
        det = paint.detect(photo, ground, roi, block, soft_wires=False)
        td = self.td = shape.TopDown(bounds, cfg.metric_cell_ft)
        views = [shape.ground_layers(det, c, ground, td, photo.shape) for c in ('yellow','blue')]
        self.surface = td.warp(surface.astype(np.uint8), ground, roi, 1, cv.INTER_NEAREST) > 0
        detected = [shape.paint_px(l,cfg.strip_z,c) for c,l in zip(('yellow','blue'),views)]
        valid = ~views[0]['out']
        cause = views[0]['cause']
        self.hidden = valid & np.logical_or.reduce([cause[c] for c in ('vehicle','fixture','object','wire') if c in cause])
        self.visible = valid & ~views[0]['blocked'] & self.surface
        jj,ii = np.mgrid[:td.h,:td.w]
        step = max(1, round(1./td.res))
        node = td.to_ground(np.c_[ii[::step,::step].ravel(), jj[::step,::step].ravel()])
        ppf = resolution(ground, node).reshape(ii[::step,::step].shape).astype(np.float32)
        self.sharp = cv.resize(ppf, (td.w,td.h), interpolation=cv.INTER_LINEAR) >= cfg.sharp_px_ft
        self.dist = {key:cv.distanceTransform((~(p & self.visible)).astype(np.uint8),cv.DIST_L2,cv.DIST_MASK_PRECISE)*td.res
                     for key,p in [('all',detected[0]|detected[1]),('blue',detected[1])]}

    def __call__(self, points, channel='all'):
        p = self.td.to_px(points)
        visible = lookup(self.visible,p)
        hidden = lookup(self.hidden,p)
        surface = lookup(self.surface,p)
        sharp = lookup(self.sharp,p)
        d = lookup(self.dist[channel],p,1e6)
        hit = visible & (d <= self.cfg.paint_band_ft)
        # Fixed total denominator: a pose cannot gain just by hiding unsupported samples.
        objective = np.mean(visible * np.maximum(0, 1-d/(2*self.cfg.paint_band_ft)))
        return dict(eligible_samples=int(visible.sum()), visible_fraction=float(visible.mean()),
                    open_sharp_fraction=float((visible & sharp).mean()), hidden_fraction=float(hidden.mean()),
                    blurry_fraction=float((visible & ~sharp).mean()), surface_fraction=float(surface.mean()),
                    paint_fraction=float(hit.sum()/visible.sum()) if visible.any() else None,
                    on_paint=bool(visible.sum() >= self.cfg.min_samples and hit.sum() >= self.cfg.paint_share*visible.sum()),
                    objective=float(objective))
