"""Single-view lot calibration from reviewed parallel lines and upright fixtures."""
from __future__ import annotations

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares


def transform(points, matrix):
    xy = np.asarray(points, dtype=float)
    flat = xy.reshape(-1, 2)
    projected = np.column_stack((flat, np.ones(len(flat)))) @ matrix.T
    return (projected[:, :2] / projected[:, 2:]).reshape(xy.shape)


def lines(segments):
    a = np.asarray(segments, dtype=float)
    h = np.concatenate([a, np.ones((*a.shape[:2], 1))], axis=2)
    eq = np.cross(h[:, 0], h[:, 1])
    return eq / np.linalg.norm(eq[:, :2], axis=1, keepdims=True)


def calibrate(spec, lot):
    """Robust shared horizon with a weak skyline prior; no surveyed distance scale."""
    names = list(spec['directions'])
    # Fit vanishing directions by angular residual at the observed line midpoint,
    # so short segments and distant vanishing points don't dominate the fit.
    def residual(params):
        intercept, slope, *xs = params
        errors = [(intercept - spec['horizon_prior_y']) / 4000, slope / 4]
        for name, x in zip(names, xs):
            a = np.asarray(spec['directions'][name], float)
            vp = np.array([x, intercept + slope * (x - 2640)])
            v = vp - a.mean(axis=1)
            eq = lines(a)
            errors.extend((eq @ [*vp, 1]) / np.linalg.norm(v, axis=1))
        return errors

    fit = least_squares(residual, [spec['horizon_prior_y'], 0, 12000, 2600, -4000],
                        loss='soft_l1', f_scale=.009, x_scale='jac',
                        bounds=([1050,-.04,6500,2000,-40000],[1500,.04,50000,3100,-1000]))
    y, slope, *xs = fit.x
    vps = {name: [x, y + slope * (x - 2640)] for name, x in zip(names, xs)}
    upright = lines(spec['uprights'])
    vertical = least_squares(lambda v: upright @ [*v, 1], [2640, 22000], loss='soft_l1', f_scale=20).x
    cx, cy = np.asarray(lot['frame']) / 2
    focal2 = (cy - y - slope*(cx-2640)) * (vertical[1]-cy-slope*(vertical[0]-cx)) / (1+slope*slope)
    if focal2 <= 0:
        raise ValueError('Upright VP and horizon cannot calibrate focal length')
    f = np.sqrt(focal2)
    K = np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
    kinv = np.linalg.inv(K)
    horizon = np.array([-slope, 1, -y+slope*2640])
    unit = lambda v: v / np.linalg.norm(v)
    down = unit(K.T @ horizon)
    right = unit(kinv @ [*vps[names[0]], 1])
    # Output x increases across stalls; y increases toward the foreground.
    near = unit(np.cross(down, right))
    if near[2] > 0:
        near *= -1
    bare = np.stack([right, near, down]) @ kinv
    polygon = transform(lot['polygon'], bare)
    low, high = polygon.min(axis=0), polygon.max(axis=0)
    scale = 1920 / (high - low).max()
    canvas = np.ceil((high - low)*scale+64).astype(int)
    matrix = np.array([[scale,0,32-low[0]*scale],[0,scale,32-low[1]*scale],[0,0,1]]) @ bare
    angular = {}
    for name in names:
        xy = transform(spec['directions'][name], matrix)
        v = np.diff(xy, axis=1)[:,0]
        angles = np.mod(np.degrees(np.arctan2(v[:,1],v[:,0]))+90,180)-90
        target = 0
        if name != names[0]:
            direction = (bare @ [*vps[name], 1])[:2]
            target = np.degrees(np.arctan2(direction[1], direction[0]))
        errors = (angles-target+90)%180-90
        angular[name] = {'target_deg': float(target % 180), 'residual_deg': errors.tolist(),
                         'rms_deg': float(np.sqrt(np.mean(errors**2)))}
    return {'image_to_ground':matrix.tolist(), 'ground_to_image':np.linalg.inv(matrix).tolist(),
            'size_wh':canvas.tolist(), 'vp_image_px':vps, 'vertical_vp_image_px':vertical.tolist(),
            'upright_residual_px_at_vp':(upright @ [*vertical,1]).tolist(), 'horizon':horizon.tolist(),
            'focal_px_estimate':float(f), 'ground_px_per_camera_height':float(scale),
            'calibration_anchors':spec['directions'], 'upright_anchors':spec['uprights'],
            'angular_residuals':angular, 'units':'rectified pixels; local metric estimate, no survey scale'}, matrix, K, down


def estimate_sun(spec, matrix, intrinsic, down, scale):
    """Use the top ray projected onto the world vertical through each ground foot."""
    inverse = np.linalg.inv(intrinsic)
    rows, estimates = [], []
    for sample in spec['shadows']:
        foot, top, tip = np.asarray([sample[k] for k in ('foot','top','tip')], float)
        base_ray, top_ray = (inverse @ [*p, 1] for p in (foot, top))
        ground = base_ray / (down @ base_ray)
        coeff = np.linalg.lstsq(np.column_stack((down, top_ray)),ground,rcond=None)[0]
        height = coeff[0]
        reprojection = intrinsic @ (ground - height*down)
        top_error = float(np.linalg.norm(reprojection[:2]/reprojection[2]-top))
        ground_foot, ground_tip = transform([foot,tip], matrix)
        vector = (ground_tip-ground_foot)/(height*scale)
        row = dict(sample, height_in_camera_heights=float(height), top_reprojection_error_px=top_error,
                   ground_shadow_per_height=vector.tolist())
        rows.append(row)
        if sample['use'] and height > 0:
            estimates.append(vector)
    if not estimates:
        return {'status':'unresolved', 'samples':rows}
    v = np.median(estimates,axis=0)
    angle = lambda a: float(np.degrees(np.arctan2(a[1],a[0])) % 360)
    for row in rows:
        residual = np.asarray(row['ground_shadow_per_height'])-v
        row['length_residual_per_height'] = float(np.linalg.norm(row['ground_shadow_per_height'])-np.linalg.norm(v))
        row['ground_vector_residual_per_height'] = float(np.linalg.norm(residual))
        row['angle_residual_deg'] = (angle(row['ground_shadow_per_height'])-angle(v)+180)%360-180
    return {'status':'provisional', 'shadow_unit_vector':(v/np.linalg.norm(v)).tolist(),
            'shadow_bearing_deg_grid_x_toward_grid_y':angle(v), 'sun_bearing_deg_grid_x_toward_grid_y':angle(-v),
            'shadow_length_per_unit_height':float(np.linalg.norm(v)),
            'rms_vector_residual':float(np.sqrt(np.mean(np.sum((np.asarray(estimates)-v)**2,axis=1)))),
            'samples':rows, 'note':'Local ground-grid direction, not geographic azimuth. Scene and upright/tip annotations are approximate.'}
