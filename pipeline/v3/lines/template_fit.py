"""Whole-instance local fitting and independent placement checks."""
import numpy as np
from scipy.optimize import least_squares

from ..lotmodel.camera import project
from .templates import axis, geometry


def distances(points, path):
    p = np.asarray(points)[:, None, :]-path[:-1]
    v = np.diff(path, axis=0)
    u = np.clip((p*v).sum(axis=2)/np.maximum((v*v).sum(axis=1), 1e-12), 0, 1)
    return np.linalg.norm(p-u[...,None]*v, axis=2).min(axis=1)


def fit_instance(template, ground_to_photo, anchors, local, *, search_to_photo=None):
    """Refine one shared transform; never splice measured strokes into a template.

    Point anchors name path vertices. Stroke anchors name visible V1 samples;
    partial strokes constrain the centerline, not its possibly hidden endpoints.
    """
    paths = geometry(template)
    center = np.concatenate([p['feet'] for p in paths.values()]).mean(axis=0)
    row = template['type']=='stall_row'
    basis = axis(template['settings']['heading_deg'] if row else 0)
    R = np.stack([basis, basis[::-1]*[-1,1]], axis=1)
    train = [a for a in anchors if not a.get('holdout')]
    groups = len({a['feature'] for a in train})

    def check(a):
        p = np.asarray(a['photo_px'], float)
        if p.ndim != 2 or p.shape[1] != 2 or not p.size or not np.isfinite(p).all():
            raise ValueError(f"Bad photo anchors: {template['id']} {a['feature']}")
        if a.get('vertices') is not None and len(a['vertices']) != len(p):
            raise ValueError('Anchor vertices and photo pixels must have equal length')
    for a in anchors:
        check(a)

    active = ground_to_photo if groups < 2 else (search_to_photo if search_to_photo is not None else ground_to_photo)
    if active is None:
        return dict(drawn=False, reason='no camera mapping', anchors=anchors, independent=groups,
                    anchor_median_px=None, visible_max_median_px=None, local_holdout=local), {}

    def matrix(params):
        dx,dy,turn,step,*shape = params
        d = axis(turn)
        A = np.stack([d,d[::-1]*[-1,1]], axis=1)
        S = np.array([[step,shape[0]],[0,shape[1]]]) if row else np.eye(2)*step
        A = A@R@S@R.T
        M = np.eye(3)
        M[:2,:2] = A
        M[:2,2] = center+[dx,dy]-A@center
        return M

    def error(a, h):
        path = project(h, paths[a['path']]['feet'])
        p = np.array(a['photo_px'])
        if a.get('vertices') is not None:
            return np.linalg.norm(path[a['vertices']]-p, axis=1)
        return distances(p,path)

    start = np.array([0,0,0,1,0,1] if row else [0,0,0,1], float)
    params = start
    if groups >= 2:
        def objective(q):
            h = active@matrix(q)
            return np.concatenate([error(a,h)/np.sqrt(len(a['photo_px'])) for a in train]+
                                  [(q-start)*([.025,.025,.05,2,2,2] if row else [.025,.025,.05,2])])
        lo = [-14,-14,-14,.70,-.35,.65][:len(start)]
        hi = [14,14,14,1.30,.35,1.35][:len(start)]
        # Signed endpoint correspondence is provided by the measured vertex index.
        params = least_squares(objective,start,bounds=(lo,hi),loss='soft_l1',max_nfev=130,
                               diff_step=1e-4).x
    transform = matrix(params)
    h = active@transform
    scored = []
    for a in anchors:
        e = error(a,h)
        scored.append(dict(a, median_px=float(np.median(e)), max_px=float(e.max()),
                           samples=int(e.size), within_2px=int((e<=2).sum())))
    train_errors = [a['median_px'] for a in scored if not a.get('holdout')]
    visible = [a['median_px'] for a in scored]
    median = float(np.median(train_errors)) if train_errors else None
    worst = max(visible, default=None)
    reason = template.get('hold_reason')
    if not reason and groups < 2 and (local['median_ft'] is None or local['median_ft'] > 1):
        reason = 'fewer than two independent anchors and no local held-out fit within 1 ft'
    if not reason and (worst is not None and worst > 2):
        reason = 'at least one visible anchor disagrees by more than 2 px median'
    # Reject horizon crossings before computing coordinates for render/overlay.
    q = np.concatenate([p['feet'] for p in paths.values()])
    depths = q@h[2,:2]+h[2,2]
    if not np.isfinite(depths).all() or depths.min() <= 0 <= depths.max():
        return dict(drawn=False, reason='template crosses the projective horizon', anchors=scored,
                    independent=groups, anchor_median_px=median, visible_max_median_px=worst,
                    local_holdout=local), {}
    placed = {k:dict(p, photo_px=project(h,p['feet'])) for k,p in paths.items()}
    return dict(drawn=not reason, reason=reason, anchors=scored, independent=groups,
                anchor_median_px=median, visible_max_median_px=worst, local_holdout=local,
                local_parameters=params.tolist(), ground_to_photo=h.tolist(),
                placement='local anchors' if groups>=2 else 'global held-out neighborhood'), placed
