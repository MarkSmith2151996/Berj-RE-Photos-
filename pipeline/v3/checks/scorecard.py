"""Fraser quality metrics, pinned spatial zones and native comparison sheet."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .common import FRAME, box_ok, image_ok, load, record, run
    from .sheet import write_sheet
else:
    from common import FRAME, box_ok, image_ok, load, record, run
    from sheet import write_sheet

ZONES = json.loads(Path(__file__).with_name('zones.json').read_text())
LIMITS = {'global_laplacian_variance_min': 420, 'global_edge_correlation_min': 0.875,
          'relative_laplacian_min': 0.90, 'edge_correlation_max_drop': 0.04,
          'baseline_edge_correlation_min_for_zone_gate': 0.35,
          'guarded_zones': ['signs', 'storefront_glass', 'asphalt']}


def _structure(source, image):
    a, b = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (source, image))
    e, f = (cv2.Canny(x, 70, 160) for x in (a, b))
    m, n, total = cv2.countNonZero(e), cv2.countNonZero(f), e.size
    joint = cv2.countNonZero(cv2.bitwise_and(e, f))
    denom = math.sqrt(m*(total-m)*n*(total-n))
    lap = cv2.Laplacian(b, cv2.CV_32F)
    _, std = cv2.meanStdDev(lap)
    return {'laplacian_variance': float(std[0, 0]**2),
            'edge_correlation': (joint*total-m*n)/denom if denom else 0.0}


def _color(image, reference):
    chroma, sat, diff = 0., 0., 0.
    for y in range(0, len(image), 128):
        a, b = image[y:y+128], reference[y:y+128]
        lab, ref = (cv2.cvtColor(x.astype(np.float32)/255, cv2.COLOR_BGR2Lab) for x in (a, b))
        chroma += float(np.hypot(lab[..., 1], lab[..., 2]).sum(dtype=np.float64))
        sat += float(cv2.cvtColor(a, cv2.COLOR_BGR2HSV)[..., 1].sum(dtype=np.float64))/255
        diff += float(np.sqrt(np.square(lab-ref).sum(axis=2)).sum(dtype=np.float64))
    n = image.shape[0]*image.shape[1]
    return {'mean_lab_chroma': chroma/n, 'mean_hsv_saturation': sat/n, 'mean_delta_e76': diff/n}


def scorecard(original: np.ndarray, candidate: np.ndarray, reference: np.ndarray, out_dir: Path,
              *, baseline: np.ndarray) -> dict:
    for image in (original, candidate, reference, baseline):
        image_ok(image)
    metrics, failures = {}, []
    for name, box in {'global': [0, 0, *FRAME], **ZONES}.items():
        box_ok(box)
        x, y, u, v = box
        a, b, c, d = [img[y:v, x:u] for img in (original, candidate, reference, baseline)]
        value = _structure(a, b)
        control = value if candidate is baseline else _structure(a, d)
        metrics[name] = {'bbox': box, **value, **_color(b, c), 'baseline_structure': control}
        lap, edge = value['laplacian_variance'], value['edge_correlation']
        if name == 'global':
            if lap < LIMITS['global_laplacian_variance_min']:
                failures.append('global:laplacian')
            if edge < LIMITS['global_edge_correlation_min']:
                failures.append('global:edge_correlation')
        elif name in LIMITS['guarded_zones']:
            if lap < control['laplacian_variance'] * LIMITS['relative_laplacian_min']:
                failures.append(f'{name}:laplacian')
            corr = control['edge_correlation']
            if corr >= LIMITS['baseline_edge_correlation_min_for_zone_gate'] and edge < corr-LIMITS['edge_correlation_max_drop']:
                failures.append(f'{name}:edge_correlation')
    write_sheet([baseline, candidate], ZONES, ['V1 baseline', 'Candidate'], out_dir / 'zones-100pct.png')
    return record('scorecard', out_dir, not failures, {'zones': metrics, 'failed_limits': failures},
                  thresholds=LIMITS, artifacts={'crop_sheet': 'zones-100pct.png'})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('original', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('reference', type=Path)
    p.add_argument('--baseline', type=Path, default=Path('review/RE-002/V1.png'))
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    return run('scorecard', a.out_dir, lambda: scorecard(load(a.original, jpeg=True), load(a.candidate),
               load(a.reference, jpeg=True), a.out_dir, baseline=load(a.baseline)))


if __name__ == '__main__':
    raise SystemExit(main())
