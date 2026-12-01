"""Local asphalt residual screen over the entire grown item envelope."""
import argparse
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .common import image_ok, load, mask_ok, record, run
else:
    from common import image_ok, load, mask_ok, record, run

LIMITS = {'gray_residual_range': [-14, 20], 'largest_component_px_max': 35,
          'low_band_abs_p95_max': 7, 'abs_lab_l_delta_max': 5,
          'seam_gradient_ratio_max': 1.6, 'grain_ratio_range': [0.75, 1.33],
          'sigma': 3, 'ring_inner_px': 4, 'ring_outer_px': 24, 'seam_band_px': 2,
          'ring_samples_min': 64, 'gradient_rms_floor': 1.0, 'grain_rms_floor': 0.25}


def _screen(image: np.ndarray, envelope: np.ndarray, exclude: np.ndarray | None) -> dict:
    """Internal crop kernel. All exclusions apply only to the comparison ring."""
    def dilate(mask, radius):
        return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1)))

    support = envelope != 0
    ring = (dilate(envelope, 24) != 0) & (dilate(envelope, 4) == 0)
    if exclude is not None:
        ring &= exclude == 0
    if np.count_nonzero(ring) < LIMITS['ring_samples_min']:
        return {'pass': False, 'reason': 'insufficient comparison ring', 'ring_pixels': int(ring.sum())}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Fit a local plane to surrounding gray values, clipping outlier samples robustly.
    ry, rx = np.nonzero(ring)
    h, w = gray.shape
    y, x = np.ogrid[:h, :w]
    xf, yf = (x-w/2)/w, (y-h/2)/h
    design = np.column_stack((np.ones(len(rx)), xf[0, rx], yf[ry, 0]))
    target = gray[ring]
    selected = np.ones(len(rx), dtype=bool)
    for _ in range(3):
        coeff, _, rank, _ = np.linalg.lstsq(design[selected], target[selected], rcond=None)
        if rank < 3:
            return {'pass': False, 'reason': 'degenerate comparison ring', 'ring_pixels': int(ring.sum())}
        err = target - design @ coeff
        med = np.median(err[selected])
        new = np.abs(err-med) <= max(3, 3*1.4826*np.median(np.abs(err[selected]-med)))
        if new.sum() < LIMITS['ring_samples_min'] or np.array_equal(new, selected):
            break
        selected = new
    plane = (coeff[0] + coeff[1]*xf + coeff[2]*yf).astype(np.float32)
    residual = gray - plane
    suspect = support & ((residual < -14) | (residual > 20))
    n, _, stats, _ = cv2.connectedComponentsWithStats(suspect.astype(np.uint8), connectivity=8)
    largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
    smooth = cv2.GaussianBlur(residual, (0, 0), 3)
    low = float(np.percentile(np.abs(smooth[support]), 95))
    lab_l = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)[..., 0]
    delta = abs(float(lab_l[support].mean() - lab_l[ring].mean()))
    erode = cv2.erode(envelope, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    band = (dilate(envelope, 2) != 0) & (erode == 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1/8)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1/8)
    grad2 = gx*gx + gy*gy
    seam = float(np.sqrt(grad2[band].mean()) / max(1.0, np.sqrt(grad2[ring].mean())))
    grain2 = np.square(residual - smooth)
    grain = float(np.sqrt(grain2[support].mean()) / max(0.25, np.sqrt(grain2[ring].mean())))
    checks = {'component': largest <= 35, 'low_band': low <= 7, 'lab_l': delta <= 5,
              'seam': seam <= 1.6, 'grain': 0.75 <= grain <= 1.33}
    return {'pass': all(checks.values()), 'failed_limits': [k for k, v in checks.items() if not v],
            'envelope_pixels': int(support.sum()), 'ring_pixels': int(ring.sum()),
            'largest_component_px': largest, 'low_band_abs_p95': low, 'abs_lab_l_delta': delta,
            'seam_gradient_ratio': seam, 'grain_ratio': grain}


def check_leftover(result: np.ndarray, envelope: np.ndarray, out_dir: Path, *,
                   item_id: str | int, ring_exclude: np.ndarray | None = None) -> dict:
    image_ok(result)
    mask_ok(envelope)
    if ring_exclude is not None:
        mask_ok(ring_exclude)
    x, y, w, h = cv2.boundingRect(envelope)
    if not w:
        raise ValueError('empty grown envelope')
    h_img, w_img = envelope.shape
    box = [max(0, x-36), max(0, y-36), min(w_img, x+w+36), min(h_img, y+h+36)]
    a, b, c, d = box
    detail = _screen(result[b:d, a:c], envelope[b:d, a:c],
                     None if ring_exclude is None else ring_exclude[b:d, a:c])
    return record('leftover', out_dir, detail['pass'], {'item_id': item_id, 'bbox': box, **detail},
                  thresholds=LIMITS)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('result', type=Path)
    p.add_argument('envelope', type=Path)
    p.add_argument('--item-id', required=True)
    p.add_argument('--ring-exclude', type=Path)
    p.add_argument('--out-dir', required=True, type=Path)
    a = p.parse_args()
    return run('leftover', a.out_dir, lambda: check_leftover(
        load(a.result), load(a.envelope, mask=True), a.out_dir, item_id=a.item_id,
        ring_exclude=load(a.ring_exclude, mask=True) if a.ring_exclude else None))


if __name__ == '__main__':
    raise SystemExit(main())
