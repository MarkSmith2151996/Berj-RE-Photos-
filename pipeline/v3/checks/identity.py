"""Exact lossless pixel containment; keep pixels always win."""
import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .common import FRAME, image_ok, load, mask_ok, record, run
else:
    from common import FRAME, image_ok, load, mask_ok, record, run


def check_identity(base: np.ndarray, result: np.ndarray, edit_masks, keep_mask: np.ndarray,
                   out_dir: Path) -> dict:
    for image in (base, result):
        image_ok(image)
    mask_ok(keep_mask)
    union = np.zeros(FRAME[::-1], dtype=bool)
    count = 0
    for mask in edit_masks:
        mask_ok(mask)
        union |= mask != 0
        count += 1
    changed = np.any(base != result, axis=2)
    outside = int(np.count_nonzero(changed & ~union))
    inside = int(np.count_nonzero(changed & (keep_mask != 0)))
    return record('identity', out_dir, outside == inside == 0,
                  {'changed_pixels': int(changed.sum()), 'outside_edit_pixels': outside,
                   'inside_keep_pixels': inside, 'edit_mask_count': count,
                   'authorized_pixels': int(np.count_nonzero(union & (keep_mask == 0)))},
                  thresholds={'outside_edit_pixels_max': 0, 'inside_keep_pixels_max': 0})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('result', type=Path)
    p.add_argument('--keep-mask', required=True, type=Path)
    p.add_argument('--edit-mask', action='append', default=[], type=Path)
    p.add_argument('--out-dir', required=True, type=Path)
    a = p.parse_args()
    return run('identity', a.out_dir, lambda: check_identity(
        load(a.base), load(a.result), (load(p, mask=True) for p in a.edit_mask),
        load(a.keep_mask, mask=True), a.out_dir))


if __name__ == '__main__':
    raise SystemExit(main())
