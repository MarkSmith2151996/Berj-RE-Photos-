"""Shared frame validation and metrics envelope."""
import json
from pathlib import Path

import cv2
import numpy as np

FRAME = (5280, 3956)


def image_ok(image: np.ndarray, shape: tuple = FRAME[::-1]) -> None:
    if image is None or image.shape != (*shape, 3) or image.dtype != np.uint8:
        raise ValueError(f'expected BGR8 image of size {shape[::-1]}')


def mask_ok(mask: np.ndarray, shape: tuple = FRAME[::-1]) -> None:
    if mask is None or mask.shape != shape or mask.dtype != np.uint8 or np.any((mask != 0) & (mask != 255)):
        raise ValueError(f'expected 0/255 grayscale uint8 mask of size {shape[::-1]}')


def load(path: Path, *, mask: bool = False, jpeg: bool = False) -> np.ndarray:
    with path.open('rb') as stream:
        magic = stream.read(8)
    if magic != b'\x89PNG\r\n\x1a\n' and not (jpeg and magic.startswith(b'\xff\xd8\xff')):
        raise ValueError(f'unsupported image format: {path}')
    value = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    (mask_ok if mask else image_ok)(value)
    return value


def box_ok(box: tuple) -> None:
    if (len(box) != 4 or any(type(v) is not int for v in box)
            or not (0 <= box[0] < box[2] <= FRAME[0] and 0 <= box[1] < box[3] <= FRAME[1])):
        raise ValueError(f'invalid frame bbox: {box}')


def dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')


def record(check: str, out_dir: Path, passed: bool | None, metrics: dict, *,
           thresholds: dict | None = None, artifacts: dict | None = None,
           frame: tuple | None = FRAME, error: bool = False) -> dict:
    status = 'review_required' if passed is None else 'pass' if passed else 'fail'
    result = {'schema_version': 1, 'check': check, 'frame': list(frame) if frame else None,
              'status': 'error' if error else status, 'pass': passed,
              'thresholds': thresholds or {}, 'metrics': metrics, 'artifacts': artifacts or {}}
    dump(out_dir / 'metrics.json', result)
    return result


def run(check: str, out_dir: Path, action, *, frame: tuple | None = FRAME) -> int:
    cv2.setNumThreads(4)
    try:
        return int(action()['pass'] is False)
    except (OSError, ValueError, TypeError, KeyError, cv2.error) as exc:
        record(check, out_dir, False, {'error': str(exc)}, error=True, frame=frame)
        return 2
