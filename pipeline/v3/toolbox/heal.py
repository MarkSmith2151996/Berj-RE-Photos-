"""A cropped, headless GIMP 2.10 / Resynthesizer adapter."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image


def synthesize(rgb: np.ndarray, target: np.ndarray, corpus: np.ndarray,
               *, context: int, neighbors: int, tries: int, timeout: float) -> np.ndarray:
    if not corpus.any():
        raise ValueError('heal: sample ring has no admissible donors')
    with TemporaryDirectory(prefix='toolbox-gimp-') as tmp:
        root = Path(tmp)
        for name in ('target', 'corpus'):
            Image.fromarray(rgb).save(root / f'{name}.png')
        for name, mask in [('target', target), ('corpus', corpus)]:
            Image.fromarray(mask.astype(np.uint8) * 255).save(root / f'{name}-mask.png')
        script = f'''(begin
          (define dir {json.dumps(str(root) + '/')})
          (define (open-img name)
            (car (gimp-file-load RUN-NONINTERACTIVE (string-append dir name) name)))
          (define (select-mask img name)
            (let* ((path (string-append dir name))
                   (layer (car (gimp-file-load-layer RUN-NONINTERACTIVE img path))))
              (gimp-image-insert-layer img layer 0 0)
              (gimp-image-select-color img CHANNEL-OP-REPLACE layer '(255 255 255))
              (gimp-image-remove-layer img layer)))
          (define dst (open-img "target.png"))
          (define src (open-img "corpus.png"))
          (define layer (car (gimp-image-get-active-layer dst)))
          (define donor (car (gimp-image-get-active-layer src)))
          (gimp-context-set-sample-merged FALSE)
          (gimp-context-set-sample-threshold-int 0)
          (gimp-context-set-antialias FALSE)
          (gimp-context-set-feather FALSE)
          (select-mask dst "target-mask.png")
          (select-mask src "corpus-mask.png")
          (plug-in-resynthesizer RUN-NONINTERACTIVE dst layer 0 0 {context} donor -1 -1 0.5 0.117 {neighbors} {tries})
          (gimp-selection-none dst)
          (file-png-save-defaults RUN-NONINTERACTIVE dst layer (string-append dir "result.png") "result.png")
          (gimp-image-delete dst)
          (gimp-image-delete src))'''
        proc = subprocess.run(['gimp-console', '-n', '-i', '-d', '-f',
                               '--batch-interpreter=plug-in-script-fu-eval', '-b', script,
                               '-b', '(gimp-quit 0)'], capture_output=True, text=True,
                              timeout=timeout, env={**os.environ, 'GEGL_USE_OPENCL': 'no'})
        path = root / 'result.png'
        if proc.returncode or not path.is_file():
            raise RuntimeError(f'GIMP/Resynthesizer heal failed ({proc.returncode}): {proc.stderr[-2500:]}')
        with Image.open(path) as output:
            return np.array(output.convert('RGB'))


def sample_ring(target: np.ndarray, width: int, surface: np.ndarray | None) -> np.ndarray:
    """Only real donor pixels <= width euclidean pixels from the hole."""
    distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ring = (~target) & (distance <= width)
    return ring if surface is None else ring & (surface > 0)
