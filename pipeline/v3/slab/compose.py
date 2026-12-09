"""Layer stack: full-frame RGBA layers, exact integer compositing, layered PSD and its recompose proof."""
from __future__ import annotations

from pathlib import Path

import cv2 as cv
import numpy as np

from . import common as c


class Stack:
    """Ordered straight-alpha layers over a base frame. `frame` is always the exact recompose."""

    def __init__(self, base, dest: Path, start: int = 0, stage: str = ''):
        self.base = base
        self.frame = base.copy()
        self.dest = Path(dest)
        self.layers = []
        self.start = start
        self.stage = stage
        (self.dest / 'layers').mkdir(parents=True, exist_ok=True)

    def add(self, name: str, rgb, alpha, *, group: str = '') -> dict:
        """Add a layer; pixels with zero alpha are stored as zero so files stay small."""
        box = c.bbox(alpha > 0)
        row = dict(name=name, group=group or self.stage, path=None, xy=[0, 0], alpha_pixels=0)
        if box is not None:
            s = c.sl(box)
            a = alpha[s]
            px = rgb[s].copy()
            px[a == 0] = 0
            row.update(path=f'layers/{self.start + len(self.layers) + 1:02d}_{name.lower().replace(" ", "_").replace("/", "-")}.png',
                       xy=[box[0], box[1]], alpha_pixels=int(np.count_nonzero(a)))
            c.write(self.dest / row['path'], np.dstack((px, a)))
            self.frame[s] = c.blend(self.frame[s], px, a)
        self.layers.append(row)
        return row

    def save(self, name: str) -> None:
        c.dump(self.dest / 'work' / f'layers_{name}.json', self.layers)


def all_layers(dest: Path, stages=('clear', 'condition', 'sweep')) -> list:
    rows = []
    for name in stages:
        path = Path(dest) / 'work' / f'layers_{name}.json'
        if path.exists():
            rows += c.load(path)
    return rows


def flatten(rows, dest: Path, shape, names) -> np.ndarray:
    """One full-frame RGBA that equals the named layers composited in order on nothing."""
    rgb = np.zeros(shape, np.float32)
    alpha = np.zeros(shape[:2], np.float32)
    for row in rows:
        if row['name'] not in names or not row['path']:
            continue
        px = c.read(dest / row['path'], cv.IMREAD_UNCHANGED)
        x, y = row['xy']
        h, w = px.shape[:2]
        a = px[..., 3].astype(np.float32) / 255
        s = np.s_[y:y + h, x:x + w]
        out_a = a + alpha[s] * (1 - a)
        rgb[s] = (px[..., :3].astype(np.float32) * a[..., None] + rgb[s] * (alpha[s] * (1 - a))[..., None]) / np.maximum(out_a, 1e-6)[..., None]
        alpha[s] = out_a
    return np.dstack((c.u8(rgb), c.u8(alpha * 255)))


def restack(base, dest: Path) -> np.ndarray:
    frame = base.copy()
    for row in all_layers(dest):
        if not row['path']:
            continue
        px = c.read(dest / row['path'], cv.IMREAD_UNCHANGED)
        x, y = row['xy']
        h, w = px.shape[:2]
        view = frame[y:y + h, x:x + w]
        view[:] = c.blend(view, px[..., :3], px[..., 3])
    return frame


def write_psd(base_path: Path, dest: Path, target: Path, name: str = 'slab.psd') -> dict:
    """Layered PSD (base + one pixel layer per stage layer) and proof that it recomposes to `target`."""
    from PIL import Image
    from psd_tools import PSDImage
    from psd_tools.api.layers import PixelLayer
    from psd_tools.constants import Compression
    Image.MAX_IMAGE_PIXELS = None
    rgb = lambda p: Image.open(p).convert('RGB')
    doc = PSDImage.frompil(rgb(target).convert('RGBA'))
    PixelLayer.frompil(rgb(base_path), doc, name='Daylight base', compression=Compression.ZIP)
    rows = all_layers(dest)
    c.dump(dest / 'layers.json', rows)
    for row in rows:
        if not row['path']:
            continue
        x, y = row['xy']
        PixelLayer.frompil(Image.open(dest / row['path']).convert('RGBA'), doc, name=row['name'],
                           left=x, top=y, compression=Compression.ZIP)
    doc._update_record()
    path = dest / name
    with path.open('wb') as f:
        doc._record.write(f)
    # Proof: reopen, composite the stored layers with the same integer blend, compare with the PNG.
    doc = PSDImage.open(path)
    layers = list(doc)
    frame = np.asarray(layers[0].topil().convert('RGB')).copy()
    for layer in layers[1:]:
        x, y, r, b = layer.bbox
        px = np.asarray(layer.topil().convert('RGBA'))
        frame[y:b, x:r] = c.blend(frame[y:b, x:r], px[..., :3], px[..., 3])
    want = np.asarray(rgb(target))
    diff = int(np.any(frame != want, axis=2).sum())
    flat = int(np.any(np.asarray(doc.topil().convert('RGB')) != want, axis=2).sum())
    proof = dict(psd=str(path.name), sha256=c.sha(path), bytes=path.stat().st_size, layers=[l.name for l in layers],
                 recompose_pixel_differences=diff, flattened_preview_pixel_differences=flat)
    c.dump(dest / 'psd_verify.json', proof)
    return proof
