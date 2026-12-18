"""What was supposed to go, decided from the original itself.

The pipeline's existing vehicle and person detector (``pipeline.v3.inspect.run.detect``: tiled
YOLO11-seg, person/bicycle/car/motorcycle/bus/truck) runs over the whole original and the whole
final. A detected object that is gone from the final is a wanted change, together with a margin
and its cast shadow (the "removal zone"). One that is still there, or only partly gone, is a
leftover candidate. Nothing here reads the pipeline's masks or keep marks.
"""
from __future__ import annotations

from pathlib import Path

import cv2 as cv
import numpy as np

from .common import blur, dilate, dump, load, mask_box, sha, upx
from .scene import Pair

WEIGHTS = (Path('/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals/RE-028/yolo11x-seg.pt'),
           Path(__file__).resolve().parents[3] / '.deps/yolo11m-seg.pt')
PEOPLE = {'person'}


def weights() -> Path:
    found = next((p for p in WEIGHTS if p.is_file()), None)
    if found is None:
        raise FileNotFoundError('No YOLO segmentation weights (yolo11x-seg.pt or .deps/yolo11m-seg.pt)')
    return found


def detect(path: Path, cache: Path, tile: int) -> list[dict]:
    """Cached whole-frame detections of one image file (run in a child process so the model's
    memory is returned when it finishes)."""
    import subprocess
    import sys
    key = sha(path)[:16]
    out = cache / f'detections-{key}.json'
    if not out.exists():
        cache.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, '-m', 'pipeline.v3.finder.wanted', str(path), str(out), str(int(tile))],
                       check=True, cwd=str(Path(__file__).resolve().parents[3]))
    return load(out)['detections']


def _detect_main(path: str, out: str, tile: str) -> None:
    from pipeline.v3.inspect.run import detect as tiled
    shape = cv.imread(path, cv.IMREAD_UNCHANGED).shape[:2]
    tiled(Path(path), weights(), np.ones(shape, bool), Path(out), size=int(tile), dedup='mask')


class Shape:
    """An object outline as a mask cropped to its box (full-frame masks would not fit in memory
    for 20-megapixel photos with a hundred cars)."""

    def __init__(self, box, mask):
        self.box = [int(v) for v in box]
        self.mask = mask

    @classmethod
    def from_row(cls, row: dict, shape, pad: int):
        pieces = [np.asarray(p, np.int32).reshape(-1, 2) for p in (row['polygon'], *row.get('parts', []))]
        pts = np.concatenate(pieces)
        h, w = shape[:2]
        x0, y0 = max(0, int(pts[:, 0].min()) - pad), max(0, int(pts[:, 1].min()) - pad)
        x1, y1 = min(w, int(pts[:, 0].max()) + 1 + pad), min(h, int(pts[:, 1].max()) + 1 + pad)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv.fillPoly(m, [p - [x0, y0] for p in pieces], 1)
        return cls([x0, y0, x1, y1], m > 0)

    def sl(self):
        x0, y0, x1, y1 = self.box
        return slice(y0, y1), slice(x0, x1)

    def area(self) -> int:
        return int(self.mask.sum())

    def paste(self, canvas: np.ndarray, mask=None) -> None:
        canvas[self.sl()] |= self.mask if mask is None else mask


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 12:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


def structure_corr(pair: Pair, sh: Shape, grow: int) -> float:
    """Correlation of the medium detail band inside an outline: 1 = same object, ~0 = gone."""
    m = dilate(sh.mask, grow) if grow else sh.mask
    ys, xs = sh.sl()
    return corr(pair.band('O', 'medium')[ys, xs][m], pair.band('F', 'medium')[ys, xs][m])


def shadow(pair: Pair, sh: Shape, others: np.ndarray) -> np.ndarray:
    # ``others``: other objects' pixels, cropped to the shape's box
    """Cast shadow inside the shape's padded box: original pixels next to the object clearly
    darker than the ground around it."""
    u = pair.u
    ys, xs = sh.sl()
    L = pair.LO[ys, xs]
    mm = sh.mask
    ring = dilate(mm, upx(10, u)) & ~dilate(mm, upx(3, u)) & ~others
    if ring.sum() < 20:
        return np.zeros_like(mm)
    ground = float(np.percentile(L[ring], 70))
    dark = (blur(L, u) < ground - pair.s['shadow_drop']) & ~mm
    n, lab = cv.connectedComponents(dark.astype(np.uint8), connectivity=8)
    touch = np.unique(lab[dilate(mm, upx(2, u)) & (lab > 0)])
    out = np.isin(lab, touch) & (lab > 0)
    size = max(mm.shape)
    if out.sum() > 1.5 * mm.sum():   # a dark area much bigger than the object is ground, not its shadow
        out &= dilate(mm, int(0.35 * size))
    return out


def model(pair: Pair, det_o: list[dict], det_f: list[dict]) -> dict:
    """Object inventory with a status each, plus the removal-zone mask."""
    s, u = pair.s, pair.u
    shape = pair.O.shape[:2]
    def pad_for(row):
        b = row['box']
        return int(0.7 * max(b[2] - b[0], b[3] - b[1]) + 12 * u)
    shapes_o = [Shape.from_row(r, shape, pad_for(r)) for r in det_o]
    shapes_f = [Shape.from_row(r, shape, upx(2, u)) for r in det_f]
    all_o = np.zeros(shape, bool)
    for sh in shapes_o:
        sh.paste(all_o)
    zone = np.zeros(shape, bool)
    objects = []
    used_f = set()

    def iou(a: Shape, b: Shape) -> float:
        x0, y0 = max(a.box[0], b.box[0]), max(a.box[1], b.box[1])
        x1, y1 = min(a.box[2], b.box[2]), min(a.box[3], b.box[3])
        if x1 <= x0 or y1 <= y0:
            return 0.0
        ma = a.mask[y0 - a.box[1]:y1 - a.box[1], x0 - a.box[0]:x1 - a.box[0]]
        mb = b.mask[y0 - b.box[1]:y1 - b.box[1], x0 - b.box[0]:x1 - b.box[0]]
        inter = int((ma & mb).sum())
        return inter / float(a.area() + b.area() - inter) if inter else 0.0

    for i, (row, sh) in enumerate(zip(det_o, shapes_o)):
        area = sh.area()
        if area < 12:
            continue
        best, best_iou = None, 0.0
        for j, sf in enumerate(shapes_f):
            v = iou(sh, sf)
            if v > best_iou:
                best, best_iou = j, v
        c = structure_corr(pair, sh, upx(1, u))
        if c >= s['kept_corr'] or best_iou >= 0.6:
            status = 'kept'
        elif c <= s['removed_corr'] and best_iou < 0.3:
            status = 'removed'
        else:
            status = 'partial'
        if best is not None and best_iou >= 0.3:
            used_f.add(best)
        obj = dict(id=f'o{i + 1}', cls=row['cls'], conf=round(row['conf'], 3), box=row['box'], area=area,
                   structure_corr=round(c, 3), final_iou=round(best_iou, 3), status=status, source='original')
        if status != 'kept':
            ys, xs = sh.sl()
            cast = shadow(pair, sh, all_o[ys, xs] & ~sh.mask)
            env = dilate(sh.mask, upx(s['envelope_pad'] + 0.12 * np.sqrt(area) / u, u)) | cast
            zone[ys, xs] |= env
            obj['zone_box'] = [xs.start, ys.start, xs.stop, ys.stop]
            obj['_shape'], obj['_shadow'], obj['_env'] = sh, cast, env
        objects.append(obj)
    for j, (row, sf) in enumerate(zip(det_f, shapes_f)):
        if j in used_f or sf.area() < 12:
            continue
        c = structure_corr(pair, sf, upx(1, u))
        status = 'kept' if c >= s['kept_corr'] else ('new' if c <= s['removed_corr'] else 'partial')
        objects.append(dict(id=f'f{j + 1}', cls=row['cls'], conf=round(row['conf'], 3), box=row['box'],
                            area=sf.area(), structure_corr=round(c, 3), final_iou=1.0, status=status, source='final'))
    return dict(objects=objects, zone=zone)

if __name__ == '__main__':
    import sys
    _detect_main(*sys.argv[1:4])
