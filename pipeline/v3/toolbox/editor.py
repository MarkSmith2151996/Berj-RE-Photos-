"""The layer stack and its hash-checked JSON Lines recipe."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .heal import sample_ring, synthesize


def digest(array: np.ndarray) -> str:
    h = hashlib.sha256(str((array.shape, array.dtype.str)).encode())
    h.update(np.ascontiguousarray(array))
    return h.hexdigest()


def file_digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path: str | Path, mode: str = 'RGB') -> np.ndarray:
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert(mode))


def bounds(mask: np.ndarray) -> tuple[int, int, int, int]:
    x, y, w, h = cv2.boundingRect(mask)
    return x, y, x + w, y + h


def region(box: tuple[int, int, int, int]) -> tuple[slice, slice]:
    x0, y0, x1, y1 = box
    return slice(y0, y1), slice(x0, x1)


def blend(before: np.ndarray, paint: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Integer alpha compositing; alpha 0 is exactly the input byte, never color-converted."""
    a = alpha[..., None].astype(np.uint32)
    return ((before * (255 - a) + paint * a + 127) // 255).astype(np.uint8)


@dataclass
class Layer:
    name: str
    box: tuple[int, int, int, int]
    before: np.ndarray
    paint: np.ndarray
    scope: np.ndarray
    alpha: np.ndarray


class Editor:
    """Apply named tools using JSON-compatible keyword arguments. Render returns a copy."""

    def __init__(self, base: str | Path, recipe: str | Path | None = None):
        path = Path(base).resolve()
        self.recipe = Path(recipe).resolve() if recipe is not None else None
        self.base = load(path)
        with Image.open(path) as image:
            self.icc = image.info.get('icc_profile')
        self._image = self.base.copy()
        self._selection = np.zeros(self.base.shape[:2], np.uint8)
        self.references: dict[str, np.ndarray] = {}
        self.layers: list[Layer] = []
        self._undo: list[tuple[str, Layer | str, np.ndarray | None]] = []
        self.rows: list[dict] = []
        self._log({'tool': 'open', 'settings': {'base': str(path)}, 'version': 1,
                   'selection_sha256': digest(self._selection), 'result_sha256': digest(self.base),
                   'input_sha256': file_digest(path)})

    def _log(self, row: dict) -> None:
        if self.recipe is not None:
            mode = 'x' if not self.rows else 'a'
            with self.recipe.open(mode, encoding='utf-8') as output:
                output.write(json.dumps(row, sort_keys=True) + '\n')
        self.rows.append(row)

    def render(self) -> np.ndarray:
        return self._image.copy()

    @property
    def selection(self) -> np.ndarray:
        return self._selection.copy()

    def _asset(self, path: str, mode: str = 'RGB') -> np.ndarray:
        data = load(path, mode)
        if data.shape[:2] != self.base.shape[:2]:
            raise ValueError(f'asset is not aligned with the canvas: {path}')
        return data

    def _source(self, name: str, box: tuple[int, int, int, int]) -> np.ndarray:
        key = region(box)
        if name in {'base', 'current'}:
            return (self.base if name == 'base' else self._image)[key]
        if name in self.references:
            return self.references[name][key]
        # Recompose only the requested window through the named earlier layer.
        dst = self.base[key].copy()
        x, y, r, b = box
        for layer in self.layers:
            lx, ly, lr, lb = layer.box
            a, c, d, e = max(x, lx), max(y, ly), min(r, lr), min(b, lb)
            if a < d and c < e:
                dest = region((a-x, c-y, d-x, e-y))
                src = region((a-lx, c-ly, d-lx, e-ly))
                dst[dest] = blend(dst[dest], layer.paint[src], layer.alpha[src])
            if layer.name == name:
                return dst
        raise ValueError(f'unknown source layer {name!r}')

    def _select(self, *, polygons=None, mask=None, color=None, box=None,
                combine='replace', grow=0, shrink=0, feather=0.0) -> None:
        h, w = self._selection.shape
        if min(grow, shrink, feather) < 0:
            raise ValueError('selection radii must be nonnegative')
        chosen = np.full((h, w), 255, np.uint8)
        if polygons is not None:
            canvas = Image.new('L', (w, h))
            for polygon in polygons:
                ImageDraw.Draw(canvas).polygon([tuple(p) for p in polygon], fill=255)
            chosen = np.minimum(chosen, np.asarray(canvas))
        if mask is not None:
            chosen = np.minimum(chosen, self._asset(mask, 'L'))
        if box is not None:
            x, y, r, b = box
            if not (0 <= x < r <= w and 0 <= y < b <= h):
                raise ValueError('selection box is outside the canvas')
            gate = np.zeros_like(chosen)
            gate[region(box)] = 255
            chosen = np.minimum(chosen, gate)
        if color is not None:
            mode, lo, hi = color['space'], np.array(color['low']), np.array(color['high'])
            if mode not in {'rgb', 'hsv'} or lo.shape != (3,) or hi.shape != (3,):
                raise ValueError('color range requires rgb/hsv and three low/high values')
            k = region(bounds(chosen))
            if chosen[k].size:
                rgb = self._image[k]
                values = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV) if mode == 'hsv' else rgb
                match = (values >= lo) & (values <= hi)
                if mode == 'hsv' and lo[0] > hi[0]:
                    match[..., 0] = (values[..., 0] >= lo[0]) | (values[..., 0] <= hi[0])
                chosen[k] *= match.all(axis=-1)
        for size, op in [(grow, cv2.dilate), (shrink, cv2.erode)]:
            if size:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*size+1, 2*size+1))
                chosen = op(chosen, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        if feather:
            # Feather inward so it cannot grant write permission beyond this support.
            ksize = 2 * int(np.ceil(3*feather)) + 1
            soft = cv2.GaussianBlur(chosen, (ksize, ksize), feather, borderType=cv2.BORDER_CONSTANT)
            chosen = np.minimum(chosen, soft)
        if combine == 'union':
            chosen = np.maximum(self._selection, chosen)
        elif combine == 'intersect':
            chosen = np.minimum(self._selection, chosen)
        elif combine == 'subtract':
            chosen = np.minimum(self._selection, 255-chosen)
        elif combine != 'replace':
            raise ValueError(f'unknown selection combination {combine!r}')
        self._selection = chosen

    def _name(self, name: str | None) -> str:
        name = name or f'layer-{len(self.rows):03d}'
        if name in {'base', 'current', *self.references} or any(l.name == name for l in self.layers):
            raise ValueError(f'layer name already in use: {name}')
        return name

    def _heal(self, box, *, ring=32, same_surface=False, surface_mask=None,
              context=1, neighbors=24, tries=200, timeout=120.0) -> np.ndarray:
        if not same_surface and surface_mask is not None:
            raise ValueError('set same_surface=true to use a donor surface mask')
        if same_surface and surface_mask is None:
            raise ValueError('same_surface requires a donor surface mask')
        if ring < 1 or not 0 <= context <= 8 or not 1 <= neighbors <= 64 or tries < 1:
            raise ValueError('invalid heal parameters')
        x, y, r, b = box
        h, w = self._selection.shape
        xx, yy = max(0, x-ring), max(0, y-ring)
        pad = region((xx, yy, min(w, r+ring), min(h, b+ring)))
        target = self._selection[pad] > 0
        surface = None if not same_surface else self._asset(surface_mask, 'L')[pad]
        corpus = sample_ring(target, ring, surface)
        candidate = synthesize(self._image[pad], target, corpus, context=context, neighbors=neighbors,
                               tries=tries, timeout=timeout)
        return candidate[region((x-xx, y-yy, r-xx, b-yy))]

    def apply(self, tool: str, **settings) -> dict:
        """Apply one call and record the exact effective write mask and result digest."""
        start = perf_counter()
        # Normalize and freeze caller-owned settings before applying them.
        def encode_path(value):
            if isinstance(value, Path):
                return str(value)
            raise TypeError(f'cannot encode recipe setting: {type(value).__name__}')

        settings = json.loads(json.dumps(settings, default=encode_path, allow_nan=False))
        args = settings.copy()
        inputs = {}
        for field in ('mask', 'path', 'surface_mask'):
            if isinstance(args.get(field), str):
                args[field] = settings[field] = str(Path(args[field]).resolve())
                inputs[field] = file_digest(Path(args[field]))

        scope = self._selection
        box = bounds(scope)
        prior = None
        if tool == 'select':
            self._select(**args)
            scope = self._selection
            box = bounds(scope)
        elif tool == 'export':
            path = Path(args.pop('output')).resolve()
            if args or path.suffix.lower() != '.png':
                raise ValueError('export takes a PNG output path')
            settings['output'] = str(path)
            self._save(path)
        elif tool == 'add' and args.get('reference', False):
            if set(args) != {'path', 'name', 'reference'}:
                raise ValueError('reference requires a path and name')
            name = self._name(args['name'])
            self.references[name] = self._asset(args['path'])
            self._undo.append(('reference', name, None))
        elif tool == 'undo':
            if args or not self._undo:
                raise ValueError('undo needs a previous layer operation and no settings')
            kind, layer, old = self._undo.pop()
            if kind == 'reference':
                del self.references[layer]
                scope = np.zeros_like(scope)
                box = bounds(scope)
            else:
                box = layer.box
                k = region(box)
                prior = self._image[k].copy()
                scope = np.zeros_like(scope)
                if kind == 'mask':
                    scope[k] = np.where(layer.alpha != old, np.maximum(layer.alpha, old), 0)
                    layer.alpha = old
                    self._image[k] = blend(layer.before, layer.paint, old)
                else:
                    scope[k] = layer.alpha
                    self._image[k] = layer.before
                    self.layers.pop()
        elif tool == 'mask':
            if set(args) != {'mask'} or not self.layers:
                raise ValueError('mask requires a mask path and an existing edit layer')
            layer = self.layers[-1]
            box = layer.box
            k = region(box)
            old = layer.alpha
            alpha = np.minimum(np.minimum(layer.scope, scope[k]), self._asset(args['mask'], 'L')[k])
            layer.alpha = np.where(scope[k] > 0, alpha, old)
            prior = self._image[k].copy()
            self._image[k] = blend(layer.before, layer.paint, layer.alpha)
            self._undo.append(('mask', layer, old))
        elif tool in {'add', 'clone', 'patch', 'heal', 'history_brush', 'adjust'}:
            x, y, r, b = box
            if x == r:
                raise ValueError(f'{tool} requires a nonempty selection')
            k = region(box)
            prior = self._image[k].copy()
            name = self._name(args.pop('name', None))
            if tool == 'add':
                paint = self._asset(args.pop('path'))[k]
                args.pop('reference', False)
                if args:
                    raise ValueError('unknown add settings')
            elif tool in {'clone', 'patch', 'history_brush'}:
                src = args.pop('source', 'base' if tool == 'history_brush' else 'current')
                dx, dy = (0, 0) if tool == 'history_brush' else args.pop('offset')
                if args or not (0 <= x+dx < r+dx <= self.base.shape[1] and
                                0 <= y+dy < b+dy <= self.base.shape[0]):
                    raise ValueError('invalid offset or settings')
                paint = self._source(src, (x+dx, y+dy, r+dx, b+dy)).copy()
            elif tool == 'heal':
                defaults = dict(ring=32, same_surface=False, surface_mask=None, context=1,
                                neighbors=24, tries=200, timeout=120.0)
                args = defaults | args
                settings = defaults | settings
                paint = self._heal(box, **args)
            else:
                paint = adjust(prior, **args)
            alpha = scope[k].copy()
            layer = Layer(name, box, prior, paint, alpha, alpha)
            self._image[k] = blend(prior, paint, alpha)
            self.layers.append(layer)
            self._undo.append(('edit', layer, None))
        else:
            raise ValueError(f'unknown tool {tool!r}')

        k = region(box)
        result = self._image[k]
        changed = np.any(prior != result, axis=-1) if prior is not None else np.zeros(result.shape[:2], bool)
        if np.any(changed & (scope[k] == 0)):
            raise RuntimeError(f'{tool} escaped its selection')
        row = dict(tool=tool, settings=settings, selection_sha256=digest(scope), box=box,
                   result_sha256=digest(self._image if tool == 'export' else result),
                   changed=int(changed.sum()), input_sha256=inputs, seconds=round(perf_counter()-start, 4))
        if tool == 'export':
            row['png_sha256'] = file_digest(path)
        self._log(row)
        return row

    def _save(self, path: Path) -> None:
        Image.fromarray(self._image).save(path, format='PNG', compress_level=3, icc_profile=self.icc)


def adjust(rgb: np.ndarray, *, kind: str, amount=0., hue=0., saturation=0., lightness=0.,
           black=0., white=255., gamma=1., points=None) -> np.ndarray:
    """Pointwise master curves/levels, HSV changes, vibrance and midtone dodge/burn."""
    x = rgb.astype(np.float32) / 255.
    if kind == 'levels':
        if not 0 <= black < white <= 255 or gamma <= 0:
            raise ValueError('levels require black < white and gamma > 0')
        x = np.clip((rgb.astype(np.float32)-black)/(white-black), 0, 1) ** (1/gamma)
    elif kind == 'curves':
        p = np.asarray(points, dtype=float)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or np.any(np.diff(p[:, 0]) <= 0):
            raise ValueError('curves require ordered [input, output] points in bytes')
        x = np.interp(rgb, p[:, 0], p[:, 1]) / 255.
    elif kind in {'hue_saturation', 'vibrance'}:
        hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
        s = hsv[..., 1]
        hsv[..., 0] = (hsv[..., 0] + hue) % 360
        hsv[..., 1] = np.clip(s * (1 + (saturation if kind == 'hue_saturation' else amount*(1-s))), 0, 1)
        hsv[..., 2] = np.clip(hsv[..., 2] + lightness, 0, 1)
        x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    elif kind in {'dodge', 'burn'}:
        sign = 1 if kind == 'dodge' else -1
        x = x + sign * amount * x * (1 - x)
    else:
        raise ValueError(f'unknown adjustment {kind!r}')
    return np.rint(np.clip(x, 0, 1)*255).astype(np.uint8)


def replay(recipe: str | Path, output: str | Path | None = None) -> Editor:
    """Re-execute, including heals, checking each receipt. Never write old export paths."""
    with Path(recipe).open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    header = rows[0] if rows else {}
    if header.get('version') != 1 or header.get('tool') != 'open':
        raise ValueError('unsupported or missing recipe header')
    editor = Editor(**header['settings'])
    if editor.rows[0] != header:
        raise ValueError('recipe base does not match original bytes')
    for i, row in enumerate(rows[1:], 2):
        if row['tool'] == 'export':
            if (digest(editor._image) != row['result_sha256'] or
                    digest(editor._selection) != row['selection_sha256']):
                raise ValueError(f'recipe mismatch at line {i} (export)')
            editor.rows.append(row)
            continue
        got = editor.apply(row['tool'], **row['settings'])
        keys = ('selection_sha256', 'result_sha256', 'input_sha256', 'changed', 'box')
        if any(json.dumps(got[key]) != json.dumps(row[key]) for key in keys):
            raise ValueError(f'recipe mismatch at line {i} ({row["tool"]})')
    if output is not None:
        destination = Path(output)
        if destination.suffix.lower() != '.png':
            raise ValueError('replay takes a PNG output path')
        editor._save(destination)
        if rows[-1]['tool'] == 'export' and file_digest(destination) != rows[-1]['png_sha256']:
            raise ValueError('replayed PNG differs from the recipe export')
    return editor
