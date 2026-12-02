"""Lossless master, independently decoded layer proof, and native review crops."""
import cv2 as cv
import numpy as np
from PIL import Image

from .checks import sl
from .fraser import bounds


def write(path, image):
    opts = [cv.IMWRITE_PNG_COMPRESSION, 2] if path.suffix == '.png' else [cv.IMWRITE_JPEG_QUALITY, 94]
    if not cv.imwrite(str(path), image, opts):
        raise OSError(f'Could not write {path}')


def preview(image, width=2048):
    return cv.resize(image, (width, round(image.shape[0]*width/image.shape[1])), interpolation=cv.INTER_AREA)


def patch(box, before, after):
    return box, after.copy(), np.any(before != after, axis=2)


def boxed(mask, image):
    box = bounds(mask)
    s = sl(box)
    return box, image[s].copy(), mask[s].copy()


def psd(path, v1, base, final, layers):
    from psd_tools import PSDImage
    from psd_tools.api.layers import PixelLayer
    from psd_tools.constants import BlendMode

    rgb = lambda a: Image.fromarray(a[..., ::-1])
    doc = PSDImage.frompil(rgb(final))
    PixelLayer.frompil(rgb(v1), doc, name='Frozen daylight V1')
    for name, arr, mode in [('Medium grade V1 - light', cv.subtract(base,v1), BlendMode.LINEAR_DODGE),
                            ('Medium grade V1 - shade', cv.subtract(v1,base), BlendMode.SUBTRACT)]:
        layer = PixelLayer.frompil(rgb(arr), doc, name=name)
        layer.blend_mode = mode
    for name, (box, im, mask), visible in layers:
        if not mask.any():
            continue
        img = rgb(im)
        img.putalpha(Image.fromarray(mask.astype(np.uint8)*255))
        layer = PixelLayer.frompil(img, doc, name=name, left=box[0], top=box[1])
        layer.visible = visible
    doc._update_record()
    with path.open('wb') as f:
        doc._record.write(f)
    del doc
    doc = PSDImage.open(path)
    if not np.array_equal(np.asarray(doc.topil()), final[..., ::-1]):
        raise ValueError('Stored PSD preview diverged')
    merged = np.zeros_like(final)
    for layer in doc:
        if not layer.visible:
            continue
        data = np.asarray(layer.topil().convert('RGBA'))
        arr = data[..., :3][..., ::-1]
        dest = merged[sl(layer.bbox)]
        if layer.blend_mode == BlendMode.LINEAR_DODGE:
            dest[:] = cv.add(dest, arr)
        elif layer.blend_mode == BlendMode.SUBTRACT:
            dest[:] = cv.subtract(dest, arr)
        else:
            np.copyto(dest, arr, where=(data[..., 3] == 255)[...,None])
    if not np.array_equal(merged, final):
        raise ValueError('Decoded visible PSD layers diverged')
    return [dict(name=l.name, visible=l.visible) for l in doc]
