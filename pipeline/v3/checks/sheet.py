"""Native-pixel contact sheet; no resampling or metadata copied from inputs."""
from pathlib import Path

from PIL import Image, ImageDraw


def write_sheet(images: list, boxes: dict, headers: list[str], path: Path) -> None:
    boxes = list(boxes.items())
    width = max(x1-x0 for _, (x0, y0, x1, y1) in boxes)
    height = sum(y1-y0+26 for _, (x0, y0, x1, y1) in boxes)
    stride = width+12
    canvas = Image.new('RGB', (stride*len(images)+12, height+8), '#202020')
    draw = ImageDraw.Draw(canvas)
    top = 0
    for name, (x0, y0, x1, y1) in boxes:
        for col, (image, label) in enumerate(zip(images, headers, strict=True)):
            left = 12 + stride*col
            draw.text((left, top+6), f'{name} | {label}', fill='white')
            canvas.paste(Image.fromarray(image[y0:y1, x0:x1, ::-1]), (left, top+24))
        top += y1-y0+26
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, compress_level=3)
