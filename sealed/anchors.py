"""The anchor sheet: finished photos whose grades Berj fixes once, so the grader knows what the numbers mean.

    .venv/bin/python -m sealed.anchors FOLDER ORIGINAL=EDIT ORIGINAL=EDIT ORIGINAL=EDIT [SPARE_ORIGINAL=SPARE_EDIT ...]

Writes the pictures as anchor-1-original.*, anchor-1-edited.* and so on, a one-page sheet (PDF and JPG) with ten empty boxes per photo, and
grades.json with every grade blank. ``sealed grade`` refuses to run until photos 1 to 3 have all ten (a number, or "n/a").
"""
import json
from pathlib import Path
import shutil
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

CATEGORIES = ['overall', 'tone, color and light', 'sky and background', 'buildings', 'glass, frames and signs',
              'removal of vehicles, people and shadows', 'pavement', 'permanent fixtures', 'parking layout', 'paint look']
SCALE = ('98-100 could pass as a real daytime photo even at 4x   |   92-97 a demanding client accepts it   |   85-91 good, small faults\n'
         '75-84 faults visible at normal size   |   60-74 clearly edited, or wrong in places   |   under 60 obviously fake, damaged or wrong')
Image.MAX_IMAGE_PIXELS = None


def font(size: int, bold: bool = False):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf' % ('-Bold' if bold else ''), size)


def sheet(folder: Path, pairs: list[tuple[Path, Path]]) -> None:
    W, H, M = 3300, 5100, 110                          # 11 x 17 inches at 300 dots per inch
    page = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(page)
    d.text((M, 80), 'Anchor photos: your grades', font=font(74, True), fill='black')
    d.text((M, 182), 'Write one number from 0 to 100 in every box, for the edit on the right. These grades stay fixed and show the grader what your numbers mean.\n'
                     'Spare A or B can replace a photo you do not want to use. The spares have no parking paint yet, so write n/a in their last two boxes.', font=font(31), fill='black', spacing=12)
    d.text((M, 288), SCALE, font=font(29), fill=(70, 70, 70), spacing=10)
    y, side = 400, 690                                 # the boxes stand in a column on the right
    for i, (first, edit) in enumerate(pairs):
        spare = i >= 3
        wide, tall = ((W - 2 * M - side - 80) // 2, 890) if not spare else (960, 700)
        d.text((M, y), f'Photo {i + 1}' if not spare else f'Spare {"AB"[i - 3]}', font=font(44, True), fill='black')
        d.text((M + 300, y + 10), 'original', font=font(30), fill=(90, 90, 90))
        d.text((M + wide + 40, y + 10), 'edit', font=font(30), fill=(90, 90, 90))
        y += 60
        for k, path in enumerate((first, edit)):
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert('RGB')
                im.thumbnail((wide, tall), Image.Resampling.LANCZOS)
            page.paste(im, (M + k * (wide + 40), y))
            height = im.height if k == 0 else max(height, im.height)
        step = max(66, min(86, height // 10))
        for n, c in enumerate(CATEGORIES):
            x, yy = W - M - side, y + n * step
            d.rectangle([x, yy, x + 130, yy + step - 10], outline='black', width=4)
            d.text((x + 148, yy + step // 2 - 22), c.replace('removal of vehicles, people and shadows', 'vehicles, people, shadows gone'), font=font(28), fill='black')
        y += max(height, 10 * step) + 22
    if y > H:
        raise SystemExit(f'the sheet is {y - H} dots too long')
    page.save(folder / 'anchor-sheet.jpg', quality=92, dpi=(300, 300))
    page.save(folder / 'anchor-sheet.pdf', 'PDF', resolution=300)


def main() -> None:
    folder, pairs = Path(sys.argv[1]), [tuple(Path(p) for p in a.split('=')) for a in sys.argv[2:]]
    if len(pairs) < 3:
        raise SystemExit('give three photos, then the spares')
    folder.mkdir(parents=True, exist_ok=True)
    for i, pair in enumerate(pairs, 1):
        name = f'anchor-{i}' if i <= 3 else f'spare-{"ab"[i - 4]}'
        for role, path in zip(('original', 'edited'), pair):
            shutil.copyfile(path, folder / f'{name}-{role}{path.suffix.lower()}')
    grades = folder / 'grades.json'
    if not grades.exists():                              # never over grades that are already there
        grades.write_text(json.dumps({str(i) if i <= 3 else f'spare {"ab"[i - 4]}': {c: None for c in CATEGORIES} for i in range(1, len(pairs) + 1)}, indent=1))
    sheet(folder, pairs)


if __name__ == '__main__':
    main()
