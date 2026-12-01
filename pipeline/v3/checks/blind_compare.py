"""Create a blinded, native-scale A/B(/C) sheet with separately held key."""
import argparse
import json
import secrets
from pathlib import Path

if __package__:
    from .common import box_ok, dump, image_ok, load, record, run
    from .sheet import write_sheet
else:
    from common import box_ok, dump, image_ok, load, record, run
    from sheet import write_sheet


def blind_compare(candidates: dict, boxes: list, out_dir: Path, key_path: Path) -> dict:
    """Candidates map private string identifiers to BGR8 full-frame images."""
    if not 2 <= len(candidates) <= 3 or not boxes:
        raise ValueError('requires two or three candidates and at least one box')
    for image in candidates.values():
        image_ok(image)
    for box in boxes:
        box_ok(box)
    if key_path.resolve().is_relative_to(out_dir.resolve()):
        raise ValueError('blind key must be outside the reviewer output directory')
    order = list(candidates)
    secrets.SystemRandom().shuffle(order)
    labels = list('ABC'[:len(order)])
    write_sheet([candidates[name] for name in order], {f'Crop {i}': b for i, b in enumerate(boxes, 1)},
                labels, out_dir / 'blind-100pct.png')
    dump(key_path, {'labels': dict(zip(labels, order, strict=True))})
    return record('blind_compare', out_dir, None, {'boxes': boxes, 'labels': labels},
                  artifacts={'sheet': 'blind-100pct.png'})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('images', nargs='+', type=Path)
    p.add_argument('--boxes', type=Path, required=True, help='JSON list of frame crop boxes')
    p.add_argument('--key', type=Path, required=True, help='private key outside out-dir')
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    return run('blind_compare', a.out_dir, lambda: blind_compare(
        {str(path): load(path) for path in a.images}, json.loads(a.boxes.read_text()), a.out_dir, a.key))


if __name__ == '__main__':
    raise SystemExit(main())
