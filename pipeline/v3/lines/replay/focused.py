"""Stage and merge a source-only retrace while preserving unrelated records."""
import argparse
import json
from pathlib import Path
import shutil

import cv2 as cv

from .render import boost, render
from .session import DOCS, FORMAT, launch

KEYS = ('lines', 'zones', 'grids')
PROMPT = '''Retrace only the three main handicap groups, the curved outparcel apron,
the sign-corner fan and other building/sign zones. Work only inside this folder;
no external files, network or subagents. Read method.md and lessons.md. Your output
is a replacement subset, not the full trace. locked.png and locked-shapes.png are
read-only context: do not output or redraw any of those markings. Do not output
unrelated dividers or arrows. First create and inspect close-up nearest-neighbor
crops with absolute pixel ticks of each target area in raw and boosted colour.
Use Python math yourself: isolate blue from local pavement and nonpaint, search
stripe angle/pitch/phase against exposed evidence, use polygon unions and subtract
usable bays as needed. Inspect your rendered result and log the measured support,
methods, ambiguities, and the rationale for each region in investigation.md.
Keep the handicap aisles and bays distinguished. Use one consistent shared grid
where evidence supports one physical family. Draw only paint as explicit strokes;
the clip boundary is not itself a painted line. Use stable descriptive group IDs.

''' + FORMAT


def subset(data: dict, zone_ids: set, *, stalls: bool = False) -> dict:
    return {
        'lines': [x for x in data['lines'] if x.get('zone') in zone_ids or
                  (stalls and x['kind'] == 'stall_line')],
        'zones': [x for x in data['zones'] if x['id'] in zone_ids],
        'grids': [x for x in data['grids'] if set(x['zones']) & zone_ids],
    }


def merge(data: dict, replacement: dict) -> dict:
    target = {z['id'] for z in data['zones'] if z['kind'] != 'wedge'}
    cut = subset(data, target)
    if any(x['kind'] == 'stall_line' for x in replacement['lines']) or any(
        x['kind'] == 'wedge' for x in replacement['zones']
    ):
        raise ValueError('Retrace attempted to add locked marking types')
    if any(x.get('zone') not in {z['id'] for z in replacement['zones']} for x in replacement['lines']):
        raise ValueError('Retrace attempted to add an unowned line')
    merged = {**data, **{k: [x for x in data[k] if x not in cut[k] or
                            (k == 'lines' and x['kind'] == 'stall_line')] + replacement[k] for k in KEYS}}
    ids = [x['id'] for k in KEYS for x in merged[k]]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate marking IDs')
    return merged


def run(source: Path, base: Path, work: Path, locks: Path, out: Path, model: str, timeout: int) -> None:
    data = json.loads(base.read_text())
    locked = subset(data, {z['id'] for z in data['zones'] if z['kind'] == 'wedge'}, stalls=True)
    locks.write_text(json.dumps(locked, indent=2))
    work.mkdir(mode=0o700)
    shutil.copyfile(source, work/'source.png')
    for file in ('method.md', 'lessons.md'):
        shutil.copyfile(DOCS/file, work/file)
    shutil.copyfile(Path(__file__).with_name('render.py'), work/'render.py')
    image = cv.imread(str(source))
    for name, view in [('boosted', boost(image)), ('locked', render(image, locked)),
                       ('locked-shapes', render(image, locked, 'shapes'))]:
        cv.imwrite(str(work/f'{name}.png'), view)
        if name.startswith('locked'):
            (work/f'{name}.png').chmod(0o400)
    receipt = launch(work, PROMPT, timeout, model=model, effort='xhigh')
    if receipt['exit']:
        raise RuntimeError(receipt)
    result = merge(data, json.loads((work/'result.json').read_text()))
    render(image, result)
    out.write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'base', 'work', 'locks', 'out'):
        p.add_argument(arg, type=Path)
    p.add_argument('--model', required=True)
    p.add_argument('--timeout', type=int, default=2700)
    run(**vars(p.parse_args()))
