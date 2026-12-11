"""Prepare isolated workspace inputs and call one subscription-backed Codex session."""
import argparse
import json
from pathlib import Path
from shlex import quote
import shutil
import sys

try:
    from ..trace.session import agent_session
except ModuleNotFoundError as exc:
    if exc.name not in ('pipeline.v3.lines.trace','pipeline.v3.lines.trace.session'):
        raise
    from ..loop.trace import agent_session

DOCS = Path(__file__).resolve().parents[4] / 'replay'
FORMAT = '''Use source-native pixel coordinates (origin top-left, y increases downward).
The JSON object has three arrays:
- lines: {id, kind, color, points, row?, zone?, visibility?}. kind=stall_line, divider, zone_edge, or other; color=white, yellow, or blue. row is a stable row ID; zone is the owning zone ID if applicable. visibility records observed, partial, or inferred. Use a separate record for each physical stroke.
- zones: {id, kind, color, polygon, holes?, row?, group?, part?}. kind=wedge, curved, handicap, sign, or other. row is an optional representative row ID, also record row IDs in rows where useful. group is an optional feature ID associating zones. part can name a shape role. Polygon/holes are open vertex lists defining the clip only. Use lines to show actual paint.
- grids: {id, zones, angle_deg, pitch_px, phase_px, color?}, where zones lists one or more zone IDs for the clip. A stripe runs parallel to (cos(angle), sin(angle)); its normal projection is phase + integer*pitch. Use explicit lines with kind=stripe for any nonperiodic strokes. IDs are globally unique.
Render with `python render.py source.png result.json preview.png`, optionally `--view shapes|lines|stripes` or `--vectors`. Save geometry as result.json and an investigation.md with inventory, source observations, computations run, evidence limits and changes. Use Python (numpy/cv2/shapely) and view your own crop files freely inside this workspace.'''
TRACE = '''Trace all visible and defensibly inferred parking markings on source.png. Read method.md. You direct the investigations and run the numerical fits yourself; the renderer does not interpret the marking. Finish with complete result.json and investigation.md per the format below. Stay within the staged working folder: do not search for past projects, external images, benchmark or other runs. Do not use network or subagents.\n\n'''+FORMAT
FIX = '''Apply only the localized corrections in review.json to candidate.json based on source.png. Preserve all other feature records, including their ids and numeric values. If a correction is not supported by the image, do not speculate; document the reason. Stay within the staged working folder. Do not use network or subagents.\n\n'''+FORMAT


def run(work, source, config, candidate=None, review=None, timeout=3600, *, effort='high', model=None):
    work = Path(work).resolve()
    work.mkdir(mode=0o700)
    source = Path(source)
    shutil.copyfile(source, work/'source.png')
    shutil.copyfile(Path(__file__).with_name('render.py'),work/'render.py')
    if config in ('A','B'):
        shutil.copyfile(DOCS/'method.md',work/'method.md')
        prompt = TRACE
        if config == 'B':
            shutil.copyfile(DOCS/'lessons.md',work/'lessons.md')
            prompt += '\nAlso read lessons.md before tracing.'
    elif config == 'fix':
        shutil.copyfile(candidate,work/'candidate.json')
        shutil.copyfile(review,work/'review.json')
        prompt = FIX
    else:
        raise ValueError(config)
    (work/'prompt.txt').write_text(prompt)
    return launch(work,prompt,timeout,effort=effort,model=model)


def launch(work, prompt, timeout, *, effort='high', model=None):
    # Codex login shells can reset PATH. Do not resolve the venv's Python symlink.
    python = DOCS.parent / '.venv/bin/python'
    if not python.is_file():
        python = Path(sys.executable).absolute()
    prompt = (f'For every Python command use `{quote(str(python))} -E` in place of '
              '`python` or `python3`, including renderer examples. This is the local '
              'toolbox; do not install packages.\n\n' + prompt)
    (work/'prompt.txt').write_text(prompt)
    options = {} if model is None else {'model':model}
    images = [p for p in [work/'source.png'] if p.is_file()]
    r=agent_session(work,images,prompt,effort=effort,timeout=timeout,**options)
    (work/'receipt.json').write_text(json.dumps(r,indent=2))
    return r


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', choices=['A','B','fix'])
    p.add_argument('source',type=Path)
    p.add_argument('work',type=Path)
    p.add_argument('--candidate',type=Path)
    p.add_argument('--review',type=Path)
    p.add_argument('--timeout',type=int,default=3600)
    p.add_argument('--effort',choices=('low','medium','high','xhigh'),default='high')
    p.add_argument('--model')
    a = p.parse_args()
    receipt = run(a.work,a.source,a.config,a.candidate,a.review,a.timeout,
                  effort=a.effort,model=a.model)
    print(json.dumps(receipt))
    sys.exit(bool(receipt['exit']))
