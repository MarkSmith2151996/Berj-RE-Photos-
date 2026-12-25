"""The only tools a sealed session has. A small MCP server on stdin/stdout, run inside the container.

SEALED_ROLE=editor    run, start_job, check_job, read_file, write_file, look
SEALED_ROLE=reviewer  list_files, read_file, zoom

Every path is inside /job (scratch in /tmp for the editor). Nothing here talks to the PC or the internet.
"""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

JOB = Path('/job')
ROLE = os.environ.get('SEALED_ROLE', 'editor')
OUT = threading.Lock()
MAX_TEXT = 24_000            # characters of text in one answer
MAX_EDGE, MAX_AREA = 2500, 3_600_000   # the model shrinks anything over 2,576 px or 4,784 blocks of 28 x 28 px
MAX_BYTES = 1_400_000        # bytes of one picture


def inside(path: str, write: bool = False) -> Path:
    """A path inside the job folder (the editor may also use /tmp); links are followed before the check."""
    p = Path(path)
    p = (p if p.is_absolute() else JOB / p).resolve()
    roots = [JOB.resolve()] + ([Path('/tmp')] if ROLE == 'editor' else [])
    if not any(p == r or r in p.parents for r in roots):
        raise ValueError(f'{path} is outside the job folder')
    return p


def cut(text: str, limit: int = MAX_TEXT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit // 3] + f'\n... {len(text) - limit} characters left out ...\n' + text[-(limit - limit // 3):]


def meter() -> str:
    """The launcher keeps usage.json current; showing it with each answer saves a separate look."""
    try:
        u = json.loads((JOB / 'usage.json').read_text())
        return (f"\n[used: {u['minutes']:.0f} of {u['minutes_limit']:.0f} min, {u['budget_percent']:.0f}% of the session budget, "
                f"{u['pictures']}/{u['pictures_limit']} pictures, {u['looks']}/{u['looks_limit']} looks]")
    except (OSError, ValueError, KeyError, TypeError):
        return ''


# ---------------------------------------------------------------- commands
def run(command: str, timeout_s: float = 120) -> str:
    timeout_s = max(1, min(float(timeout_s), 600))
    p = subprocess.Popen(['bash', '-c', command], cwd=JOB, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, start_new_session=True)
    late = False
    try:
        out, _ = p.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        late = True
        os.killpg(p.pid, signal.SIGKILL)
        try:
            out, _ = p.communicate(timeout=5)
        except subprocess.TimeoutExpired as e:               # something it started is still holding the output
            out = e.stdout or b''
            p.stdout.close()
    text = cut(out.decode(errors='replace'))
    end = f'stopped after {timeout_s:g} s; use start_job for long work' if late else f'exit {p.returncode}'
    return f'{text}\n[{end}]' + meter()


def start_job(command: str, name: str = 'job') -> str:
    root = JOB / 'jobs'
    root.mkdir(exist_ok=True)
    safe = ''.join(c if c.isalnum() or c in '-_' else '-' for c in name)[:40] or 'job'
    for n in range(1, 10_000):
        folder = root / f'{n:03d}-{safe}'
        if not any(root.glob(f'{n:03d}-*')):
            folder.mkdir()
            break
    (folder / 'command.sh').write_text(command + '\n')
    boot = Path('/tmp/ready').stat().st_mtime
    wrap = f'echo $$ > {folder}/pid; bash {folder}/command.sh > {folder}/log.txt 2>&1; echo $? > {folder}/exit'
    subprocess.Popen(['bash', '-c', wrap], cwd=JOB, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    (folder / 'started.json').write_text(json.dumps(dict(at=time.time(), container=boot)))
    return f'started {folder.name}; check it with check_job' + meter()


def check_job(job: str, wait_s: float = 0) -> str:
    found = [p for p in (JOB / 'jobs').glob(f'{job}*') if p.is_dir()] if job else []
    if len(found) != 1:
        rows = [p.name + (' finished' if (p / 'exit').exists() else ' running or lost') for p in sorted((JOB / 'jobs').glob('*'))]
        return 'no single job by that name. Jobs:\n' + '\n'.join(rows)
    folder, end = found[0], time.time() + max(0, min(float(wait_s), 600))
    while True:
        if (folder / 'exit').exists():
            state = 'finished, exit ' + (folder / 'exit').read_text().strip()
            break
        info = json.loads((folder / 'started.json').read_text())
        pid = (folder / 'pid').read_text().strip() if (folder / 'pid').exists() else ''
        same = abs(info['container'] - Path('/tmp/ready').stat().st_mtime) < 1
        if not same or (pid and not Path(f'/proc/{pid}').exists() and not (folder / 'exit').exists()):
            state = 'lost: the workspace restarted while it ran; start it again'
            break
        if time.time() >= end:
            state = f'still running, {time.time() - info["at"]:.0f} s so far'
            break
        time.sleep(.5)
    log = (folder / 'log.txt').read_text(errors='replace') if (folder / 'log.txt').exists() else ''
    return f'{folder.name}: {state}\n{cut(log, 8000)}' + meter()


# ---------------------------------------------------------------- files
def read_file(path: str, first_line: int = 1, lines: int = 400) -> str:
    p = inside(path)
    data = p.read_bytes()
    if b'\0' in data[:4096]:
        return f'{path} is not text ({len(data)} bytes). Use the picture tool for pictures.'
    rows = data.decode(errors='replace').splitlines()
    first = max(1, int(first_line))
    part = rows[first - 1:first - 1 + max(1, int(lines))]
    return cut('\n'.join(part)) + f'\n[lines {first} to {first + len(part) - 1} of {len(rows)}]'


def write_file(path: str, content: str, append: bool = False) -> str:
    p = inside(path, True)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('a' if append else 'w') as f:
        f.write(content)
    return f'wrote {len(content)} characters to {path}'


def list_files() -> str:
    return '\n'.join(f'{p.relative_to(JOB)}  {p.stat().st_size} bytes' for p in sorted(JOB.rglob('*')) if p.is_file())


# ---------------------------------------------------------------- pictures
def view(path: str, box: list | None = None, scale: float = 0, beside: str = '', grid: bool = False) -> tuple[bytes, str]:
    """One picture as JPEG bytes: the whole photo or a box of it, optionally beside the same box of a second photo."""
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    Image.MAX_IMAGE_PIXELS = None
    names = [path] + ([beside] if beside else [])
    parts, note, first = [], [], None
    for name in names:
        with Image.open(inside(name)) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
            first = first or (w, h)
            fx, fy = w / first[0], h / first[1]                 # a second picture of another size shows the same part of the scene
            x0, y0, x1, y1 = [int(round(float(v) * f)) for v, f in zip(box, (fx, fy, fx, fy))] if box else (0, 0, w, h)
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x1 - x0 < 1 or y1 - y0 < 1:
                raise ValueError(f'the box is outside {name}, which is {w} x {h}')
            part = im.crop((x0, y0, x1, y1)).convert('RGB')
        parts.append(part)
        note.append(f'{name} ({w} x {h})' + ('' if (w, h) == first else ', another size: the same part of the scene, not lined up'))
        where = where if len(parts) > 1 else (x0, y0, x1, y1)
    x0, y0, x1, y1 = where
    room = (MAX_EDGE - 12 * (len(parts) - 1)) / len(parts) if len(parts) > 1 else MAX_EDGE
    bw, bh = parts[0].size
    most = min(room / bw, MAX_EDGE / bh, (MAX_AREA / (bw * bh * len(parts))) ** .5)
    s = min(float(scale), most) if scale and float(scale) > 0 else min(most, 1 if not box else 4)
    size = (max(1, round(bw * s)), max(1, round(bh * s)))
    how = Image.Resampling.LANCZOS if s < 1 else Image.Resampling.BICUBIC
    parts = [p.resize(size, how) for p in parts]
    sheet = Image.new('RGB', (size[0] * len(parts) + 12 * (len(parts) - 1), size[1]), (255, 0, 255))
    for i, p in enumerate(parts):
        if grid:
            d = ImageDraw.Draw(p)
            font = ImageFont.load_default(14)
            step = next(v for v in (5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 5000) if v * s >= 90)
            for X in range((x0 // step + 1) * step, x1, step):
                d.line([((X - x0) * s, 0), ((X - x0) * s, size[1])], fill=(0, 255, 255), width=1)
                d.text(((X - x0) * s + 2, 1), str(X), fill=(255, 255, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
            for Y in range((y0 // step + 1) * step, y1, step):
                d.line([(0, (Y - y0) * s), (size[0], (Y - y0) * s)], fill=(0, 255, 255), width=1)
                d.text((1, (Y - y0) * s + 1), str(Y), fill=(255, 255, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        sheet.paste(p, (i * (size[0] + 12), 0))
    for quality in (93, 88, 82, 75, 65, 50):
        buf = io.BytesIO()
        sheet.save(buf, 'JPEG', quality=quality, subsampling=0 if quality > 80 else 2)
        if buf.tell() <= MAX_BYTES:
            break
    text = f'{" | beside | ".join(note)}: x {x0} to {x1}, y {y0} to {y1}, shown at {s:.3g}x'
    if scale and float(scale) > most:
        text += f' (asked for {float(scale):g}x; use a smaller box for more zoom)'
    return buf.getvalue(), text


BOX = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4,
       'description': 'x0, y0, x1, y1 in full-photo pixels. Leave out for the whole picture.'}
PICTURE = {'path': {'type': 'string', 'description': 'picture file in the job folder'}, 'box': BOX,
           'scale': {'type': 'number', 'description': 'zoom, for example 3 for 3x. The answer is at most about 2,500 pixels on a side.'},
           'beside': {'type': 'string', 'description': 'a second picture shown to the right at the same place and size'},
           'grid': {'type': 'boolean', 'description': 'draw coordinate lines in full-photo pixels'}}
TEXT = {'type': 'string'}


def tool(name: str, about: str, props: dict, need: list[str], call) -> tuple[str, dict]:
    return name, dict(spec=dict(name=name, description=about, inputSchema=dict(type='object', properties=props, required=need,
                                                                                additionalProperties=False)), call=call)


READ = tool('read_file', 'Read a text file in the job folder.', dict(path=TEXT, first_line={'type': 'integer'}, lines={'type': 'integer'}),
            ['path'], read_file)
TOOLS = dict([
    tool('run', 'Run a bash command inside the workspace, starting in the job folder. No network. Waits up to timeout_s (default 120, '
         'at most 600). Python 3.12 with numpy, OpenCV, SciPy, Pillow and the kit on its path; also gimp-console, tesseract, exiftool. '
         '/tmp is fast scratch in memory and is lost on a restart.', dict(command=TEXT, timeout_s={'type': 'number'}), ['command'], run),
    tool('start_job', 'Start a long command in the background and return at once. Its output goes to jobs/<id>/log.txt.',
         dict(command=TEXT, name=TEXT), ['command'], start_job),
    tool('check_job', 'See whether a background job is done and read the end of its output. wait_s waits up to 600 s for it to finish.',
         dict(job=TEXT, wait_s={'type': 'number'}), ['job'], check_job),
    READ,
    tool('write_file', 'Write a text file in the job folder (or add to its end).', dict(path=TEXT, content=TEXT, append={'type': 'boolean'}),
         ['path', 'content'], write_file),
    tool('look', 'Look at a picture: whole, or zoomed into a box, alone or beside a second picture.', PICTURE, ['path'], view),
] if ROLE == 'editor' else [
    tool('list_files', 'List the files in this folder.', {}, [], list_files), READ,
    tool('zoom', 'Look at a picture: whole, or zoomed into a box, alone or beside a second picture.', PICTURE, ['path'], view),
])


def answer(name: str, args: dict) -> dict:
    try:
        got = TOOLS[name]['call'](**args)
        if isinstance(got, tuple):
            return dict(content=[dict(type='image', data=base64.b64encode(got[0]).decode(), mimeType='image/jpeg'), dict(type='text', text=got[1])])
        return dict(content=[dict(type='text', text=got or '(nothing)')])
    except Exception as exc:                     # the session must see every failure as text
        return dict(content=[dict(type='text', text=f'{type(exc).__name__}: {exc}')], isError=True)


def send(message: dict) -> None:
    with OUT:
        sys.stdout.write(json.dumps(message) + '\n')
        sys.stdout.flush()


def handle(m: dict) -> None:
    method, rid = m.get('method'), m.get('id')
    if rid is None:
        return
    if method == 'initialize':
        result = dict(protocolVersion=m['params'].get('protocolVersion', '2025-06-18'), capabilities=dict(tools={}),
                      serverInfo=dict(name='photo', version='1'))
    elif method == 'tools/list':
        result = dict(tools=[t['spec'] for t in TOOLS.values()])
    elif method == 'tools/call':
        name = m['params'].get('name')
        if name not in TOOLS:
            return send(dict(jsonrpc='2.0', id=rid, error=dict(code=-32602, message=f'no tool {name}')))
        result = answer(name, m['params'].get('arguments') or {})
    elif method == 'ping':
        result = {}
    else:
        return send(dict(jsonrpc='2.0', id=rid, error=dict(code=-32601, message=f'no method {method}')))
    send(dict(jsonrpc='2.0', id=rid, result=result))


def main() -> None:
    for line in sys.stdin:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        threading.Thread(target=handle, args=(m,), daemon=True).start()


if __name__ == '__main__':
    main()
