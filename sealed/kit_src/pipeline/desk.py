"""The picture desk: ask for a generated picture or for a second pair of eyes on a picture.

The workspace has no network. A request is a folder in the job; a helper outside answers it and counts it against the job's
limits. ``kit/ask`` is the same thing from the command line.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time
import uuid

REQUESTS = Path(os.environ.get('SEALED_REQUESTS', '/job/requests'))


def ask(kind: str, images=(), prompt: str = '', timeout: float = 900, **more) -> dict:
    """Send one request and wait for its receipt. kind: picture, look, overhead or inspect. Never raises for a refusal."""
    folder = REQUESTS / kind / f'{time.strftime("%H%M%S")}-{uuid.uuid4().hex[:6]}'
    folder.mkdir(parents=True)
    names = []
    for i, path in enumerate(images, 1):
        path = Path(path)
        name = f'image-{i}{path.suffix.lower() or ".png"}'
        shutil.copyfile(path, folder / name)
        names.append(name)
    part = folder / 'request.part'
    part.write_text(json.dumps(dict(kind=kind, images=names, prompt=prompt, **more), indent=1))
    part.rename(folder / 'request.json')
    if os.environ.get('DESK_SAYS'):
        print(f'asked: {folder}  (it is counted; if this stops before the answer, use `kit/ask wait {folder}`)', flush=True)
    receipt, end = folder / 'receipt.json', time.monotonic() + timeout
    while time.monotonic() < end:
        if receipt.is_file():
            try:
                got = json.loads(receipt.read_text())
            except ValueError:
                time.sleep(.2)
                continue
            got['folder'] = str(folder)
            for key in ('file', 'answer_file'):
                if got.get(key):
                    got[key] = str(folder / got[key])
            return got
        time.sleep(.5)
    return dict(ok=False, error=f'no answer after {timeout:g} s', folder=str(folder))


def picture(images, prompt: str, dest: Path, timeout: float = 900) -> dict:
    """One generated picture, saved at ``dest``."""
    got = ask('picture', images, prompt, timeout)
    if got.get('ok'):
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(got['file'], dest)
    return got


def look(images, prompt: str, timeout: float = 300, effort: str = 'low') -> tuple[str, dict]:
    """A second model looks at the pictures and answers in text."""
    got = ask('look', images, prompt, timeout, effort=effort)
    return (Path(got['answer_file']).read_text() if got.get('ok') else ''), got


def overhead(*_, **__):
    got = ask('overhead', timeout=60)
    raise RuntimeError(got.get('error') or 'not available for this job')
