"""Shared plumbing for the front-half runner: run folder, scale, receipts and call budget.

Nothing here is a method. Every image the runner writes goes under the private
``--out`` folder; the repository is public and must never receive client pixels.
"""
from __future__ import annotations

import atexit
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import cv2 as cv
import numpy as np

REPO = Path(__file__).resolve().parents[3]
REFERENCE_WIDTH = 5280  # the width every existing pixel preset was tuned on
SKY_REFERENCE = REPO / 'input/fraser/berj_edit.jpg'
STAGES = ('photo', 'daylight', 'detect', 'outline', 'masks', 'clear', 'spotfix', 'condition', 'inspect', 'handoff')
FOLDERS = dict(photo='00-photo', daylight='01-daylight', detect='03-masks', outline='02-outline',
               masks='03-masks', clear='04-clear', spotfix='04-spotfix', condition='05-condition', inspect='06-inspect',
               handoff='07-handoff')
LIMITS = dict(generation=24, vision=60)


class StageError(RuntimeError):
    """A stage could not produce its output; the message names the blocking receipt."""


def sha(path: Path) -> str:
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path: Path):
    return json.loads(Path(path).read_text())


def dump(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def image(path: Path, flags: int = cv.IMREAD_COLOR) -> np.ndarray:
    pixels = cv.imread(str(path), flags)
    if pixels is None:
        raise FileNotFoundError(path)
    return pixels


def write(path: Path, pixels: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(path), pixels, [cv.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(path)


def mask(path: Path) -> np.ndarray:
    return image(path, cv.IMREAD_GRAYSCALE) > 0


def write_mask(path: Path, value: np.ndarray) -> None:
    write(path, value.astype(np.uint8) * 255)


def mask_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(value.astype(bool)).tobytes() + str(value.shape).encode()).hexdigest()


def px(n: float, s: float, minimum: int = 1) -> int:
    """A pixel preset tuned at 5280 wide, carried to this photo's width."""
    return max(minimum, round(n * s))


def inside_repo(path: Path) -> bool:
    try:
        Path(path).resolve().relative_to(REPO)
        return True
    except ValueError:
        return False


@dataclass
class Run:
    """One photo's private run folder plus the knobs every stage shares."""
    photo: Path
    out: Path
    relative: bool = True          # False replays the 5280-tuned pixel presets unchanged
    limits: dict = field(default_factory=lambda: dict(LIMITS))
    reuse: dict = field(default_factory=dict)  # existing generations to replay instead of calling GPT
    options: dict = field(default_factory=dict)

    def __post_init__(self):
        self.photo, self.out = Path(self.photo).resolve(), Path(self.out).resolve()
        if inside_repo(self.out):
            raise SystemExit('--out must be outside the repository: the repo is public and commits what tasks touch')
        self.out.mkdir(parents=True, exist_ok=True)

    def flag(self, name: str) -> bool:
        """A switch given as --option name=1; 0, false, no and off mean off."""
        return str(self.options.get(name, '')).strip().lower() not in ('', '0', 'false', 'no', 'off')

    def dir(self, stage: str) -> Path:
        path = self.out / FOLDERS.get(stage, stage)
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ---- frame -------------------------------------------------------------
    @property
    def source(self) -> Path:
        return self.dir('photo') / 'source.png'

    @property
    def base(self) -> Path:
        return self.dir('daylight') / 'daylight.png'

    @property
    def shape(self) -> tuple[int, int]:
        info = load(self.dir('photo') / 'photo.json')
        return info['height'], info['width']

    @property
    def width_scale(self) -> float:
        return self.shape[1] / REFERENCE_WIDTH

    @property
    def s(self) -> float:
        """Scale applied to 5280-tuned pixel presets (1.0 when --legacy-thresholds)."""
        return self.width_scale if self.relative else 1.0

    # ---- progress ----------------------------------------------------------
    def state(self) -> dict:
        path = self.out / 'state.json'
        return load(path) if path.exists() else {}

    def done(self, stage: str) -> bool:
        return self.state().get(stage, {}).get('status') == 'done'

    def mark(self, stage: str, status: str, **info) -> None:
        state = self.state()
        state[stage] = dict(status=status, at=time.strftime('%Y-%m-%dT%H:%M:%S'), **info)
        dump(self.out / 'state.json', state)
        self.log(f'{stage}: {status} {json.dumps(info, default=str)[:400]}')

    def log(self, text: str) -> None:
        line = f'{time.strftime("%H:%M:%S")} {text}'
        with (self.out / 'progress.log').open('a') as stream:
            stream.write(line + '\n')
        print(line, flush=True)

    # ---- budget ------------------------------------------------------------
    def spent(self) -> dict:
        return count_calls(self.out)

    def left(self, kind: str) -> int:
        return max(0, self.limits[kind] - self.spent()[kind])


def _receipts(root: Path):
    """(kind, path, identity) for every ChatGPT-login session the existing tools left a receipt for."""
    def read(path):
        try:
            return load(path)
        except (ValueError, OSError):       # a receipt cut short by a killed session still counts
            return {}

    for path in root.rglob('*.receipt.json'):          # pipeline.codex_images.call
        record = read(path)
        # One launched session each. A generation writes an image file; a vision answer writes text.
        output = str(record.get('output', '')).lower()
        kind = 'generation' if record.get('tool_calls') or output.endswith(('.png', '.jpg', '.jpeg', '.webp')) or not record else 'vision'
        yield kind, path, record.get('session_id') or record.get('request_sha256')
    for path in root.rglob('request.json'):             # cleanslate.concrete.generate attempts
        if (path.parent / 'cli.json').exists():
            yield 'generation', path, read(path.parent / 'cli.json').get('session')
        elif 'referenced_image_paths' in (record := read(path)) and 'input_sha256' in record:
            yield 'generation', path, None           # interrupted after the generation was reserved
    for path in root.rglob('receipt.json'):             # outline.vision.ask / judge.codex
        record = read(path)
        if (path.parent / 'request.json').exists() or record.get('exit') == -2:
            continue
        kind = 'generation' if (path.parent / 'repaint-audit.json').exists() else 'vision'
        yield kind, path, record.get('session') or record.get('request')
    for path in root.rglob('cli.json'):                 # cleanslate.whole_lot.codex vision batches
        if not (path.parent / 'request.json').exists():
            yield 'vision', path, read(path).get('session')


def count_calls(root: Path) -> dict:
    """Count launched ChatGPT-login sessions from the receipts each existing tool already writes.

    A tool that relaunches a session overwrites its receipt, so every receipt seen is also
    remembered in ``calls.jsonl`` (append-only) by path and session: a relaunch counts again.
    A session killed before it wrote any receipt cannot be seen from here.
    """
    root = Path(root)
    ledger = root / 'calls.jsonl'
    seen = {}
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            seen[(row['path'], row['id'])] = row['kind']
    fresh = []
    for kind, path, identity in _receipts(root):
        key = (str(path.relative_to(root)), str(identity if identity is not None else path.stat().st_mtime_ns))
        if key not in seen:
            seen[key] = kind
            fresh.append(dict(path=key[0], id=key[1], kind=kind))
    if fresh:
        with ledger.open('a') as stream:
            stream.writelines(json.dumps(row) + '\n' for row in fresh)
    result = dict(generation=0, vision=0, by_stage={})
    for (path, _), kind in seen.items():
        result[kind] += 1
        bucket = result['by_stage'].setdefault(Path(path).parts[0], dict(generation=0, vision=0))
        bucket[kind] += 1
    return result


def ml_python() -> str:
    """Interpreter for the outline stage, which needs OpenCV's cv2.ml RTrees.

    The repo venv carries OpenCV 5.x without cv2.ml; ``FRONT_ML_PYTHON`` or the
    gitignored ``.deps/cv4`` venv (opencv-python-headless 4.13) supplies it.
    """
    candidates = [os.environ.get('FRONT_ML_PYTHON'), sys.executable, str(REPO / '.deps/cv4/bin/python')]
    for candidate in filter(None, candidates):
        probe = subprocess.run([candidate, '-c', 'import cv2,scipy,PIL;assert hasattr(cv2,"ml")'],
                               capture_output=True)
        if probe.returncode == 0:
            return candidate
    raise StageError('No interpreter with cv2.ml (RTrees): set FRONT_ML_PYTHON or create .deps/cv4 '
                     '(python3 -m venv .deps/cv4 && .deps/cv4/bin/pip install "opencv-python-headless==4.13.*" numpy scipy Pillow)')


@lru_cache(maxsize=1)
def session_dir() -> Path:
    """A private, empty git repository for image-tool sessions to start in.

    ``pipeline.codex_images.call`` starts its session in the current directory: the session may
    write there, and it reads the Codex project settings of the folders above it. So it starts
    neither in this repository (client images must never land in it) nor under the run folder
    (whose parent folders can carry Codex settings of their own, such as another default model).
    """
    path = Path(tempfile.mkdtemp(prefix='front-session-'))
    subprocess.run(['git', 'init', '-q', str(path)], check=True)
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


def capped(command: list[str], log: Path, memory: str = '6G', timeout: int | None = None, cwd: Path | None = None) -> int:
    """Run a heavy step as a bounded subprocess with its own log file.

    ``cwd`` is where the step's image-tool sessions start (see ``session_dir``); the repository
    is importable through PYTHONPATH wherever the step runs.
    """
    wrapper = shutil.which('run-capped')
    full = ([wrapper, memory] if wrapper else []) + command
    env = dict(os.environ, PYTHONPATH=str(REPO))
    with Path(log).open('ab') as stream:
        stream.write((' '.join(full) + '\n').encode())
        stream.flush()
        return subprocess.run(full, cwd=cwd or REPO, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout).returncode
