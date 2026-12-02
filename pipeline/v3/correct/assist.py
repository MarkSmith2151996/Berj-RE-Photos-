"""ChatGPT-login Codex assistance; native outputs are never resized to fit."""
import json
import os
import re
import subprocess
from pathlib import Path

from ...codex_images import call


def logged_in():
    env = {k: v for k, v in os.environ.items() if k != 'OPENAI_API_KEY'}
    try:
        p = subprocess.run(['codex', 'login', 'status'], env=env, capture_output=True, text=True, timeout=15)
        return p.returncode == 0 and 'Logged in using ChatGPT' in p.stdout + p.stderr
    except (OSError, subprocess.TimeoutExpired):
        return False


def vision(first: Path, second: Path, dest: Path):
    prompt = ('Inspect these two unordered, unlabeled aligned photos visually. Do not use tools. '
              'Report JSON only with keys first and second, each a list of brief observations: '
              'broken or offset parking stripes/wires/curbs, abrupt seams, smooth texture, '
              'dark/chromatic remnants, damaged vehicles or fixtures. Note natural shadows separately.')
    try:
        receipt = call([first, second], prompt, dest, vision=True, timeout=50)
        if not receipt['accepted']:
            return dict(blocked=receipt['error'] or f"Codex exit {receipt['exit_code']}")
        data = json.loads(re.sub(r'^```(?:json)?\s*|\s*```$', '', dest.read_text().strip()))
        if set(data) != {'first', 'second'} or not all(isinstance(v, list) for v in data.values()):
            raise ValueError('incorrect vision response schema')
        return dict(observations=data)
    except (OSError, ValueError) as exc:
        return dict(blocked=str(exc))


def generate(crop: Path, dest: Path, note: str):
    prompt = ('Retouch the single input photo at its exact native dimensions and framing. '
              'Do not zoom, crop, rotate, move, grade, or resize any part. '
              f'Change only this local defect: {note}. Match native asphalt texture, curb and wires; preserve all visible paint.')
    try:
        return call([crop], prompt, dest, timeout=150)
    except (OSError, ValueError) as exc:
        return dict(accepted=False, error=str(exc))
