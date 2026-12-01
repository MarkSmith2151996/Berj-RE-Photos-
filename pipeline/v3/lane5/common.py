"""Paths, validated frame I/O and crash-safe receipts."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

V3 = Path(__file__).resolve().parents[1]
ROOT = V3.parents[1]
CFG = yaml.safe_load((V3/'config.yaml').read_text())
X = Path(CFG['exchange'])
V1 = ROOT/'review/RE-002/V1.png'
ORIGINAL = ROOT/'input/fraser/original.jpg'
REF = ORIGINAL.with_name('berj_edit.jpg')


def load(p):
    return json.loads(p.read_text())


def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(p)


def digest(p):
    with p.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def image(p, mask=False):
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if a is None or a.dtype != np.uint8 or list(a.shape[1::-1]) != CFG['frame']:
        raise ValueError(f'Invalid frame: {p}')
    if mask:
        if a.ndim != 2 or np.any((a != 0) & (a != 255)):
            raise ValueError(f'Not a binary mask: {p}')
    elif a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f'Not RGB8: {p}')
    return a


def png(p, a):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(p), a, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise IOError(str(p))


def reserve(run, kind, key):
    """Reserve before external I/O. An interrupted call can never be replayed."""
    p = run/'calls.json'
    ledger = load(p) if p.exists() else []
    if any(r['key'] == key for r in ledger) or sum(r['kind'] == kind for r in ledger) >= CFG['budget'][kind]:
        return False
    save(p, ledger + [dict(kind=kind, key=key)])
    return True
