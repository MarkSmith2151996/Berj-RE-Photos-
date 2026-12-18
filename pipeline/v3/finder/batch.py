"""Run the finder over a manifest of photos, a few at a time, with a progress file.

    python -m pipeline.v3.finder.batch --manifest M.json --out DIR [--set practice|heldout]
        [--only NAME ...] [--jobs 3] [--review] [--wrap "run-capped 6G"]

The manifest is a data file (a JSON list); photo names live only there, never in code. Each
entry: ``name``, ``set``, ``original``, ``final`` and ``stages`` (a list of [stage, path] in
pipeline order). Every photo runs in its own child process with the same frozen settings;
``progress.jsonl`` in DIR gets one line when a photo starts and one when it ends.
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def slug(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')


def log(progress: Path, **rec) -> None:
    rec['t'] = time.strftime('%Y-%m-%d %H:%M:%S')
    with progress.open('a') as fh:
        fh.write(json.dumps(rec) + '\n')


def one(entry: dict, out: Path, args, progress: Path) -> dict:
    dest = out / slug(entry['name'])
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-m', 'pipeline.v3.finder', '--original', entry['original'], '--final', entry['final'],
           '--out', str(dest), '--sheet']
    for name, path in entry.get('stages', []):
        cmd += ['--stage', f'{name}={path}']
    if args.cache:
        cmd += ['--cache', str(args.cache)]
    if args.settings:
        cmd += ['--settings', str(args.settings)]
    if args.review:
        cmd += ['--review']
    if args.wrap:
        cmd = shlex.split(args.wrap) + cmd
    log(progress, photo=entry['name'], event='start', out=str(dest))
    t0 = time.time()
    with (dest / 'run.log').open('w') as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
    n = None
    if (dest / 'findings.json').is_file():
        try:
            n = len(json.loads((dest / 'findings.json').read_text())['findings'])
        except Exception:
            n = None
    log(progress, photo=entry['name'], event='end', rc=rc, seconds=round(time.time() - t0, 1), findings=n)
    return dict(name=entry['name'], rc=rc, findings=n)


def main() -> None:
    ap = argparse.ArgumentParser(prog='python -m pipeline.v3.finder.batch')
    ap.add_argument('--manifest', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--set', dest='which')
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--cache', type=Path)
    ap.add_argument('--settings', type=Path)
    ap.add_argument('--review', action='store_true')
    ap.add_argument('--wrap', help='command prefix for each child, e.g. "run-capped 6G"')
    a = ap.parse_args()
    entries = json.loads(a.manifest.read_text())
    if a.which:
        entries = [e for e in entries if e['set'] == a.which]
    if a.only:
        entries = [e for e in entries if e['name'] in a.only]
    a.out.mkdir(parents=True, exist_ok=True)
    progress = a.out / 'progress.jsonl'
    log(progress, event='batch', photos=[e['name'] for e in entries], jobs=min(a.jobs, 3))
    with ThreadPoolExecutor(max_workers=max(1, min(a.jobs, 3))) as ex:
        results = list(ex.map(lambda e: one(e, a.out, a, progress), entries))
    log(progress, event='done', results=results)
    print(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
