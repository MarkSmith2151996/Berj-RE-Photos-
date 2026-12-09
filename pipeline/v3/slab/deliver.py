"""Private review copy: put a folder into a private GitHub repository through `gh api`.

    python -m pipeline.v3.slab.deliver --folder <staging folder> --repo <owner/name> --prefix <task id>

Every file under the folder is written to `<prefix>/<relative path>` with the contents API. A file larger than
5 MiB is sent as `<name>.partNN` pieces of 5,242,880 bytes (join them in order to get the file back). A file whose
remote copy already has the same bytes is left alone, so the command can be run again after a change or a failure.
The repository must be private; the command refuses otherwise. A receipt with every path, size and SHA-256 is
written next to the folder.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import time
from pathlib import Path
from urllib.parse import quote

PART = 5_242_880


def blob_sha(data: bytes) -> str:
    """The id git gives these bytes; equal ids mean the remote file is already the same."""
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def put(repo: str, path: str, data: bytes, message: str) -> tuple[str, str | None]:
    endpoint = f'repos/{repo}/contents/{quote(path)}'
    old = subprocess.run(['gh', 'api', endpoint, '--jq', '.sha'], capture_output=True, text=True)
    sha = old.stdout.strip() if old.returncode == 0 else None
    if sha == blob_sha(data):
        return 'unchanged', None
    payload = dict(message=message, content=base64.b64encode(data).decode())
    if sha:
        payload['sha'] = sha
    error = ''
    for attempt in range(4):
        done = subprocess.run(['gh', 'api', '-X', 'PUT', endpoint, '--input', '-'], input=json.dumps(payload),
                              text=True, capture_output=True)
        if done.returncode == 0:
            return ('updated' if sha else 'created'), json.loads(done.stdout)['commit']['sha']
        error = done.stderr[-300:]
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f'{path}: {error}')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--folder', type=Path, required=True)
    p.add_argument('--repo', required=True)
    p.add_argument('--prefix', required=True)
    p.add_argument('--receipt', type=Path)
    a = p.parse_args()
    status = json.loads(subprocess.check_output(['gh', 'repo', 'view', a.repo, '--json', 'isPrivate,defaultBranchRef']))
    if not status['isPrivate']:
        raise SystemExit(f'{a.repo} is not private: nothing sent')
    branch = status['defaultBranchRef']['name']
    receipt_path = a.receipt or a.folder.parent / 'private_delivery.json'
    receipt = dict(repo=a.repo, branch=branch, prefix=a.prefix, files={})
    last = None
    files = sorted(f for f in a.folder.rglob('*') if f.is_file())
    for i, f in enumerate(files, 1):
        rel = f.relative_to(a.folder).as_posix()
        data = f.read_bytes()
        pieces = [(rel, data)] if len(data) <= PART else \
            [(f'{rel}.part{n:02d}', data[o:o + PART]) for n, o in enumerate(range(0, len(data), PART))]
        states = []
        for name, chunk in pieces:
            state, commit = put(a.repo, f'{a.prefix}/{name}', chunk, f'{a.prefix} private review: {name}')
            states.append(state)
            last = commit or last
        receipt['files'][rel] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), parts=len(pieces),
                                     state=sorted(set(states)))
        receipt_path.write_text(json.dumps(receipt, indent=1))
        print(f'[{i}/{len(files)}] {rel}: {",".join(sorted(set(states)))}', flush=True)
    head = subprocess.run(['gh', 'api', f'repos/{a.repo}/commits/{branch}', '--jq', '.sha'], capture_output=True, text=True)
    receipt.update(last_commit_made=last, head_commit=head.stdout.strip() or None,
                   url=f'https://github.com/{a.repo}/tree/{branch}/{a.prefix}')
    receipt_path.write_text(json.dumps(receipt, indent=1))
    print(json.dumps({k: v for k, v in receipt.items() if k != 'files'}))


if __name__ == '__main__':
    main()
