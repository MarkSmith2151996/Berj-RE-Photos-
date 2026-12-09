"""Upload review files to the private review repository through ``gh api`` (never the public repo).

    python -m pipeline.v3.front.publish --root /private/run --prefix TASK-ID file1.png sub/file2.jpg

Files over the part size are split into ``name.partNN`` (rejoin with ``cat name.part* > name``).
An unchanged file is skipped by comparing git blob hashes; copies of the same file left from
an earlier upload in the other form (whole or in parts) are removed so a rejoin is never
mixed. A manifest with links and the last commit is written to ``<root>/private_upload.json``.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import quote

REPO = 'MarkSmith2151996/ourlian-review'
PART = 18 * 1024 * 1024  # larger blobs have been refused by the contents API
SAFE = re.compile(r'^[A-Za-z0-9._\- /]+$')


def blob_sha(data: bytes) -> str:
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def gh(*args: str, payload: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(['gh', 'api', *args, *(['--input', '-'] if payload is not None else [])],
                          input=json.dumps(payload) if payload is not None else None, capture_output=True, text=True)


def endpoint(path: str) -> str:
    return f'repos/{REPO}/contents/{quote(path)}'


def listing(folder: str) -> dict[str, str]:
    """name -> blob sha for the files already in one repository folder."""
    found = gh(endpoint(folder))
    if found.returncode:
        return {}
    try:
        rows = json.loads(found.stdout)
    except ValueError:
        return {}
    if not isinstance(rows, list):
        return {}
    return {row['name']: row['sha'] for row in rows if isinstance(row, dict) and row.get('type') == 'file'}


def put(path: str, data: bytes, message: str, existing: str | None) -> dict:
    if existing == blob_sha(data):
        return dict(path=path, status='unchanged', bytes=len(data))
    payload = dict(message=message, content=base64.b64encode(data).decode())
    if existing:
        payload['sha'] = existing
    sent = gh('-X', 'PUT', endpoint(path), payload=payload)
    if sent.returncode:
        return dict(path=path, status='failed', bytes=len(data), error=sent.stderr.strip()[-300:])
    return dict(path=path, status='uploaded', bytes=len(data), commit=json.loads(sent.stdout).get('commit', {}).get('sha'))


def publish(root: Path, prefix: str, files: list[str]) -> dict:
    if not SAFE.match(prefix) or '..' in prefix or any(not SAFE.match(f) or '..' in f or f.startswith('/') for f in files):
        raise SystemExit('prefix and file names may hold letters, digits, dot, dash, underscore, space and /')
    view = json.loads(subprocess.check_output(['gh', 'repo', 'view', REPO, '--json', 'isPrivate,defaultBranchRef']))
    if not view['isPrivate']:
        raise SystemExit(f'{REPO} is not private; nothing uploaded')
    branch = view['defaultBranchRef']['name']
    rows = []
    for name in files:
        data = (root / name).read_bytes()
        target = f'{prefix}/{name}'.replace('\\', '/')
        folder, leaf = target.rsplit('/', 1)
        present = listing(folder)
        parts = [data] if len(data) <= PART else [data[i:i + PART] for i in range(0, len(data), PART)]
        names = [leaf] if len(parts) == 1 else [f'{leaf}.part{i:02d}' for i in range(len(parts))]
        for index, (part_name, chunk) in enumerate(zip(names, parts)):
            path = f'{folder}/{part_name}'
            row = put(path, chunk, f'{prefix}: {name}' + ('' if len(parts) == 1 else f' part {index + 1}/{len(parts)}'),
                      present.get(part_name))
            row.update(source=name, sha256=hashlib.sha256(data).hexdigest(), parts=len(parts),
                       url=f'https://github.com/{REPO}/blob/{branch}/{quote(path)}')
            rows.append(row)
            print(row['status'], path, flush=True)
            if row['status'] == 'failed':      # a file with a missing part is worse than no file
                break
        else:
            pattern = re.compile(re.escape(leaf) + r'(\.part\d\d)?$')
            for old, sha in present.items():   # the same file in its other form, or surplus parts
                if pattern.match(old) and old not in names:
                    gone = gh('-X', 'DELETE', endpoint(f'{folder}/{old}'),
                              payload=dict(message=f'{prefix}: remove superseded {old}', sha=sha))
                    print('removed' if gone.returncode == 0 else 'remove failed', f'{folder}/{old}', flush=True)
    head = gh(f'repos/{REPO}/commits/{branch}', '--jq', '.sha')
    out = root / 'private_upload.json'
    sources = {r['source'] for r in rows}
    prior = [r for r in json.loads(out.read_text()).get('files', []) if r.get('source') not in sources] if out.exists() else []
    manifest = dict(repository=REPO, branch=branch, prefix=prefix, head_commit=head.stdout.strip() or None,
                    files=prior + rows, failed=[r['path'] for r in prior + rows if r['status'] == 'failed'])
    out.write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--prefix', required=True)
    p.add_argument('files', nargs='+')
    a = p.parse_args()
    result = publish(a.root.resolve(), a.prefix, a.files)
    print(json.dumps(dict(head_commit=result['head_commit'], files=len(result['files']), failed=result['failed'])))
    raise SystemExit(1 if result['failed'] else 0)
