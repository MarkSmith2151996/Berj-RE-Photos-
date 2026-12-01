"""Verify hashes, check file set and read-only modes against the frozen lock."""
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from .common import record, run
else:
    from common import record, run


def verify_lock(lock_path: Path, out_dir: Path, *, directory: Path | None = None) -> dict:
    directory = directory or Path(__file__).resolve().parent
    if out_dir.resolve().is_relative_to(directory.resolve()):
        raise ValueError('verification metrics must be outside the locked directory')
    lock = json.loads(lock_path.read_text())
    if lock['schema_version'] != 1 or lock['algorithm'] != 'sha256' or not lock['files']:
        raise ValueError('unsupported or empty lock')
    expected = lock['files']
    actual, symlinks, writable = {}, [], []
    for path in [directory, *directory.rglob('*')]:
        name = path.relative_to(directory).as_posix()
        if path.is_symlink():
            symlinks.append(name)
        else:
            if path.stat().st_mode & 0o222:
                writable.append(name)
            if path.is_file():
                with path.open('rb') as stream:
                    actual[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    missing = sorted(expected.keys()-actual.keys())
    added = sorted(actual.keys()-expected.keys())
    modified = sorted(k for k in actual.keys() & expected.keys() if actual[k] != expected[k])
    metrics = {'missing': missing, 'unexpected': added, 'modified': modified, 'symlinks': sorted(symlinks),
               'writable': sorted(writable), 'file_count': len(actual)}
    return record('verify_lock', out_dir, not any((missing, added, modified, symlinks, writable)), metrics,
                  frame=None, thresholds={'unexpected_changes_max': 0, 'writable_paths_max': 0})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('lock', type=Path)
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    return run('verify_lock', a.out_dir, lambda: verify_lock(a.lock, a.out_dir), frame=None)


if __name__ == '__main__':
    raise SystemExit(main())
