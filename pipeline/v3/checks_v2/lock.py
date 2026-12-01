"""Verify v2 with v1's unmodified file-set, read-only and SHA-256 verifier."""
import argparse
import hashlib
import json
from pathlib import Path

from pipeline.v3.checks.verify_lock import verify_lock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('round2',type=Path)
    p.add_argument('--freeze',action='store_true',help='one-time freeze after calibration')
    args = p.parse_args()
    directory = Path(__file__).resolve().parent
    lock = args.round2/'checks_v2.lock.json'
    if args.freeze:
        if lock.exists():
            raise FileExistsError(lock)
        if json.loads((directory/'limits.json').read_text()) != json.loads((args.round2/'checks_v2/calibration.json').read_text())['limits']:
            raise ValueError('local limits differ from calibration')
        paths = sorted(directory.iterdir())
        if {p.name for p in paths} != {'lock.py','limits.json','leftover.py','calibrate.py'} or any(p.is_symlink() or not p.is_file() for p in paths):
            raise ValueError('unexpected files before freeze; run all modules with -B')
        files = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        with lock.open('x') as f:
            json.dump(dict(schema_version=1,algorithm='sha256',files=files),f,indent=2)
            f.write('\n')
        for path in [*paths,directory]:
            path.chmod(path.stat().st_mode & ~0o222)
    result = verify_lock(lock,args.round2/'checks_v2/verification',directory=directory)
    print(result)
    return 0 if result['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
