"""Run one scene-judge pass (A = raw, B = daylight, C = finished)."""
import argparse
from collections import Counter
from pathlib import Path

from . import CATALOG, MODEL, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('photo', 'out', 'daylight', 'previous', 'finished'):
        p.add_argument(f'--{name}', type=Path, required=name in ('photo', 'out'))
    p.add_argument('--catalog', type=Path, default=CATALOG)
    p.add_argument('--model', default=MODEL)
    p.add_argument('--timeout', type=int, default=900)
    a = p.parse_args()
    report = run(a.photo, a.out, daylight=a.daylight, previous=a.previous, finished=a.finished,
                 catalog_root=a.catalog, model=a.model, timeout=a.timeout)
    print(report['pass'], report['seconds'], dict(Counter(r['outcome'] for r in report['findings'])))


if __name__ == '__main__':
    main()
