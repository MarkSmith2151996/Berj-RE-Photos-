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
    p.add_argument('--effort', choices=('low', 'medium', 'high', 'xhigh'), default='xhigh')
    p.add_argument('--standalone-b', action='store_true', help='fresh daylight plan with raw context and no Pass A')
    a = p.parse_args()
    report = run(a.photo, a.out, daylight=a.daylight, previous=a.previous, finished=a.finished,
                 catalog_root=a.catalog, model=a.model, timeout=a.timeout, standalone_b=a.standalone_b, effort=a.effort)
    print(report['pass'], report['seconds'], dict(Counter(r['outcome'] for r in report['findings'])))


if __name__ == '__main__':
    main()
