"""python -m pipeline.v3.lines.v22method --photo P --out DIR [options]

One command: capture the overhead (county first, managed-Chrome Google backup, pixels in a temp
folder that is deleted afterwards unless --overhead is given), run the v22 method as Codex agent
sessions (trace + up to 5 inspect/render/compare/correct rounds, best kept), and write
trace.json (for `lines loop --trace`), trace_v22method.json (with each handicap group's shared
grid) and top-down overlay pictures into --out (private, outside the repository).
"""
import argparse
import json
import shutil
import signal
import sys
import tempfile
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m pipeline.v3.lines.v22method', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--photo', type=Path, required=True, help='the drone photo (EXIF/XMP camera prior, GPS)')
    p.add_argument('--out', type=Path, required=True, help='private output folder outside the repository')
    p.add_argument('--lot', type=Path, help='lot mask in photo pixels (built automatically when omitted)')
    p.add_argument('--cars', type=Path, help='vehicle mask in photo pixels (built automatically when omitted)')
    p.add_argument('--daylight', type=Path, help='same-frame working image for the photo cards')
    p.add_argument('--overhead', type=Path, help='reuse a captured overhead folder (overhead.png/json); kept afterwards')
    p.add_argument('--work', type=Path, help='session folder to use and keep (default: a temp folder, deleted)')
    p.add_argument('--county-directory', default=None)
    p.add_argument('--center', nargs=2, type=float, metavar=('LAT', 'LON'))
    p.add_argument('--rounds', type=int, default=5, help='trace + correction rounds, at most 5')
    p.add_argument('--feedback-cmd', help="optional external scorer run on each round's trace ({trace} is replaced); "
                   'only the numbers in its JSON output reach the next round')
    p.add_argument('--effort', default='high', choices=('low', 'medium', 'high'))
    p.add_argument('--review-pictures', type=Path, help='private folder for top-down pictures OVER the overhead '
                   '(aerial pixels: never a shared or delivery folder); --out only gets vector pictures')
    p.add_argument('--handicap-google', action='store_true', help='also capture Google satellite around each handicap '
                   'group (managed Chrome at LINES_CHROME_CDP; pixels stay in the temp session folder) and let the '
                   'handicap step rate it against the overhead and the drone photo')
    a = p.parse_args(argv)
    from .session import REPO, run
    from .capture import load_site, capture
    out = a.out.resolve()
    for name, path in (('--out', out), ('--overhead', a.overhead), ('--work', a.work), ('--review-pictures', a.review_pictures)):
        if path is not None and Path(path).resolve().is_relative_to(REPO):
            p.error(f'{name} must be outside the repository')
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    def log(msg):
        print(msg, flush=True); lines.append(str(msg)); (out / 'v22method.log').write_text('\n'.join(lines) + '\n')
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    site = load_site(a.photo, out / 'site', a.lot, a.cars, a.daylight)
    if a.center:
        site.cam['lat'], site.cam['lon'] = a.center
    log(f'camera prior: {site.cam}')
    own_over = a.overhead is None
    over = Path(tempfile.mkdtemp(prefix='v22m-over-')) if own_over else a.overhead.resolve()
    own_work = a.work is None
    work = Path(tempfile.mkdtemp(prefix='v22m-work-')) if own_work else a.work.resolve()
    try:
        if not (over / 'overhead.png').exists():
            meta = capture(site, over, a.county_directory)
            log(f"overhead: {meta['source']} {meta['size']} px at {meta['pixel_ft']:.3f} ft/px; errors {meta['errors']}")
        else:
            meta = json.loads((over / 'overhead.json').read_text())
            log(f"overhead reused: {meta.get('source')} {meta.get('size')} px at {meta['pixel_ft']:.3f} ft/px")
        cdp = None
        if a.handicap_google:
            import os
            cdp = os.environ.get('LINES_CHROME_CDP')
            if not cdp:
                p.error('--handicap-google needs a managed Chrome endpoint in LINES_CHROME_CDP')
        trace, full, history = run(site, over, work, out, rounds=max(1, min(5, a.rounds)), feedback_cmd=a.feedback_cmd,
                                   log=log, effort=a.effort, review_dir=a.review_pictures, google_cdp=cdp)
        log(f"done: best round {full['best_round']} of {len(history)}; trace.json in {out}")
    finally:
        if own_over:
            shutil.rmtree(over, ignore_errors=True)
        if own_work:
            shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
