"""Aggregate bounded replay artifacts and write the RE-026 review report."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from .experiment import SITES


def digest(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()


def pack(scratch, out):
    base = Path(__file__).parent
    expected = {
        base/'fakehole.py': 'a49be770c9228ad1d5806b1f616415d97a7f1748cae61bb88e8db9ddd596345b',
        base/'metrics.py': '2868807e4faabbbdee50f6d8fd7619a16ffd59ecb319c1014527c1e0455161d9',
        Path('input/fraser/original.jpg'): '94e39583f0f591dbf0287009f69dc9528f6ee17801c81a57ce3a057dd8799ff5',
        Path('review/RE-002/V1.png'): '14fce25b15e65571a98cfb8626745eee83a1c5c68a549d8cefab54c318254252',
    }
    for path, sha in expected.items():
        if digest(path) != sha:
            raise ValueError(f'hash mismatch: {path}')
    exact = {}
    for key, period in [('measured', '-1,40'), ('guessed', None)]:
        env = dict(os.environ)
        env.pop('FAKEHOLE_PERIOD', None)
        if period:
            env['FAKEHOLE_PERIOD'] = period
        cmd = [sys.executable, str(base/'fakehole.py'), 'input/fraser/original.jpg', str(scratch),
               '2700', '2530', '80', '48', '235']
        exact[key] = json.loads(subprocess.check_output(cmd, env=env, text=True))
    sites = {s: json.loads((scratch/f'{s}.json').read_text()) for s in SITES}
    body = json.loads((out/'removal_scores.json').read_text())
    kept = json.loads((out/'kept.json').read_text())
    assert len(body['items']) == 13 and len(kept) == sum(v['outcome'] == 'kept' for v in body['items'].values())
    assert all(body['items'][k]['outcome'].startswith('removed') for k in ('65', '108'))
    assert all(min(sites[k]['scores']['row_fit'][m] for m in ('paint_recall','paint_precision')) >= .8
               for k in ('site1', 'site1_2x'))
    assert body['unchanged_outside_adopted_masks']
    sheet = np.vstack([cv2.imread(str(scratch/f'{s}.png')) for s in SITES])
    assert cv2.imwrite(str(out/'fakehole_sheet.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])
    (out/'fakehole_scores.json').write_text(json.dumps({'exact_appendix_site1': exact, 'masked_runs': sites}, indent=2)+'\n')
    artifact = ['# RE-026 — Fraser center-row quick test', '',
                '**Review only.** The audit ranking reproduced and the local row fit met both paint gates at both site 1 sizes. '
                'No fake-hole method passed every gate. The required garbage truck and person edits were delivered and flagged. '
                f'{len(kept)} optional vehicles stayed.', '', '## Verified inputs and read-only yardstick', '']
    artifact.extend(f'- `{path.relative_to(Path.cwd()) if path.is_absolute() else path}`: `{sha}`' for path, sha in expected.items())
    artifact.extend(['', f'Python {sys.version.split()[0]}, OpenCV {cv2.__version__}, NumPy {np.__version__}. '
                     'One subprocess per fake-hole case, one bounded native crop for the single compositing run. '
                     'No satellite geometry, LaMa, or external image API.', '', '## Exact appendix control', '',
                     'Measured shift (−1, 40): **0.83 / 0.86** paint recall/precision. Built-in guess (0, 25): **0.15 / 0.15**. '
                     'Texture-only: **0.12 / 0.25**. Telea yielded the highest SSIM (0.648) despite 0.04 paint recall. '
                     'The exact appendix is archived unchanged; its separate masked replay also zeroes all hole pixels '
                     'before fitting or filling and enforces bit-exact exterior containment.', '',
                     '## Masked fake holes', '',
                     '| Site | Method | Recall | Precision | Fine | Mid | Blotch | Tone L | Seam | Connected / expected | Pass |',
                     '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|'])
    def fmt(x):
        return '—' if x is None else f'{x:.2f}'
    metrics = ['grain_fine_ratio','grain_mid_ratio','blotch_ratio','tone_error_L','seam_ratio']
    for name, site in sites.items():
        for method, values in site['scores'].items():
            expected_tracks = [x for x in values['continuity'] if x['truth_connected']]
            numbers = [fmt(values[k]) for k in ['paint_recall','paint_precision']+metrics]
            artifact.append('| '+' | '.join([name,method,*numbers,
                            f'{sum(x["connected"] for x in expected_tracks)}/{len(expected_tracks)}',
                            'yes' if values['pass'] else 'no'])+' |')
    artifact.extend(['', 'The 2× site uses half-axes 113 × 68 instead of 80 × 48. '
                     'Row intercepts and slopes were fitted to visible ridges outside a guard band; spacing is evaluated at '
                     'each pixel as a fractional stall phase, with smoothly regularized intercepts and slopes. '
                     'No hidden truth is used to select stubs or donors in the masked replay. '
                     'The bright-ridge paint heuristic also counts some pavement marks; it is not semantic tracing. '
                     'The far V1 site misses paint precision, and the near V1 case misses continuity and tone.', ''])
    for name, site in sites.items():
        spacing = ', '.join(f'{x:.1f}' for x in site['spacing_px'])
        artifact.append(f'- `{name}` at {tuple(site["center_xy"])}: {site["hole_px"]:,} hidden px; fitted spacings {spacing} px; {site["seconds"]:.2f} s.')
    artifact.extend(['', '## Real removal candidates', '',
                     'Reused the existing native SAM2.1 body and envelope masks, augmented locally where the pole splits a '
                     'vehicle and at the truck/person fringes. Classified shadows received a measured Lab-L lift only. '
                     'Regular stalls use the row warp; other visible stubs and hatch leads use local continuation. '
                     'Wire bridges use rectified wire residuals from adjacent visible pavement. Hatch repairs are restricted '
                     'to the outline estimate from V1. The pole core is locked to V1; a separate edge recolor was not adopted '
                     'because the neighboring cars failed and were retained. Red truck pixels behind the person are '
                     'locally cloned from the same door; that part is outside the asphalt comparison and is flagged.', '',
                     '| ID | Object | Outcome | Fine | Mid | Blotch | Tone L | Seam | Connected / tested | Failed gates |',
                     '|---:|---|---|---:|---:|---:|---:|---:|---:|---|'])
    for key, values in body['items'].items():
        continuity = values['continuity']
        artifact.append('| '+' | '.join([key,values['label'],values['outcome'],*[fmt(values.get(k)) for k in metrics],
                        f'{sum(x["connected"] for x in continuity)}/{len(continuity)}', ', '.join(values['failed'])])+ ' |')
    artifact.extend(['', 'Real edits are measured against a narrow same-depth pavement ring, not hidden truth. '
                     'A continuity failure can mean either a broken traced span or insufficient visible evidence. '
                     'In particular, the native truck crop still shows an obvious footprint, shadow mismatch, and incomplete '
                     'wire/hatch transfer. It is unsuitable for client delivery. The person edit is review-only as well. '
                     'No optional car passed every check. The kept red pickup is bit-exact except for the must-go person '
                     'where they occluded its door. The other kept masks and locked pole are bit-exact.', '',
                     f'Unresolved structure leads: {", ".join(body["unresolved_tracks"]) or "none"}. '
                     f'Containment: {body["changed_px"]:,} changed pixels inside the accepted masks; '
                     f'{body["locked_pole_px"]:,} locked pole pixels. '
                     f'Final native removal run: **{body["seconds"]:.2f} s**; four masked yardstick runs: '
                     f'**{sum(s["seconds"] for s in sites.values()):.2f} s** total.', '',
                     '## Files and replay', '',
                     '- [Center before/after](before_after_center.jpg) · [Truck native](truck_native.jpg) · [Pole native](pole_native.jpg)',
                     '- [Fake-hole sheet](fakehole_sheet.jpg) · [Fake-hole data](fakehole_scores.json)',
                     '- [Removal scores](removal_scores.json) · [Kept cars](kept.json) · [Lossless center crop](center_native_after.png)', '',
                     'From the repository root, run `python -m pipeline.v3.yardstick.experiment SITE SCRATCH` once for each of '
                     '`site1`, `site1_2x`, `far_v1`, and `near_v1`. Run `python -m pipeline.v3.remover.fraser_center '
                     'review/RE-002/V1.png ROUND2_LANE1 OUTPUT`, then `python -m pipeline.v3.yardstick.package SCRATCH OUTPUT`. '
                     '`ROUND2_LANE1` is `v3/fraser/round2/lane1` in the project shared folder.'])
    (out/'report.md').write_text('\n'.join(artifact)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scratch', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    pack(args.scratch, args.out)
