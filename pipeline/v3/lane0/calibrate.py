"""Replay private known controls in one bounded subprocess per cohort."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from pipeline.v3.checks.common import FRAME, dump, load
from pipeline.v3.checks.blind_compare import blind_compare
from pipeline.v3.checks.identity import check_identity
from pipeline.v3.checks.leftover import check_leftover
from pipeline.v3.checks.scorecard import ZONES, scorecard
from pipeline.v3.checks.sheet import write_sheet

import cv2
import numpy as np

BASE = Path('review/RE-002/V1.png')
ORIGINAL = Path('input/fraser/original.jpg')
PARTS = ('controls', 're008', 're009a', 're009b')


def read_json(path):
    return json.loads(path.read_text())


def embedded(base, patch, box, mask=None):
    a, b, c, d = box
    result = base.copy()
    dest = result[b:d, a:c]
    if dest.shape != patch.shape:
        raise ValueError(f'crop dimensions do not agree with {box}')
    if mask is None:
        dest[:] = patch
    else:
        dest[mask != 0] = patch[mask != 0]
    return result


def run_part(x: Path, part: str) -> None:
    out = x / 'checks/calibration'
    old = x.parents[1]
    root = out / part
    base = load(BASE)
    keep = load(x / 'standin/keep_mask.png', mask=True)
    rows = []

    def path_for(case, check):
        return root / case / check

    def row(case, metrics, expected, **extra):
        return {'case': case, 'check': metrics['check'], 'pass': metrics['pass'], 'expected': expected,
                'metrics': str((path_for(case, metrics['check']) / 'metrics.json').relative_to(x)), **extra}

    def envelope(ids):
        mask = np.zeros(FRAME[::-1], np.uint8)
        for i in ids:
            mask |= load(x / f'standin/masks/item_{i}.png', mask=True)
        return mask

    if part == 'controls':
        original = load(ORIGINAL, jpeg=True)
        road_box = [470, 2110, 570, 2210]
        asphalt = np.zeros_like(keep)
        cv2.ellipse(asphalt, (515, 2150), (18, 12), 0, 0, 360, 255, -1)
        # The adjacent vehicle roof crosses the bottom of the sampling ring.
        # Clip the ring there for both controls; never clip the tested envelope.
        asphalt_exclude = np.zeros_like(keep)
        asphalt_exclude[2167:] = 255
        seam = base.copy()
        seam[asphalt != 0] = np.clip(seam[asphalt != 0].astype(int)+40, 0, 255)
        shifted = cv2.warpAffine(base, np.float32([[1, 0, 12], [0, 1, 0]]), FRAME, borderMode=cv2.BORDER_REFLECT_101)
        a, b, c, d = ZONES['signs']
        blurred = embedded(base, cv2.GaussianBlur(base[b:d, a:c], (0, 0), 3), ZONES['signs'])
        sign_mask = np.zeros_like(keep)
        sign_mask[b:d, a:c] = 255
        for name, img, auth, identical in [('v1', base, [], True), ('asphalt', base, [asphalt], True),
                                           ('seam40', seam, [], False), ('shift12', shifted, [], False),
                                           ('blur_sign', blurred, [sign_mask], False)]:
            rows.append(row(name, check_identity(base, img, auth, keep, path_for(name, 'identity')), identical))
            if name != 'asphalt':
                expected = name in ('v1', 'seam40')
                value = scorecard(original, img, base, path_for(name, 'scorecard'), baseline=base)
                rows.append(row(name, value, expected))
                if name == 'v1':
                    glob = value['metrics']['zones']['global']
                    assert abs(glob['laplacian_variance']-427) < 1
                    assert abs(glob['edge_correlation']-.89) < .005
        for name, img, expected in [('asphalt', base, True), ('seam40', seam, False)]:
            rows.append(row(name, check_leftover(img, asphalt, path_for(name, 'leftover'),
                                                 item_id='asphalt-control', ring_exclude=asphalt_exclude), expected))
        for name, images, boxes in [('blind_v1_pair', {'control-1': base, 'control-2': base}, [ZONES['signs'], road_box]),
                                   ('blind_asphalt', {'unchanged': base, 'seam40': seam}, [road_box]),
                                   ('blind_structure', {'v1': base, 'shift12': shifted, 'blur_sign': blurred},
                                    [ZONES['signs'], ZONES['storefront_glass']])]:
            result = blind_compare(images, boxes, path_for(name, 'blind_compare'), out / 'keys' / f'{name}.json')
            rows.append(row(name, result, None))
            # Verify the same raw 1:1 crops are present, independent of randomized ordering.
            from PIL import Image
            with Image.open(path_for(name, 'blind_compare') / 'blind-100pct.png') as sheet:
                pixels = np.asarray(sheet)
                width = max(c-a for a, b, c, d in boxes)
                y = 24
                for a, b, c, d in boxes:
                    seen = [pixels[y:y+d-b, 12+i*(width+12):12+i*(width+12)+c-a] for i in range(len(images))]
                    assert sorted(p.tobytes() for p in seen) == sorted(img[b:d, a:c, ::-1].tobytes() for img in images.values())
                    y += d-b+26
    else:
        labels = cv2.imread(str(old / 'RE-007/masks/semantic-labels.png'), 0)
        bodies = load(old / 'RE-007/object-bodies.png', mask=True)
        excluded = np.uint8((labels != 6) | (bodies != 0) | (keep != 0))*255
        re8, re9 = old / 'RE-008', old / 'RE-009'
        cases = []
        if part == 're008':
            for job in read_json(re8 / 'fill-results.json'):
                selected = job.get('selected_path')
                if selected is None:
                    selected = min(job['candidates'], key=lambda c: c['ghost_check']['score'])['path']
                cases.append((f'group-{job["number"]:02}', job['box'], job['members'], Path(selected), Path(job['crop_mask'])))
        elif part == 're009a':
            attempts = read_json(re9 / 'A/attempts.json')
            for n in range(1, 7):
                ids, box = ([21], [220,2075,550,2215]) if n < 4 else ([27,28], [1480,2070,1810,2260])
                attempts.append({'attempt': n, 'items': ids, 'box': box})
            for r in sorted(attempts, key=lambda r: r['attempt']):
                name = f'attempt-{r["attempt"]:02}'
                cases.append((name, r['box'], r['items'], re9 / 'A' / f'{name}.png', re9 / 'A' / f'{name}-mask.png'))
        else:
            for r in read_json(re9 / 'crops.json'):
                folder = re9 / 'B' / f'crop-{r["number"]:02}'
                for item in read_json(folder / 'results.json')['items']:
                    cases.append((f'item-{item["number"]:02}', r['box'], [item['number']], Path(item['path']), Path(item['mask'])))
            attempted = load(re9 / 'B/all-attempted.png')
            applied = load(re9 / 'B/all-attempted-mask.png', mask=True)
            case = 'all-attempted'
            result = check_identity(base, attempted, [applied], keep, path_for(case, 'identity'))
            rows.append(row(case, result, None, note='Diagnostic against the v3 stand-in keep map, not the historical keep map'))
            del attempted, applied
        for case, box, ids, source, applied in cases:
            patch = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
            mask = cv2.imread(str(applied), cv2.IMREAD_UNCHANGED)
            if patch is None or mask is None:
                raise OSError(f'missing source pixels or mask for {case}: {source}, {applied}')
            result = embedded(base, patch, box, mask if part == 're008' else None)
            value = check_leftover(result, envelope(ids), path_for(case, 'leftover'), item_id=case, ring_exclude=excluded)
            crop = root / case / 'evidence-100pct.png'
            write_sheet([base, result], {'Frozen frame': value['metrics']['bbox']}, ['Before', 'Rejected'], crop)
            rows.append(row(case, value, False, source=str(source.relative_to(old)), item_ids=ids, crop=str(crop.relative_to(x))))
    dump(root / 'index.json', {'rows': rows})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('exchange', type=Path)
    p.add_argument('--part', choices=PARTS)
    p.add_argument('--collect', action='store_true', help='aggregate already finished cohorts without rewriting sheets')
    a = p.parse_args()
    if a.part:
        cv2.setNumThreads(4)
        run_part(a.exchange, a.part)
        return
    if not a.collect:
        for part in PARTS:
            subprocess.run([sys.executable, '-B', '-m', __spec__.name, str(a.exchange), '--part', part], check=True)
    rows = {part: read_json(a.exchange / 'checks/calibration' / part / 'index.json')['rows'] for part in PARTS}
    dump(a.exchange / 'checks/calibration.json', {'schema_version': 1, 'cohorts': rows})
    for part, checks in rows.items():
        print(part, len(checks), 'disagreements:', [(r['case'], r['check'], r['pass']) for r in checks
                                                   if r['expected'] is not None and r['pass'] != r['expected']])


if __name__ == '__main__':
    main()
