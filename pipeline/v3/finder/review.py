"""Independent review: a cold GPT vision session looks at the top findings' crops.

Through the pipeline's own ChatGPT login (``judge/codex.Codex``, no API key), at most two
vision sessions per photo (the ledger in ``OUT/review/budget.jsonl`` enforces it). The session
first sees the crops without any marks (whole photo, then each crop native and 4x, original
beside final), then the same crops with a plain box, and is asked the fixed question below.
The answer is stored next to each finding as ``review``; a model verdict never removes or
changes a measured finding, both go in the report. Things the model saw that the checks did
not measure are kept in ``review_extra``.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .common import dump, image, unit
from .sheet import PANEL, crops

PROMPT = (
    "Judge every numbered crop independently. Return one JSON result for every crop number. "
    "For each, answer verdict exactly damage, expected, or can't tell. Damage means a permanent "
    "thing disappeared, was cut, smeared or changed; expected means a temporary removal, paint, "
    "or lighting change. Also answer vehicle_visible yes/no/can't tell for a vehicle at this spot, "
    "and sign_light yes/no/can't tell for whether a coloured region reads as a sign, lettering or "
    "a light. Give a one-sentence reason and spot. Do not infer from the finding label."
)

LAYOUT = (
    "\n\nThe images, in order: (1) the whole photo, original on the left, edited on the right. (2) numbered crops "
    "without any marks; each row is one crop: original at native size, edited at native size, original zoomed 4x, "
    "edited zoomed 4x. (3) the same rows with a plain box around the place to look at (the box does not say what, "
    "if anything, is wrong). The original is a dusk photo and the edited one is relit to daylight on purpose; "
    "vehicles, people and temporary objects were removed on purpose with their shadows.\n\n"
    "Answer with JSON only: {\"crops\": [{\"crop\": <number>, \"verdict\": \"damage|expected|can't tell\", "
    "\"vehicle_visible\": \"yes|no|can't tell\", \"sign_light\": \"yes|no|can't tell\", "
    "\"location\": \"...\", \"reason\": \"one sentence\"}]}"
)


def _row(O, F, f, idx, marked, u):
    c = crops(O, F, f, u)
    n, z = c['native'], c['zoom']
    tiles = [n[0], n[2] if marked else n[1], z[0], z[2] if marked else z[1]]
    gap = np.full((PANEL, 6, 3), 0, np.uint8)
    row = np.concatenate([tiles[0], gap, tiles[1], gap, tiles[2], gap, tiles[3]], axis=1)
    bar = np.full((28, row.shape[1], 3), 24, np.uint8)
    cv.putText(bar, f'crop {idx}', (8, 20), cv.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv.LINE_AA)
    return np.concatenate([bar, row], axis=0)


def _overview(O, F, width=1600):
    h, w = O.shape[:2]
    s = (width / 2) / w
    a = cv.resize(O, (int(w * s), int(h * s)), interpolation=cv.INTER_AREA)
    b = cv.resize(F, (int(w * s), int(h * s)), interpolation=cv.INTER_AREA)
    return np.concatenate([a, np.full((a.shape[0], 8, 3), 0, np.uint8), b], axis=1)


def pick(findings: list[dict], n: int, skip: int = 0) -> list[dict]:
    ranked = [f for f in findings if f['severity'] in ('high', 'medium')]
    return ranked[skip:skip + n]


def reportable_damage(finding: dict, verdict: str, vehicle_visible: str, sign_light: str) -> bool:
    """Only judge-confirmed permanent damage is reported; car/glow candidates need their extra check."""
    if verdict != 'damage':
        return False
    if finding.get('cls') == 'left_behind' and 'vehicle' in finding.get('kind', '') and vehicle_visible != 'yes':
        return False
    if finding.get('kind') == 'coloured glow candidate' and sign_light != 'yes':
        return False
    return True


def session(Codex, root: Path, k: int, O, F, chosen: list[dict]) -> tuple[dict, dict]:
    folder = root / f'session-{k}'
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / 'overview.jpg', folder / 'crops.jpg', folder / 'crops-marked.jpg']
    cv.imwrite(str(paths[0]), _overview(O, F), [cv.IMWRITE_JPEG_QUALITY, 90])
    u = unit(O.shape)
    cv.imwrite(str(paths[1]), np.concatenate([_row(O, F, f, i + 1, False, u) for i, f in enumerate(chosen)]),
               [cv.IMWRITE_JPEG_QUALITY, 92])
    cv.imwrite(str(paths[2]), np.concatenate([_row(O, F, f, i + 1, True, u) for i, f in enumerate(chosen)]),
               [cv.IMWRITE_JPEG_QUALITY, 92])
    dump(folder / 'crops.json', [dict(crop=i + 1, finding=f['id'], box=f['box']) for i, f in enumerate(chosen)])
    backend = Codex(root, vision_limit=2, generation_limit=0, reasoning_effort='medium', vision_timeout=420)
    return backend.vision(folder, paths, PROMPT + LAYOUT)


def review(original: Path, out: Path, top: int | None = None) -> dict:
    from ..judge.codex import Codex
    out = Path(out)
    doc = json.loads((out / 'findings.json').read_text())
    n = int(top or doc['settings']['review_top'])
    O = image(Path(original))
    reg = doc['registration']['method']
    F = image(Path(doc['final']) if reg.startswith('as is') else out / 'work' / 'registered-final.png')
    root = out / 'review'
    root.mkdir(parents=True, exist_ok=True)
    findings = doc['findings']
    record = dict(prompt=PROMPT, layout=LAYOUT, sessions=[])
    chosen = sorted((f for f in findings if f['severity'] in ('high', 'medium')),
                    key=lambda f: -f.get('rank_score', f.get('score', 0)))
    # The per-photo cap is two sessions total. Split all medium/high candidates across them;
    # if a session errors, its candidates remain explicitly undecided.
    midpoint = (len(chosen) + 1) // 2
    plans = [chosen[:midpoint], chosen[midpoint:]]
    for k, group in enumerate(plans, 1):
        if not group:
            continue
        value, result = session(Codex, root, k, O, F, group)
        ok = bool(value.get('crops')) and not result.get('error')
        record['sessions'].append(dict(session=k, findings=[f['id'] for f in group], ok=ok, receipt=result))
        if ok:
            by_crop = {int(c.get('crop', 0)): c for c in value['crops'] if isinstance(c, dict)}
            for i, f in enumerate(group, 1):
                c = by_crop.get(i)
                if c is not None:
                    verdict = c.get('verdict', "can't tell")
                    if verdict not in ('damage', 'expected', "can't tell"):
                        verdict = "can't tell"
                    vehicle = c.get('vehicle_visible', "can't tell")
                    if vehicle not in ('yes', 'no', "can't tell"):
                        vehicle = "can't tell"
                    sign_light = c.get('sign_light', "can't tell")
                    if sign_light not in ('yes', 'no', "can't tell"):
                        sign_light = "can't tell"
                    f['judge'] = dict(session=k, crop=i, verdict=verdict,
                                      vehicle_visible=vehicle, sign_light=sign_light,
                                      reason=c.get('reason', ''))
                    f['reported_damage'] = reportable_damage(f, verdict, vehicle, sign_light)
                    f['review'] = dict(session=k, crop=i, verdict=verdict)
        for i, f in enumerate(group, 1):
            f.setdefault('judge', dict(session=k, crop=i, verdict="can't tell",
                                       vehicle_visible="can't tell", sign_light="can't tell",
                                       reason='No valid judge answer; retained for review.'))
            f['reported_damage'] = reportable_damage(f, f['judge']['verdict'],
                                                      f['judge']['vehicle_visible'], f['judge']['sign_light'])
    for f in findings:
        f.setdefault('review', None)
        if f['severity'] in ('high', 'medium'):
            f.setdefault('judge', dict(verdict="can't tell", vehicle_visible="can't tell",
                                       sign_light="can't tell", reason='Not judged.'))
            f.setdefault('reported_damage', False)
    doc['review_list'] = [f['id'] for f in findings
                          if (f.get('judge', {}).get('verdict') == "can't tell"
                              or (f.get('kind') == 'coloured glow candidate'
                                  and f.get('judge', {}).get('sign_light') == "can't tell"))]
    doc['reported_findings'] = [f['id'] for f in findings if f.get('reported_damage')]
    doc['expected_findings'] = [f['id'] for f in findings
                                if f.get('judge', {}).get('verdict') == 'expected']
    doc['review'] = record
    dump(out / 'findings.json', doc)
    return record
