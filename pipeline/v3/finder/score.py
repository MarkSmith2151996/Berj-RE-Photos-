"""Separate scorer for the damage finder (RE-091): the only code that reads the answer key.

The finder never opens the key and nothing in the key goes into the finder's code or settings.
Scoring has two steps:

    # 1. worksheets: per photo, the key items (with candidate findings where the key gives
    #    coordinates), an overview (original | final) and numbered crop sheets of every
    #    medium and high finding, for a person (or a vision session) to judge by eye
    python -m pipeline.v3.finder.score sheets --key KEY.md --runs DIR [DIR ...] --out SCORE_DIR

    # 2. totals: read the judgments (SCORE_DIR/judgments/<slug>.json, written after looking at
    #    the crops) and the planted-fault calibration record, and write score.json and score.md
    python -m pipeline.v3.finder.score total --runs DIR [DIR ...] --out SCORE_DIR \
        [--calibration calibration.json] [--heldout NAME ...]

A judgment file holds, per key item, whether the item is visible in this final at all ("score
against what is actually in each final"), which findings found it, and, per medium or high
finding, a verdict: the key item it matches, a real fault the key does not list, or a false
alarm (with a reason). Low-severity findings are information only and are not judged.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2 as cv
import numpy as np

from .common import image, unit, write
from .sheet import crops

KEY_CLASS = {'lost': {'lost'}, 'invented': {'invented'}, 'smeared': {'smeared'}, 'halo': {'halo'},
             'leftover': {'left_behind'}, 'changed': {'invented', 'lost', 'smeared'}}


def slug(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')


# ------------------------------------------------------------------------------------- key
def _table(lines: list[str]) -> list[list[str]]:
    rows = []
    for ln in lines:
        if not ln.startswith('|') or set(ln.replace('|', '').strip()) <= set('-: '):
            continue
        rows.append([c.strip() for c in ln.strip().strip('|').split('|')])
    return rows[1:] if rows else []


def _area(text: str) -> list[float] | None:
    """'2565, 2515' or '1000-1500, 1760-1840' -> [x0, y0, x1, y1]; anything else -> None."""
    m = re.fullmatch(r'\s*(\d+)(?:-(\d+))?\s*,\s*(\d+)(?:-(\d+))?\s*', text)
    if not m:
        return None
    x0, x1, y0, y1 = m.group(1), m.group(2) or m.group(1), m.group(3), m.group(4) or m.group(3)
    return [float(x0), float(y0), float(x1), float(y1)]


def parse_key(path: Path) -> dict:
    """Key items per photo name and each photo's must-not-flag list, as the key writes them."""
    text = Path(path).read_text()
    sections = re.split(r'^## ', text, flags=re.M)[1:]
    photos: dict[str, list[dict]] = {}
    must_not = {}
    for sec in sections:
        head, _, body = sec.partition('\n')
        lines = body.splitlines()
        rows = _table(lines)
        if head.lower().startswith('other photos'):
            for r in rows:
                name, items = r[0], r[1]
                for k, it in enumerate([s.strip() for s in items.split(';') if s.strip()], 1):
                    photos.setdefault(name, []).append(dict(id=f'{slug(name)}-{k}', cls=None, what=it, area=None, stage=None))
            continue
        name = head.split(':')[0].split('(')[0].strip()
        for r in rows:
            if len(r) == 5:
                photos.setdefault(name, []).append(dict(id=r[0], cls=r[1], what=r[2], area=_area(r[3]), where=r[3], stage=r[4]))
            elif len(r) == 4:
                photos.setdefault(name, []).append(dict(id=r[0], cls=r[1], what=r[2], area=None, stage=r[3]))
        m = re.search(r'must NOT be flagged:(.*?)(?:\n\n|\Z)', body, flags=re.S)
        if m:
            must_not[name] = ' '.join(m.group(1).split())
    return dict(photos=photos, must_not=must_not)


def candidates(item: dict, findings: list[dict], u: float, tol: float = 60.0) -> list[str]:
    """Findings near a key item that gives coordinates (approximate: within tol units), any class."""
    if item.get('area') is None:
        return []
    x0, y0, x1, y1 = item['area']
    g = tol * u
    out = []
    for f in findings:
        a = f['box']
        if a[0] <= x1 + g and a[2] >= x0 - g and a[1] <= y1 + g and a[3] >= y0 - g:
            out.append(f['id'])
    return out


# -------------------------------------------------------------------------------- worksheets
def _final(run: Path, doc: dict) -> np.ndarray:
    reg = doc['registration']['method']
    return image(Path(doc['final']) if reg.startswith('as is') else run / 'work' / 'registered-final.png')


def _overview(O, F, findings, width=2600):
    h, w = O.shape[:2]
    s = (width / 2) / w
    a = cv.resize(O, (int(w * s), int(h * s)), interpolation=cv.INTER_AREA)
    b = cv.resize(F, (int(w * s), int(h * s)), interpolation=cv.INTER_AREA)
    for f in findings:
        x0, y0, x1, y1 = [int(v * s) for v in f['box']]
        cv.rectangle(b, (x0, y0), (max(x1, x0 + 3), max(y1, y0 + 3)), (0, 0, 255), 1)
        cv.putText(b, f['id'][1:], (x0, max(10, y0 - 2)), cv.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1, cv.LINE_AA)
    return np.concatenate([a, np.full((a.shape[0], 8, 3), 0, np.uint8), b], axis=1)


def sheets(key: Path, runs: list[Path], out: Path, per_sheet: int = 8) -> None:
    k = parse_key(key)
    out.mkdir(parents=True, exist_ok=True)
    for d in runs:
        for fj in sorted(Path(d).glob('*/findings.json')):
            run = fj.parent
            doc = json.loads(fj.read_text())
            name = next((n for n in k['photos'] if slug(n) == run.name), None)
            items = k['photos'].get(name, []) if name else []
            O = image(Path(doc['original']))
            F = _final(run, doc)
            u = unit(O.shape)
            judged = [f for f in doc['findings'] if f['severity'] in ('high', 'medium')]
            dest = out / 'sheets' / run.name
            dest.mkdir(parents=True, exist_ok=True)
            write(dest / 'overview.jpg', _overview(O, F, judged), 88)
            for i in range(0, len(judged), per_sheet):
                rows = []
                for f in judged[i:i + per_sheet]:
                    c = crops(O, F, f, u)
                    cells = c['native'] + c['zoom']      # original | final | final marked, native then 4x
                    row = np.concatenate([np.concatenate([x, np.zeros((x.shape[0], 4, 3), np.uint8)], axis=1) for x in cells], axis=1)
                    bar = np.full((26, row.shape[1], 3), 20, np.uint8)
                    txt = f"{f['id']} {f['cls']}: {f['kind']} [{f['severity']}] box {f['box']} first stage {f.get('first_stage')}"
                    cv.putText(bar, txt, (6, 18), cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv.LINE_AA)
                    rows.append(np.vstack([bar, row]))
                write(dest / f'findings-{i // per_sheet + 1:02d}.jpg', np.vstack(rows), 85)
            listing = [dict(id=f['id'], cls=f['cls'], kind=f['kind'], severity=f['severity'], score=round(f['rank_score'], 2),
                            box=f['box'], first_stage=f.get('first_stage'), review=(f.get('review') or {}).get('verdict'))
                       for f in judged]
            its = [dict(it, candidates=candidates(it, judged, u)) for it in items]
            json.dump(dict(photo=name or run.name, run=str(run), original=doc['original'], final=doc['final'],
                           unit=u, shape=list(O.shape[:2]), key_items=its, must_not_flag=k['must_not'].get(name),
                           findings=listing, review_extra=doc.get('review_extra', [])),
                      open(dest / 'worksheet.json', 'w'), indent=1)
            print(f'{run.name}: {len(items)} key items, {len(judged)} findings to judge')


# ------------------------------------------------------------------------------------ totals
def total(runs: list[Path], out: Path, calibration: Path | None, heldout: list[str]) -> dict:
    per = []
    for d in runs:
        for fj in sorted(Path(d).glob('*/findings.json')):
            run = fj.parent
            ws = json.loads((out / 'sheets' / run.name / 'worksheet.json').read_text())
            jp = out / 'judgments' / f'{run.name}.json'
            if not jp.exists():
                per.append(dict(photo=ws['photo'], slug=run.name, judged=False))
                continue
            j = json.loads(jp.read_text())
            # the judgment says what was seen; the key's own wording and stage come from the worksheet
            kw = {it['id']: it for it in ws['key_items']}
            items = [dict(kw.get(it['id'], {}), **it) for it in j.get('key_items', [])]
            items += [dict(it, present_in_final=False, found_by=[], note='not judged') for it in ws['key_items']
                      if it['id'] not in {x['id'] for x in j.get('key_items', [])}]
            present = [it for it in items if it.get('present_in_final')]
            found = [it for it in present if it.get('found_by')]
            verdicts = j.get('findings', {})
            fa = [fid for fid, v in verdicts.items() if v.get('verdict') == 'false alarm']
            real_new = [fid for fid, v in verdicts.items() if v.get('verdict') == 'real, not in key']
            key_hit = [fid for fid, v in verdicts.items() if str(v.get('verdict', '')).startswith('key')]
            stage_rows = []
            byid = {f['id']: f for f in ws['findings']}
            for it in found:
                if it.get('stage'):
                    stage_rows.append(dict(item=it['id'], key_stage=it['stage'],
                                           finder_stage=[byid[x]['first_stage'] for x in it['found_by'] if x in byid]))
            per.append(dict(photo=ws['photo'], slug=run.name, judged=True, heldout=ws['photo'] in heldout,
                            key_items=len(items), key_present=len(present), key_found=len(found),
                            key_missed=[dict(id=it['id'], what=it.get('what'), why=it.get('note')) for it in present if not it.get('found_by')],
                            key_absent=[dict(id=it['id'], what=it.get('what'), note=it.get('note')) for it in items if not it.get('present_in_final')],
                            key_found_items=[dict(id=it['id'], what=it.get('what'), by=it['found_by']) for it in found],
                            judged_findings=len(verdicts), on_key=len(key_hit), real_not_in_key=real_new, false_alarms=fa,
                            false_alarm_reasons={fid: verdicts[fid].get('reason') for fid in fa},
                            real_notes={fid: verdicts[fid].get('reason') for fid in real_new},
                            must_not_flag=j.get('must_not_flag'), stages=stage_rows))
    done = [p for p in per if p['judged']]
    tot = dict(photos=len(per), judged=len(done),
               key_present=sum(p['key_present'] for p in done), key_found=sum(p['key_found'] for p in done),
               judged_findings=sum(p['judged_findings'] for p in done), on_key=sum(p['on_key'] for p in done),
               real_not_in_key=sum(len(p['real_not_in_key']) for p in done),
               false_alarms=sum(len(p['false_alarms']) for p in done))
    for group, sel in (('practice', [p for p in done if not p['heldout']]), ('heldout', [p for p in done if p['heldout']])):
        tot[group] = dict(photos=len(sel), key_present=sum(p['key_present'] for p in sel), key_found=sum(p['key_found'] for p in sel),
                          judged_findings=sum(p['judged_findings'] for p in sel), real_not_in_key=sum(len(p['real_not_in_key']) for p in sel),
                          false_alarms=sum(len(p['false_alarms']) for p in sel))
    planted = json.loads(Path(calibration).read_text()) if calibration else None
    res = dict(totals=tot, photos=per, planted=planted.get('summary') if planted else None)
    (out / 'score.json').write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(prog='python -m pipeline.v3.finder.score')
    sub = ap.add_subparsers(dest='cmd', required=True)
    a1 = sub.add_parser('sheets')
    a1.add_argument('--key', required=True, type=Path)
    a1.add_argument('--runs', nargs='+', type=Path, required=True)
    a1.add_argument('--out', required=True, type=Path)
    a2 = sub.add_parser('total')
    a2.add_argument('--runs', nargs='+', type=Path, required=True)
    a2.add_argument('--out', required=True, type=Path)
    a2.add_argument('--calibration', type=Path)
    a2.add_argument('--heldout', nargs='*', default=[])
    a = ap.parse_args()
    if a.cmd == 'sheets':
        sheets(a.key, a.runs, a.out)
    else:
        print(json.dumps(total(a.runs, a.out, a.calibration, a.heldout)['totals'], indent=1))


if __name__ == '__main__':
    main()
