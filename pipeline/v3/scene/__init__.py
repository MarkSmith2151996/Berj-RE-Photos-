"""Whole-photo listing scene judgment and append-only private catalog."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import re
from shlex import quote
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..lines.trace.session import agent_session

ROOT = Path(__file__).resolve().parents[3]
CATALOG = Path('/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals/catalog')
MODEL = 'gpt-6.2-astra'
COLORS = {'remove': '#ff526f', 'improve': '#57e99b', 'leave': '#68caff', 'flag': '#ffe05a',
          'our mistake': '#ed91ff', 'light fixed it': '#ffa258'}
CHOICES = dict(level=('whole photo', 'area', 'item'),
               where=('lot', 'building', 'sidewalk', 'public road', 'neighbour property', 'sky', 'vegetation', 'whole photo', 'unclear'),
               priority=('high', 'medium', 'low'), difficulty=('easy', 'medium', 'hard'),
               outcome=tuple(COLORS), shape=('vehicle', 'person', 'object', 'surface', 'none'))
TEXT = ('kind', 'what', 'behind', 'principle', 'reason')
VEHICLE_KINDS = frozenset('vehicle car sedan suv crossover van minivan pickup truck motorcycle bicycle bus hatchback wagon coupe'.split())


def removal_routes(rows):
    """Apply current policy to a verified B ledger, including pre-policy replays."""
    out = []
    for old in rows:
        row = dict(old)
        vehicle = row['shape'] == 'vehicle' or row['kind'].casefold().strip() in VEHICLE_KINDS
        if vehicle and row['level'] == 'item' and row['state'] not in ('introduced', 'resolved by light'):
            row['shape'] = 'vehicle'
            if row['where'] == 'unclear':
                row['outcome'] = 'flag'
            elif row['where'] in ('lot', 'building'):
                if row['outcome'] != 'remove':
                    row.update(difficulty='hard', reason='On-property vehicle: whole-object repair required. ' + row['reason'])
                row['outcome'] = 'remove'
        if row['outcome'] == 'remove':
            row['route'] = ('spot' if row['difficulty'] == 'hard' or
                             (vehicle and row['where'] in ('lot', 'building')) else 'clear')
        out.append(row)
    return out


def sha(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path: Path, value) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def photo(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def validate(rows, size, stage, previous=(), *, standalone_b=False) -> list[dict]:
    """Strict native boxes; every earlier finding must be reconsidered in B."""
    if not isinstance(rows, list):
        raise ValueError('findings must be a list')
    links = set()
    result = []
    w, h = size
    states = {'A': {'observed'}, 'B': {'retained', 'newly visible', 'introduced', 'resolved by light'},
              'C': {'residual', 'introduced'}}
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f'finding {i}: expected object')
        b = row.get('box')
        if not (isinstance(b, list) and len(b) == 4 and all(type(v) is int for v in b)
                and 0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h):
            raise ValueError(f'finding {i}: invalid native box {b}')
        for field, allowed in CHOICES.items():
            if row.get(field) not in allowed:
                raise ValueError(f'finding {i}: invalid {field}: {row.get(field)}')
        for field in TEXT:
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f'finding {i}: missing {field}')
        state, outcome = row.get('state'), row['outcome']
        ids = row.get('previous_ids', [])
        if standalone_b and stage == 'B' and outcome == 'light fixed it' and state == 'newly visible' and ids == []:
            # The raw comparison is evidence even without a prior ledger ID.
            state = 'resolved by light'
        if state not in states[stage] or not isinstance(ids, list) or any(v not in previous for v in ids):
            raise ValueError(f'finding {i}: invalid state or previous IDs')
        if stage == 'B' and (state == 'retained' or state == 'resolved by light' and not standalone_b) != bool(ids):
            raise ValueError(f'finding {i}: prior IDs must accompany retained or resolved rows')
        if (outcome == 'light fixed it') != (state == 'resolved by light') or (outcome == 'our mistake') != (state == 'introduced'):
            raise ValueError(f'finding {i}: state and outcome conflict')
        if outcome == 'remove' and (row['shape'] == 'none' or row['level'] == 'whole photo'
                                    or (row['shape'] == 'surface' and row['where'] != 'public road')):
            raise ValueError(f'finding {i}: unsupported remove region')
        links.update(ids)
        result.append({**{k: row[k] for k in (*CHOICES, *TEXT)}, 'id': f'{stage}{i:03}', 'box': b,
                       'state': state, 'previous_ids': ids})
    if stage == 'B' and set(previous) != links:
        raise ValueError(f'B did not reconsider these A rows: {sorted(set(previous) - links)}')
    return result


def sectors(im: Image.Image, folder: Path, label: str) -> list[dict]:
    """Overlapping native-pixel cards, with ticks outside (never over) evidence."""
    def starts(n):
        return sorted({min(v, max(0, n - 1000)) for v in range(0, n, 900)})

    result = []
    for y in starts(im.height):
        for x in starts(im.width):
            r, b = min(x + 1000, im.width), min(y + 1000, im.height)
            tile = Image.new('RGB', (r - x + 48, b - y + 20), '#15232e')
            tile.paste(im.crop((x, y, r, b)), (48, 20))
            draw = ImageDraw.Draw(tile)
            for xx in range((x + 49) // 50 * 50, r, 50):
                u = xx - x + 48
                draw.text((u + 1, 0), str(xx), fill='white')
                draw.line((u, 14, u, 19), fill='cyan')
            for yy in range((y + 49) // 50 * 50, b, 50):
                v = yy - y + 20
                draw.text((0, v), str(yy), fill='white')
                draw.line((40, v, 47, v), fill='cyan')
            filename = f'{label}-{len(result)+1:02}.jpg'
            tile.save(folder / filename, quality=96, subsampling=0)
            result.append(dict(file=filename, box=[x, y, r, b]))
    return result


def overlay(im: Image.Image, rows: list[dict], stage: str, path: Path) -> None:
    w, h = im.size
    size = max(12, min(34, w // 100))
    font = ImageFont.truetype('DejaVuSans.ttf', size)
    bar = size * 4
    canvas = Image.new('RGB', (w, h + bar), '#14202b')
    canvas.paste(im)
    d = ImageDraw.Draw(canvas)
    for row in rows:
        x, y, r, b = row['box']
        color = COLORS[row['outcome']]
        d.rectangle((x, y, r - 1, b - 1), outline=color, width=max(2, size // 7))
        d.text((x + 2, max(0, y - size)), row['id'], font=font, fill=color, stroke_width=2, stroke_fill='#111111')
    d.text((8, h + 2), f'Pass {stage} / {len(rows)} findings', font=font, fill='white')
    for i, (outcome, color) in enumerate(COLORS.items()):
        d.text((8 + (i % 3) * (w // 3), h + (1 + i // 3) * size + 5), outcome, font=font, fill=color)
    canvas.save(path, quality=94, subsampling=0)


def catalog(root: Path, im: Image.Image, ledger: dict) -> None:
    """Append each session once and rebuild a cross-photo outcome summary under a lock."""
    root.mkdir(parents=True, exist_ok=True)
    folder = root / ledger['photo']
    folder.mkdir(exist_ok=True)
    path = folder / 'judgments.jsonl'
    # Use a directory-local lock: different photos may run concurrently.
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prior = {json.loads(line)['record'] for line in path.read_text().splitlines()} if path.exists() else set()
        batch = ledger['run_id']
        crops = folder / batch
        crops.mkdir(exist_ok=True)
        with path.open('a') as stream:
            for row in ledger['findings']:
                record = f'{batch}/{row["id"]}'
                if record in prior:
                    continue
                crop = crops / f'{row["id"]}.jpg'
                im.crop(row['box']).save(crop, quality=96, subsampling=0)
                entry = dict(record=record, photo=ledger['photo'], source_sha256=ledger['source_sha256'],
                             pass_=ledger['pass'], finding=row, crop=str(crop.relative_to(root)),
                             model=ledger['model'], time=ledger['time'], berj_verdict='')
                entry['pass'] = entry.pop('pass_')
                stream.write(json.dumps(entry, ensure_ascii=False) + '\n')
        index = defaultdict(Counter)
        for jsonl in sorted(root.glob('*/judgments.jsonl')):
            with jsonl.open() as stream:
                for line in stream:
                    row = json.loads(line)['finding']
                    index[row['kind'].strip().lower()][row['outcome']] += 1
        dump(root / 'index.json', index)


def run(source: Path, out: Path, *, daylight=None, previous=None, finished=None, catalog_root=CATALOG,
        model=MODEL, timeout=900, allow_launch=True, standalone_b=False, effort='xhigh') -> dict:
    """Run or replay one pass. The test key has no interface to this module."""
    out = Path(out).resolve()
    catalog_root = Path(catalog_root).resolve()
    if any(p == ROOT or ROOT in p.parents for p in (out, catalog_root)):
        raise ValueError('scene artifacts must be outside the source repository')
    stage = 'C' if finished else 'B' if daylight else 'A'
    if standalone_b and (stage != 'B' or previous):
        raise ValueError('standalone B requires daylight without a prior ledger')
    if (not standalone_b and (stage != 'A') != bool(previous)) or (finished and not daylight):
        raise ValueError('B requires A; C requires daylight, final image and B')
    target = Path(finished or daylight or source)
    raw_sha, target_sha = sha(source), sha(target)
    im = photo(target)
    prior = json.loads(previous.read_text()) if previous else None
    if prior and (prior['pass'] != ('A' if stage == 'B' else 'B') or prior['source_sha256'] != raw_sha
                  or prior['size'] != list(im.size) or (stage == 'C' and sha(daylight) != prior['target_sha256'])):
        raise ValueError('prior pass is not for this source and comparison frame')
    if stage != 'A' and photo(source).size != im.size:
        raise ValueError('comparison is not in the native source frame')
    prior_ids = [r['id'] for r in prior['findings']] if prior else []
    rules = Path(__file__).with_name('rules.md').read_text()
    request = dict(pass_=stage, source_sha256=raw_sha, target_sha256=target_sha, model=model,
                   previous_sha256=sha(previous) if previous else None, rules_sha256=hashlib.sha256(rules.encode()).hexdigest())
    if standalone_b:
        request['standalone_b'] = True
    if effort != 'xhigh':
        request['effort'] = effort
    work, path = out / 'session', out / 'judge.json'
    spec = work / 'request.json'
    if spec.exists() and json.loads(spec.read_text()) != request:
        raise ValueError('scene request changed; use a fresh output folder')
    if not spec.exists():
        if timeout <= 0:
            raise ValueError('timeout must be positive')
        if not allow_launch:
            raise RuntimeError('scene vision budget used')
        work.mkdir(parents=True, exist_ok=False)
        dump(spec, request)
        im.save(work / 'current.jpg', quality=96, subsampling=0)
        manifest = {'current': sectors(im, work, 'current')}
        if prior or standalone_b:
            baseline = photo(Path(daylight) if stage == 'C' else source)
            baseline.save(work / 'comparison.jpg', quality=96, subsampling=0)
            manifest['comparison'] = sectors(baseline, work, 'comparison')
            dump(work / 'previous.json', prior['findings'] if prior else [])
        dump(work / 'sectors.json', manifest)
        python = ROOT / '.venv/bin/python'
        if not python.is_file():
            python = Path(sys.executable).absolute()
        instructions = {
            'A': 'Raw scan: all states observed and previous_ids empty.',
            'B': 'The comparison is the raw frame. Give a complete final plan. Reconsider every previous ID at least once. '
                 'Use retained with linked IDs for still-present findings (even if the outcome changes), resolved by light '
                 'with linked IDs for verified fixes, newly visible without links for new findings, and introduced without links for artifacts.',
            'C': 'The comparison is the pre-cleanup daylight frame. Report remaining temporary distractions (state residual) '
                 'and introduced pipeline defects (state introduced), including any earlier introduced defect that still persists. Link prior IDs if useful.',
        }[stage]
        if standalone_b:
            instructions = ('Judge the registered daylight frame with the raw comparison as context. There is no prior ledger. '
                            'Use newly visible for existing scene content, resolved by light for light fixed it, '
                            'and introduced for lighting-stage artifacts; '
                            'leave previous_ids empty. Make a complete cleaning plan. In addition to distractions, '
                            'explicitly inventory individual visible fixed fixtures on the lot and its edges using tight leave boxes. '
                            'The lot will lose its old paint; distinguish markings from real joints, curbs and fixture surfaces.')
        prompt = (f'You are the sole scene judge. Inspect current.jpg ({im.width}×{im.height}) and OPEN every current '
                  f'sector listed in sectors.json before responding. Sector images start at native scale with global coordinate ticks '
                  f'in their borders. You can use `{quote(str(python))} -E` with Pillow, OpenCV or NumPy to save and view closer crops. '
                  f'Stay in this workspace, no network, no subagents, no external evidence. {instructions}\n\n{rules}\n\n'
                  'Return JSON only: {"findings": [...]}. Each row has: box [x0,y0,x1,y1] in global native pixels, '
                  'integer and exclusive right/bottom; kind (short reusable noun), what (specific description), '
                  'behind (visible or inferable reconstruction background), principle (what rule applies), reason (one sentence), '
                  'state, previous_ids (list), and these enums: ' + json.dumps(CHOICES) +
                  '. shape is the removal geometry: vehicle/person request detector outline, object is any other physical item, '
                   'surface is only a transient public-road trace; none for other non-removal assessments. Keep distinct objects separate. '
                  'When a comparison is present, read previous.json and view matching comparison sectors as needed. '
                   'Check valid outcomes, states and exact prior-ID coverage before returning; never emit '
                  'an unlocalized removal. Read pictures using the image viewer, not by printing encoded bytes.')
        started = datetime.now(timezone.utc).isoformat()
        images = [work / 'current.jpg'] + ([work / 'comparison.jpg'] if prior or standalone_b else [])
        result = agent_session(work, images, prompt, effort=effort, timeout=timeout, model=model)
        dump(work / 'receipt.json', dict(result, started=started, ended=datetime.now(timezone.utc).isoformat()))
    receipt_path = work / 'receipt.json'
    if not receipt_path.exists():
        raise RuntimeError(f'scene launch reserved without finished receipt: {work}')
    receipt = json.loads(receipt_path.read_text())
    if receipt['exit'] != 0:
        raise RuntimeError(f'scene Codex exit {receipt["exit"]}: {receipt.get("error")}; see {work}')
    if path.exists():
        ledger = json.loads(path.read_text())
        validate(ledger['findings'], im.size, stage, prior_ids, standalone_b=standalone_b)
    else:
        text = (work / 'answer.txt').read_text()
        answer = json.loads(text[text.index('{'):text.rindex('}')+1])
        findings = validate(answer.get('findings'), im.size, stage, prior_ids, standalone_b=standalone_b)
        slug = re.sub(r'[^a-z0-9]+', '-', Path(source).stem.lower()).strip('-') or 'photo'
        run_id = hashlib.sha256((receipt['started'] + str(out)).encode()).hexdigest()[:20]
        ledger = dict(request, photo=f'{slug}-{raw_sha[:10]}', size=list(im.size), findings=findings, run_id=run_id,
                      time=receipt['ended'], seconds=receipt['seconds'], effort=effort)
        ledger['pass'] = ledger.pop('pass_')
        dump(path, ledger)
    catalog(catalog_root, im, ledger)
    overlay(im, ledger['findings'], stage, out / 'overlay.jpg')
    return ledger
