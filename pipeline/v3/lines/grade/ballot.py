"""Cold login-backed ballots and parent-only order keys."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random
import shutil

from ..replay.session import launch

PROMPT = '''Blind review of painted parking markings. Open every listed JPG with view_image.
Each card has an unmarked photo at left, then First and Second in identical ink. The upper image is native detail enlarged; underneath is the same crop with contrast boosted. Judge only the marking presented on that card; the photo may contain unrelated nearby paint.
Which drawing follows the real visible paint better? Check its shape (closed outlines where painted, stripe spacing, full stall lines), visible missing or extra strokes, and any lines on signs, buildings, poles or kerbs. Do not assume a line exists under an obstruction. Choose neither if both are materially wrong or you cannot distinguish them from the photo.
Return only a JSON object keyed by filename stem, each value {"answer":"first|second|neither", "reason":"one short, concrete sentence", "confidence":"low|medium|high"}. Do not change files, use network, delegate, or leave your workspace.
Cards: '''


def put(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2)+'\n')
    temp.replace(path)


def take(path):
    return json.loads(path.read_text())


def read_votes(path, names):
    answer = path.read_text().strip()
    if answer.startswith('```') and answer.endswith('```'):
        answer = '\n'.join(answer.splitlines()[1:-1])
    raw = json.loads(answer)
    if not isinstance(raw, dict) or not set(raw) <= set(names):
        raise ValueError('Unexpected ballot names')
    return {name: {k:v[k] for k in ('answer','reason','confidence')} for name,v in raw.items()
            if isinstance(v, dict) and v.get('answer') in {'first','second','neither'}
            and v.get('confidence') in {'low','medium','high'} and isinstance(v.get('reason'),str)
            and v['reason'].strip() and '\n' not in v['reason']}


def grade(work, plan, cfg, model, effort):
    """Run at most the lifetime session cap in this work folder; never replay spent ballots."""
    if shutil.which('codex') is None:
        raise FileNotFoundError('codex is not on PATH; no ballots launched')
    state = work/'progress.json'
    charts = work/'cards'
    sessions = work/'sessions'; sessions.mkdir(exist_ok=True)
    if state.exists():
        raise FileExistsError(f'Ballot run already exists: {state}')
    progress = dict(model=model, effort=effort, jobs=[], status='running', second_opinion=[])
    pairs = {p['id']:p for p in plan['pairs']}
    rng = random.Random(cfg.seed)
    order = list(pairs); rng.shuffle(order)
    primary = {k: rng.choice([['A','B'],['B','A']]) for k in order}
    swaps = rng.sample(order, min(cfg.swap_count,len(order)))
    progress['swap_ids'] = swaps

    def batch(items):
        return [items[i:i+cfg.batch_size] for i in range(0,len(items),cfg.batch_size)]

    batches = batch([(k,'first',primary[k]) for k in order]) + batch([(k,'swap',primary[k][::-1]) for k in swaps])
    if len(batches)>cfg.max_sessions:
        raise ValueError('Pair set cannot fit initial and swap ballots within session cap')

    def run_task(folder, names):
        receipt = launch(folder,PROMPT + ', '.join(n+'.jpg' for n in names),cfg.timeout_seconds,effort=effort,model=model)
        if receipt['exit']:
            return receipt, {}, receipt.get('error') or f'Exit {receipt["exit"]}'
        try:
            raw = read_votes(folder/'answer.txt',names)
        except (OSError,ValueError) as exc:
            return receipt, {}, f'{type(exc).__name__}: {exc}'
        missing = sorted(set(names)-raw.keys())
        return receipt, raw, f'Missing or invalid: {missing}' if missing else None

    votes = {k:{} for k in order}

    def run(queue):
        with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
            jobs = {}
            for batch_rows in queue[:cfg.max_sessions-len(progress['jobs'])]:
                number = len(progress['jobs'])+1
                folder = sessions/f'ballot-{number:02d}'; folder.mkdir(mode=0o700)
                keys = {}
                for k,round_name,labels in batch_rows:
                    token = f'card-{rng.getrandbits(32):08x}'
                    keys[token] = dict(id=k, round=round_name, order=labels)
                    shutil.copyfile(charts/f'{k}-{"".join(labels)}.jpg',folder/f'{token}.jpg')
                item = dict(number=number, keys=keys, status='queued')
                progress['jobs'].append(item); put(state,progress)
                jobs[pool.submit(run_task,folder,list(keys))] = item
            for future in as_completed(jobs):
                item = jobs[future]
                receipt, raw, error = future.result()
                item.update(status='done',receipt=receipt,error=error)
                for name,v in raw.items():
                    key = item['keys'][name]; labels = key['order']
                    choice = {'first':labels[0], 'second':labels[1], 'neither':'neither'}[v['answer']]
                    votes[key['id']][key['round']] = dict(v, choice=choice, order=labels, session=item['number'])
                progress['votes'] = votes; put(state,progress)

    put(state,progress)
    run(batches)
    needed = []
    for k, v in votes.items():
        choice = v.get('first',{}).get('choice')
        if choice in ('A','B'):
            other = 'B' if choice=='A' else 'A'
            w,l = [pairs[k][x]['paint']['paint_fraction'] for x in (choice,other)]
            if w is not None and l is not None and l-w > cfg.second_opinion_gap:
                needed.append((l-w,k))
    progress['second_opinion'] = [k for _,k in sorted(needed,reverse=True)]
    run(batch([(k,'second_opinion',primary[k][::-1]) for k in progress['second_opinion']]))
    progress['status'] = 'done'
    put(state,progress)
