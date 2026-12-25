"""Start, resume, inspect and grade a sealed photo-editing job.

    python3 -m sealed start PHOTO --type "shopping plaza" --address "..." --account NAME --hours 6 --dollars 80 --pictures 25 --looks 60
    python3 -m sealed resume  JOB
    python3 -m sealed inspect JOB        (the editor asks for this itself, at most twice; this is the same step by hand)
    python3 -m sealed grade   JOB        (only after hand-over)

A job is a folder under /mnt/e/sealed-photo/jobs. ``job/`` is all the editor can see; ``private/`` holds the records, reviews and grades.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time

from . import box
from .box import KIT, ROOT, Folder, docker
from .desk import Desk, Limit, picture_kind
from .session import Session, Stop, account, identity

PROMPTS = Path(__file__).parent / 'prompts'
MODEL = 'claude-opus-5-6'
MAX = dict(pictures=25, looks=60)
INSPECTIONS = 2
NUDGES = 4
UNKNOWN = dict(picture=.45, look=.1)               # booked for a GPT call whose real cost was lost in a kill
ANCHORS = ROOT / 'anchors'
CONTAINER_PY = 'python'
TYPES = {'.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff'}


def editor_prompt(hours: float) -> str:
    text = (PROMPTS / 'editor-prompt.md').read_text()
    clock = f'{hours:g} hours' if hours >= 1.5 else f'{round(hours * 60)} minutes'
    return text, clock


def reviewer_prompt(which: str) -> str:
    """The shared opening and one of the two prompts, word for word."""
    text = (PROMPTS / 'reviewer-prompt.md').read_text()
    head, first, second = re.split(r'(?m)^(?=## Prompt [12]:)', text)
    return (first if which == 'inspector' else second).strip().removesuffix('---').strip() + '\n'


def rules_text() -> str:
    """The editor's rules, for the reviewers."""
    text = (PROMPTS / 'editor-prompt.md').read_text()
    parts = re.split(r'(?m)^(?=## )', text)
    return ''.join(p for p in parts if p.startswith(('## What we deliver', '## The rules that never bend')))


class Job:
    def __init__(self, folder: Path):
        self.home = folder
        self.inside, self.private = folder / 'job', folder / 'private'
        self.files = Folder(self.inside)
        self.lock = threading.RLock()
        path = self.private / 'state.json'
        if not path.is_file():
            raise SystemExit(f'no job at {folder}')
        self.state = json.loads(path.read_text())
        self.live: Session | None = None
        self.reviewing: Session | None = None
        self.since = time.monotonic()
        self.running = self.closing = False
        self.stop: Stop | None = None              # raised by another thread, for the main loop
        self.original = next(p for p in self.private.iterdir() if p.stem == 'original')

    def trouble(self, e: Exception) -> None:
        """Something went wrong while answering a request. A rule that ends the job ends it from here too."""
        if isinstance(e, Stop) and e.kind in ('tools', 'billing', 'account', 'plan', 'login'):
            self.stop = e

    @property
    def name(self) -> str:
        return self.state['name']

    def save(self) -> None:
        with self.lock:
            part = self.private / 'state.part'
            part.write_text(json.dumps(self.state, indent=1))
            part.replace(self.private / 'state.json')

    def log(self, text: str) -> None:
        line = f'{time.strftime("%H:%M:%S")} {text}'
        print(line, flush=True)
        with (self.private / 'log.txt').open('a') as f:
            f.write(line + '\n')

    def own(self) -> None:
        """One launcher per job."""
        self.held = (self.private / 'lock').open('w')
        try:
            fcntl.flock(self.held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit('this job is already running')
        self.state = json.loads((self.private / 'state.json').read_text())          # as the last launcher left it
        box.leftovers(self.name)
        lost, open_calls = self.state.pop('progress', None), self.state.pop('pending', {})
        if lost:                                    # that launcher was killed: count what it had used by its last reading
            used = self.state['used']
            used['seconds'] = max(used['seconds'], lost['seconds'])
            used['dollars'] += lost['live']
            self.state['sessions'].append(dict(role='editor', account=self.state['account'], model=self.state['model'], killed=True, list_cost=round(lost['live'], 4),
                                               tokens=lost.get('tokens'), seconds=lost.get('session_seconds'), note='killed; from the last reading, at most 5 s old'))
        for path, kind in open_calls.items():
            self.state['used']['dollars'] += UNKNOWN.get(kind, 0)
            self.state['calls'].append(dict(kind=kind, ok=False, error='the launcher was killed during this call', list_cost=UNKNOWN.get(kind, 0), note='cost is an estimate'))
        if lost or open_calls:
            self.state['status'], self.state['why'] = 'stopped: killed', 'the launcher was killed'
            self.save()

    # ------------------------------------------------ what is used
    def seconds(self) -> float:
        return self.state['used']['seconds'] + (time.monotonic() - self.since if self.running else 0)

    def dollars(self) -> float:
        return self.state['used']['dollars'] + self.unsettled()

    def unsettled(self) -> float:
        return sum(s.meter.cost for s in (self.live, self.reviewing) if s)

    def usage(self) -> dict:
        lim, used = self.state['limits'], self.state['used']
        return dict(minutes=round(self.seconds() / 60, 1), minutes_limit=round(lim['hours'] * 60, 1),
                    budget_percent=round(100 * self.dollars() / lim['dollars'], 1), pictures=used['pictures'], pictures_limit=lim['pictures'],
                    looks=used['looks'], looks_limit=lim['looks'], inspections=used['inspections'], inspections_limit=INSPECTIONS)

    def check_limits(self) -> None:
        if self.stop:
            raise self.stop
        lim = self.state['limits']
        if self.seconds() >= lim['hours'] * 3600:
            raise Stop('limit', f"the time limit is reached ({lim['hours'] * 60:g} minutes)")
        if self.dollars() >= lim['dollars']:
            raise Stop('limit', f"the dollar limit is reached (${lim['dollars']:g} at list price)")

    def count(self, kind: str, path: str = ''):
        """Reserve one request before it is made. Raises Limit at a limit."""
        key = dict(picture='pictures', look='looks', inspect='inspections', overhead='overhead')[kind]
        with self.lock:
            used, most = self.state['used'], INSPECTIONS if kind == 'inspect' else self.state['limits'].get(key)
            if most is not None and used[key] >= most:
                self.state['refused'][key] = self.state['refused'].get(key, 0) + 1
                self.save()
                raise Limit(f'the limit is reached: {used[key]} of {most} {key} used')
            used[key] += 1
            if path:
                self.state.setdefault('pending', {})[path] = kind
            self.save()
            return None if most is None else most - used[key]

    def spent(self, kind: str, got: dict, path: str) -> None:
        with self.lock:
            self.state.get('pending', {}).pop(path, None)
            self.state['used']['dollars'] += got.get('list_cost') or 0
            self.state['calls'].append(dict(kind=kind, ok=got['ok'], error=got.get('error'), seconds=got['seconds'], model=got.get('model'), tokens=got.get('tokens'),
                                            list_cost=got.get('list_cost')))
            self.save()

    def settle(self, session: Session) -> dict:
        """End a session and move its cost into the job's total."""
        with self.lock:
            if session.record_:                    # the main loop and the desk may both end an inspector
                return session.record_
            record = session.record_ = session.close()
            if session is self.live:
                self.live = None
            if session is self.reviewing:
                self.reviewing = None
            self.state['used']['dollars'] += record['list_cost']
            self.state['sessions'].append(record)
            self.save()
        return record

    # ------------------------------------------------ containers
    @property
    def editor_box(self) -> str:
        return f'{box.LABEL}-{self.name}-editor'

    def open_box(self) -> None:
        box.start(self.editor_box, self.name, 'editor', [(self.inside, '/job', True), (KIT, '/job/kit', False),
                                                        (self.original, f'/job/{self.original.name}', False)])

    def tool(self, *args: str, timeout: float = 600):
        return docker('exec', self.editor_box, CONTAINER_PY, '/job/kit/check', *args, timeout=timeout)

    def handed_over(self) -> bool:
        """The kit's own finish check, run by the launcher, not a file the editor could write."""
        if not (self.files.has('handover.json') and self.files.has('final.png')) or self.tool('finish', '--no-replay').returncode:
            return False
        self.state['handover'] = json.loads(self.files.read('handover.json', 200_000))
        return True


# ---------------------------------------------------------------- reviewers
def review_folder(job: Job, folder: Path, picture: bytes, suffix: str) -> None:
    folder.mkdir(parents=True)
    shutil.copyfile(job.original, folder / job.original.name)            # our own copy, never the editor's
    shutil.copyfile(job.private / 'tiles.txt', folder / 'tiles.txt')
    (folder / f'edited{suffix}').write_bytes(picture)
    (folder / 'zoom.py').write_text('"""This file stands for the zoom tool you have: zoom(path, box, scale, beside, grid)."""\n')


def review(job: Job, role: str, folder: Path, system: str, private: Path, stop_at=None, who: dict | None = None) -> tuple[str, dict]:
    """A fresh reviewer in its own container that sees only ``folder``. Returns its answer and record."""
    name = f'{box.LABEL}-{job.name}-{role}'
    if job.closing:
        raise Stop('failed', 'the job is closing')
    box.start(name, job.name, 'reviewer', [(folder, '/job', False)])
    who = who or account(job.state['account'])
    left = max(.5, job.state['limits']['dollars'] - job.dollars()) if role == 'inspector' else 20
    session = Session('reviewer', system, box.mcp_config(name), who, job.state['model'], job.state['effort'], private, left)
    if role == 'inspector':
        job.reviewing = session
    text = ''
    try:
        session.say('Begin.')
        end = time.time() + 3600
        while session.step(1) and session.result is None:
            if stop_at:
                stop_at()
            if time.time() > end:
                raise Stop('failed', 'the reviewer took more than an hour')
        if session.result is None or session.result.get('is_error'):
            raise Stop('failed', f"the reviewer ended without an answer ({(session.result or {}).get('subtype')})")
        text = session.result.get('result') or ''
        if not box.running(name):
            raise Stop('failed', 'the reviewer lost its pictures')
    finally:
        record = job.settle(session) if role == 'inspector' else session.close()
        docker('rm', '-f', name)
    return text, record


def find_json(text: str, opening: str):
    """The first complete JSON value that starts with ``opening`` and holds the reply."""
    decoder, best = json.JSONDecoder(), None
    for m in re.finditer(re.escape(opening), text):
        try:
            value, size = decoder.raw_decode(text[m.start():])
        except ValueError:
            continue
        if best is None or size > best[1]:
            best = (value, size)
    return best[0] if best else None


def inspect_picture(job: Job, picture: tuple[str, bytes], path: str = '') -> dict:
    """One inspector round. The findings go back to the request folder; no scores exist here."""
    suffix, data = picture
    n = job.state['used']['inspections']
    folder = job.private / 'reviews' / f'inspect-{n}-{time.strftime("%H%M%S")}'
    review_folder(job, folder / 'in', data, suffix)
    (folder / 'in/rules.md').write_text(rules_text())
    job.log(f'inspector round {n} started')
    text, record = review(job, 'inspector', folder / 'in', reviewer_prompt('inspector'), folder / 'session')
    (folder / 'answer.txt').write_text(text)
    faults = find_json(text, '[')
    job.log(f"inspector round {n}: {len(faults) if isinstance(faults, list) else 'unreadable'} faults, {record['seconds']:.0f} s, ${record['list_cost']:.2f}")
    if path:
        job.files.write(f'{path}/findings.md', text.encode())
        return dict(ok=True, answer_file='findings.md', note='check each finding against the original yourself')
    print(text)
    return dict(ok=True)


# ---------------------------------------------------------------- the editor
FIRST = 'Start the job. Read job.md and kit/TOOLS.md first.'
AGAIN = ('You are taking over this job after a restart. Your notes are in the job folder: read job.md, plan.md, ledger.json, faults.md, log.md, accepted.txt and '
         'kit/TOOLS.md first, whichever exist, then continue from there. /tmp was emptied and background jobs were stopped.')
GO_ON = 'The job is not handed over yet. `kit/check finish` says:\n\n{why}\n\nCarry on, within your limits.'


def best_version(job: Job) -> str | None:
    """The editor's own file, so anything may be in it."""
    try:
        words = job.files.read('accepted.txt', 1_000_000)[:500].decode(errors='replace').split()
        return words[0] if words and re.fullmatch(r'versions/[\w.-]+\.png', words[0]) and job.files.has(words[0]) else None
    except (OSError, ValueError):
        return None


def drive(job: Job, first: str) -> int:
    """Run editor sessions until the job is handed over or has to stop. The caller holds the job's lock."""
    watch = box.watcher()
    desk, status, why = None, 'stopped', ''
    try:
        check_kit()
        who = account(job.state['account'])
        login = identity(who)
        if job.state.setdefault('login', login) != login:
            raise Stop('account', 'the account is signed in to a different organization than when the job started')
        job.check_limits()
        job.open_box()
        if not (job.private / 'tiles.txt').is_file():      # made before the editor starts, and kept for the reviewers
            made = job.tool('tiles')
            if made.returncode:
                raise Stop('failed', f'the photo could not be cut into tiles: {(made.stderr or made.stdout)[-300:]}')
            (job.private / 'tiles.txt').write_bytes(job.files.read('tiles.txt', 100_000))
        job.state['status'] = 'running'
        job.since, job.running = time.monotonic(), True
        job.save()
        desk = Desk(job.files, job.private, job.count, job.spent, lambda picture, path: inspect_picture(job, picture, path), job.log, job.trouble)
        desk.start()
        text, clock = editor_prompt(job.state['limits']['hours'])
        for blank, value in (('[JOB]', '/job'), ('[HOURS]', clock), ('[IMAGES]', str(job.state['limits']['pictures'])), ('[2]', str(INSPECTIONS))):
            text = text.replace(blank, value)
        left = job.state['limits']['dollars'] - job.dollars()
        number = len([s for s in job.state['sessions'] if s['role'] == 'editor']) + 1
        job.live = Session('editor', text, box.mcp_config(job.editor_box), who, job.state['model'], job.state['effort'],
                           job.private / 'sessions' / f'{number:02d}-{time.strftime("%H%M%S")}', left)
        job.log(f'editor session {number} started ({job.state["model"]}, account {who["name"]})')
        job.live.say(first)
        nudges, told, checked = 0, 0.0, time.monotonic()
        while True:
            alive = job.live.step(1)
            job.check_limits()
            if time.monotonic() - told > 5:
                told = time.monotonic()
                job.files.json('usage.json', job.usage())
                with job.lock:
                    job.state['progress'] = dict(at=time.time(), seconds=job.seconds(), live=job.unsettled(), tokens=job.live.meter.tokens(),
                                                 session_seconds=round(time.time() - job.live.started, 1))
                    job.save()
            if time.monotonic() - checked > 120:
                checked = time.monotonic()
                if not box.running(job.editor_box):
                    raise Stop('failed', 'the workspace container is gone')
                if identity(who) != login:
                    raise Stop('account', 'the account was switched while the job ran')
            if job.live.result is not None:
                if job.handed_over():
                    status, why = 'handed over', 'the finish check passed'
                    break
                if job.live.result.get('is_error'):
                    raise Stop('failed', f"the session ended with an error: {job.live.result.get('subtype')} {str(job.live.result.get('result'))[:200]}")
                nudges += 1
                if nudges > NUDGES:
                    raise Stop('failed', f'the editor stopped {NUDGES} times without handing over')
                job.log(f'the editor stopped without handing over; asked to carry on ({nudges} of {NUDGES})')
                job.live.say(GO_ON.format(why=(job.tool('finish', '--no-replay').stdout or 'nothing yet')[:3000]))
            elif not alive:
                raise Stop('failed', 'the session ended by itself')
    except Stop as e:
        status, why = f'stopped: {e.kind}', str(e)
    except KeyboardInterrupt:
        status, why = 'stopped: by hand', 'interrupted'
    except Exception as e:
        status, why = 'stopped: failed', f'{type(e).__name__}: {e}'
    finally:
        try:
            job.closing = True
            if desk:
                desk.stop.set()
            for session in (job.live, job.reviewing):
                if session:
                    job.settle(session)
            with job.lock:
                job.state['used']['seconds'] = job.seconds()
                job.running = False
                job.state.update(status=status, why=why, best=best_version(job))
                job.state.pop('progress', None)
                job.save()
            if desk:
                desk.close()
        finally:
            for role in ('editor', 'inspector'):
                docker('rm', '-f', f'{box.LABEL}-{job.name}-{role}')
            watch.stdin.close()
            try:                                           # the photo was a mount; leave a real copy so replay.sh also runs from the folder
                if len(job.files.read(job.original.name)) != job.original.stat().st_size:
                    job.files.write(job.original.name, job.original.read_bytes())
            except (OSError, ValueError) as e:
                job.log(f'the photo could not be copied into the job folder: {type(e).__name__}')
    used = job.state['used']
    job.log(f"{status}: {why}. {used['seconds'] / 60:.1f} min, ${used['dollars']:.2f} at list price, {used['pictures']} pictures, {used['looks']} looks, "
            f"{used['inspections']} inspections. Best version: {job.state['best']}. {job.inside}")
    return 0 if status == 'handed over' else 1


def check_kit() -> None:
    """The kit must be exactly what build_kit scanned: nothing changed, nothing added (a cached .pyc file can carry a folder name)."""
    if not (KIT / 'MANIFEST.json').is_file():
        raise SystemExit('no kit: run `.venv/bin/python -m sealed.build_kit` first')
    listed = json.loads((KIT / 'MANIFEST.json').read_text())
    found = {str(p.relative_to(KIT)) for p in KIT.rglob('*') if p.is_file()} - {'MANIFEST.json'}
    wrong = sorted(found ^ set(listed)) + [f for f in sorted(found & set(listed)) if hashlib.sha256((KIT / f).read_bytes()).hexdigest() != listed[f]]
    if wrong:
        raise SystemExit(f'the kit is not the one that was checked ({len(wrong)} files, for example {wrong[0]}); build it again')


# ---------------------------------------------------------------- the four commands
def start(a) -> int:
    photo = a.photo.resolve()
    if not photo.is_file() or photo.suffix.lower() not in TYPES:
        raise SystemExit(f'not a photo: {photo}')
    check_kit()
    if min(a.hours, a.dollars) <= 0 or not 0 <= a.pictures <= MAX['pictures'] or not 0 <= a.looks <= MAX['looks']:
        raise SystemExit(f'limits: hours and dollars above 0, pictures 0 to {MAX["pictures"]}, looks 0 to {MAX["looks"]}')
    name = time.strftime('%Y%m%d-%H%M%S')                  # the folder name can be seen from inside, so it says nothing about the photo
    folder = ROOT / 'jobs' / name
    (folder / 'job').mkdir(parents=True)
    (folder / 'private').mkdir()
    shutil.copyfile(photo, folder / 'private' / ('original' + photo.suffix.lower()))
    (folder / 'job' / ('original' + photo.suffix.lower())).touch()          # the mount point for that file, read-only for the editor
    (folder / 'job' / 'kit').mkdir()                       # the mount point; the kit itself is read-only
    (folder / 'job' / 'requests').mkdir()
    (folder / 'job' / 'job.md').write_text(f'# Job\n\n- Property type: {a.type}\n- Address: {a.address or "not given"}\n- Client requests: {a.requests or "none"}\n')
    state = dict(name=name, status='new', account=a.account, model=a.model, effort=a.effort,
                 limits=dict(hours=a.hours, dollars=a.dollars, pictures=a.pictures, looks=a.looks),
                 used=dict(seconds=0.0, dollars=0.0, pictures=0, looks=0, inspections=0, overhead=0), refused={}, sessions=[], calls=[],
                 image=docker('image', 'inspect', box.IMAGE, '--format', '{{.Id}}').stdout.strip(), photo_name=photo.name, note=a.note)
    (folder / 'private' / 'state.json').write_text(json.dumps(state, indent=1))
    print(f'job {folder}', flush=True)
    job = Job(folder)
    job.own()
    return drive(job, FIRST)


def find(name: str) -> Job:
    path = Path(name)
    return Job((path if path.is_dir() else ROOT / 'jobs' / name).resolve())


def resume(a) -> int:
    job = find(a.job)
    job.own()
    if job.state['status'] == 'handed over':
        raise SystemExit('this job is handed over; it cannot be edited again')
    for key in ('hours', 'dollars'):
        if getattr(a, key):
            job.state['limits'][key] = getattr(a, key)
    job.save()
    return drive(job, AGAIN)


def inspect(a) -> int:
    job = find(a.job)
    job.own()
    path = a.picture or best_version(job)
    if not path:
        raise SystemExit('nothing is accepted yet; give --picture')
    data = job.files.read(path)
    watch = box.watcher()
    try:
        job.count('inspect')
        inspect_picture(job, (picture_kind(data) or '.png', data))
    except (Limit, Stop) as e:
        print(f'no inspection: {e}')
        return 1
    finally:
        watch.stdin.close()
    return 0


def grade(a) -> int:
    """Grades stay in private/, and a graded job can't be edited again."""
    job = find(a.job)
    job.own()
    if job.state['status'] != 'handed over':
        raise SystemExit(f"not handed over yet (status: {job.state['status']}); nothing was graded")
    anchors = a.anchors.resolve()
    sheet = anchors / 'grades.json'
    fixed = json.loads(sheet.read_text()) if sheet.is_file() else {}
    empty = [k for k in ('1', '2', '3') if len(fixed.get(k) or {}) != 10 or not all(isinstance(v, (int, float)) or v == 'n/a' for v in fixed[k].values())]
    if empty:
        raise SystemExit(f'the anchor grades are still blank for photo {", ".join(empty)} ({sheet}); nothing was graded')
    folder = job.private / 'grades' / time.strftime('%Y%m%d-%H%M%S')
    review_folder(job, folder / 'in', job.files.read('final.png'), '.png')
    lines = ['# Anchor photos and their fixed grades', '']
    for k in ('1', '2', '3'):
        for role in ('original', 'edited'):
            source = next(p for p in sorted(anchors.glob(f'anchor-{k}-{role}.*')))
            shutil.copyfile(source, folder / 'in' / source.name)
        lines += [f'## anchor-{k}', ''] + [f'- {c}: {v}' for c, v in fixed[k].items()] + ['']
    text = reviewer_prompt('grader')
    (folder / 'in/rubric.md').write_text(rules_text() + '\n' + text[text.index('| Grade | Meaning |'):text.index('Use the whole range.')] + '\n' + '\n'.join(lines))
    watch = box.watcher()
    try:
        answer, record = review(job, 'grader', folder / 'in', text, folder / 'session')
    except Stop as e:
        print(f'not graded: {e}')
        return 1
    finally:
        watch.stdin.close()
    (folder / 'answer.txt').write_text(answer)
    job.state.setdefault('grading', []).append(record)
    job.save()
    result = find_json(answer, '{')
    if not isinstance(result, dict) or not any(isinstance(v, (dict, list)) and len(v) == 10 for v in result.values()):
        print(f"not graded: the answer holds no ten grades; it is kept in {folder / 'answer.txt'}")
        return 1
    (folder / 'grade.json').write_text(json.dumps(result, indent=1))
    print(f"graded: {folder / 'grade.json'} ({record['seconds']:.0f} s, ${record['list_cost']:.2f} at list price)")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog='sealed', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('start', help='a new job from one photo')
    q.add_argument('photo', type=Path)
    q.add_argument('--type', required=True, help='property type, for example "shopping plaza"')
    q.add_argument('--address', default='')
    q.add_argument('--requests', default='', help="the client's own requests")
    q.add_argument('--account', required=True, choices=('tubs', 'nick'), help='the Claude plan to use; there is no default')
    q.add_argument('--hours', type=float, required=True)
    q.add_argument('--dollars', type=float, required=True, help='most to use, at list price')
    q.add_argument('--pictures', type=int, required=True, help='generated pictures, at most 25')
    q.add_argument('--looks', type=int, required=True, help='GPT looks, at most 60')
    q.add_argument('--model', default=MODEL)
    q.add_argument('--effort', default='high', choices=('low', 'medium', 'high', 'xhigh', 'max'))
    q.add_argument('--note', default='', help='a note for your own records; the editor never sees it or the photo\'s file name')
    q.set_defaults(call=start)
    q = sub.add_parser('resume', help='continue a stopped job with a fresh session')
    q.add_argument('job')
    q.add_argument('--hours', type=float, help='new total time limit')
    q.add_argument('--dollars', type=float, help='new total dollar limit')
    q.set_defaults(call=resume)
    q = sub.add_parser('inspect', help='one inspector round (faults, no scores)')
    q.add_argument('job')
    q.add_argument('--picture', help='a picture in the job folder; default: the accepted version')
    q.set_defaults(call=inspect)
    q = sub.add_parser('grade', help='grade a handed-over job')
    q.add_argument('job')
    q.add_argument('--anchors', type=Path, default=ANCHORS)
    q.set_defaults(call=grade)
    a = p.parse_args()
    return a.call(a)


if __name__ == '__main__':
    os.umask(0)
    raise SystemExit(main())
