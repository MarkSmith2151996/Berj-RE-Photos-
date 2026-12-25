"""The picture desk: answers the requests a sealed session leaves in its job folder, on the ChatGPT login, and counts them.

GPT itself is sealed too. A request's words come from the session, so the ``codex`` call gets no shell, no web, no apps, no memory and no
project instructions, and it runs in ``codex-view.sh``: a private view of the disk with nothing but its own login, its program and the
folder of this one call. A call that did anything except the one picture asked for is thrown away.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time

from .box import Folder, die_with_parent

PRICES = json.loads((Path(__file__).parent / 'prices.json').read_text())
NOT_AVAILABLE = 'not available for this job'
OFF = ('shell_tool unified_exec unified_exec_tty view_image apps plugins remote_plugin hooks browser_use browser_use_external '
       'browser_use_full_cdp_access computer_use in_app_browser in_app_local_automation memories multi_agent goals shell_snapshot '
       'tool_suggest skill_mcp_dependency_install workspace_dependencies').split()
MAX_IMAGES, MAX_PROMPT = 10, 24_000
DESK = '/mnt/desk'                                       # the call's folder as codex sees it
VIEW = Path(__file__).with_name('codex-view.sh')
PICTURE_CALL = re.compile(r'\s*(?://[^\n]*\n\s*)?const r = await tools\.image_gen__imagegen\((\{.*\})\);\s*generatedImage\(r\);?\s*', re.S)
LEAKED = re.compile(r'AGENTS\.md instructions|INSTRUCTIONS\.md|/home/dev/projects|custodian', re.I)
NAME = re.compile(r'[A-Za-z0-9_-]{1,64}')


def command(kind: str, folder: Path, effort: str) -> list[str]:
    cmd = ['unshare', '-Urm', '--kill-child', 'bash', str(VIEW), str(folder), 'exec', '--ignore-user-config', '--ignore-rules', '--skip-git-repo-check', '--json', '--color', 'never', '-s', 'read-only',
           '-C', DESK, '-o', f'{DESK}/answer.txt']
    for name in OFF + ([] if kind == 'picture' else ['image_generation', 'code_mode_host']):
        cmd += ['--disable', name]
    if kind == 'picture':
        cmd += ['--enable', 'image_generation', '--enable', 'code_mode_host']
    return cmd + ['-c', f'model_reasoning_effort="{effort}"', '-c', 'project_doc_max_bytes=0', '-c', 'web_search="disabled"', '-c', 'mcp_servers={}']


def session_log(folder: Path) -> list[dict]:
    rows = []
    for path in (folder / 'sessions').rglob('*.jsonl'):
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def tool_calls(rows: list[dict]) -> list[str]:
    out = []
    for row in rows:
        p = row.get('payload') or {}
        if str(p.get('type', '')).endswith('_call'):
            out.append(f"{p.get('name') or p.get('type')}: {p.get('input') or p.get('arguments') or ''}")
    return out


def allowed(calls: list[str], asked: dict) -> bool:
    """Exactly one call, of the picture tool, with exactly the pictures and words of the request and nothing around it."""
    if len(calls) != 1:
        return False
    name, _, body = calls[0].partition(': ')
    if name == 'exec':
        found = PICTURE_CALL.fullmatch(body)
        body = found[1] if found else ''
    elif name not in ('image_gen', 'imagegen', 'image_gen__imagegen'):
        return False
    try:
        return json.loads(body) == asked
    except ValueError:
        return False


def gpt(kind: str, folder: Path, images: list[Path], prompt: str, effort: str, timeout: float) -> dict:
    """One codex call in ``folder`` (outside the job). Returns ok, error, file or answer, seconds, tokens and cost."""
    text, asked = prompt, dict(referenced_image_paths=[f'{DESK}/{p.name}' for p in images], prompt=prompt)
    if kind == 'picture':
        args = json.dumps(asked)
        text = ('Execute exactly ONE built-in image generation call, with precisely these JSON arguments. Do not reword, prefix, suffix, '
                'summarize or otherwise alter the prompt or the images. The exact JavaScript is: const r = await tools.image_gen__imagegen('
                + args + '); generatedImage(r); Then stop. Do not call any other tool.')
    cmd = command(kind, folder, effort)
    for p in images:
        cmd += ['-i', f'{DESK}/{p.name}']
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'USER', 'XDG_RUNTIME_DIR') if k in os.environ} | {'SEALED_UID': str(os.getuid())}
    began = time.monotonic()
    try:
        done = subprocess.run([*cmd, '--', '-'], input=text.encode(), capture_output=True, timeout=timeout, env=env, preexec_fn=die_with_parent)
        code, stdout, stderr = done.returncode, done.stdout, done.stderr
    except subprocess.TimeoutExpired as e:
        code, stdout, stderr = -1, e.stdout or b'', b'timed out'
    except OSError as e:
        code, stdout, stderr = -2, b'', str(e).encode()
    (folder / 'events.jsonl').write_bytes(stdout)
    (folder / 'stderr.txt').write_bytes(stderr)
    session, tokens = None, dict(input=0, cached=0, output=0)
    for line in stdout.splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        session = e.get('thread_id', session)
        if e.get('type') == 'turn.completed':
            u = e.get('usage') or {}
            tokens = dict(input=u.get('input_tokens', 0), cached=u.get('cached_input_tokens', 0), output=u.get('output_tokens', 0))
    rows = session_log(folder)
    model = next((r['payload']['model'] for r in reversed(rows) if (r.get('payload') or {}).get('model')), None)
    calls = tool_calls(rows)
    price = PRICES['gpt'].get(model, PRICES['gpt_unknown_model'])
    cost = ((tokens['input'] - tokens['cached']) * price['input'] + tokens['cached'] * price['cached'] + tokens['output'] * price['output']) / 1e6
    made = []
    if kind == 'picture':
        made = [p for p in (folder / 'generated').rglob('*') if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp')]
        cost += PRICES['picture_estimate'] * len(made)
    out = dict(session=session, model=model, tokens=tokens, list_cost=round(cost, 4), seconds=round(time.monotonic() - began, 1), exit=code, tool_calls=calls)
    if session is None or not rows:
        return dict(out, ok=False, error='the model could not be reached')
    given = json.dumps([r for r in rows if (r.get('payload') or {}).get('role') in ('user', 'developer', 'system')])
    if LEAKED.search(given.replace(json.dumps(prompt)[1:-1], '')):
        return dict(out, ok=False, error='the call was not clean and was thrown away')
    if (calls and kind != 'picture') or (kind == 'picture' and made and not allowed(calls, asked)):
        return dict(out, ok=False, error='the call did something other than what was asked and was thrown away')
    if kind == 'picture':
        if len(made) != 1:
            return dict(out, ok=False, error=f'{len(made)} pictures came back')
        target = folder / ('picture' + made[0].suffix.lower())
        shutil.copyfile(made[0], target)
        return dict(out, ok=True, file=target.name)
    if code or not (folder / 'answer.txt').is_file() or not (folder / 'answer.txt').read_text().strip():
        return dict(out, ok=False, error='no answer came back')
    return dict(out, ok=True, answer='answer.txt')


def picture_kind(data: bytes) -> str | None:
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        return '.png'
    if data[:3] == b'\xff\xd8\xff':
        return '.jpg'
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        return '.webp'
    return None


class Limit(Exception):
    """A limit of the job is reached; the text goes to the session."""


class Desk:
    """Watches requests/ and answers each request once. ``count`` is asked before every call and raises Limit when one is reached."""

    def __init__(self, job: Folder, private: Path, count, spent, inspect, log, trouble=lambda e: None):
        self.job, self.private, self.count, self.spent, self.inspect, self.log, self.trouble = job, private, count, spent, inspect, log, trouble
        self.calls = private / 'calls'
        self.calls.mkdir(exist_ok=True)
        self.seen: set[str] = set()
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.inspecting = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def start(self) -> None:
        """Requests left without an answer belong to a session that is gone: they are closed, not made (again)."""
        for kind in ('picture', 'look', 'overhead', 'inspect'):
            for name in self.job.names(f'requests/{kind}'):
                path = f'requests/{kind}/{name}'
                self.seen.add(path)
                if NAME.fullmatch(name) and self.job.has(f'{path}/request.json') and not self.job.has(f'{path}/receipt.json'):
                    self.job.json(f'{path}/receipt.json', dict(ok=False, error='interrupted by a restart; ask again if you still need it'))
        self.thread.start()

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=10)
        self.pool.shutdown(wait=False, cancel_futures=True)

    def watch(self) -> None:
        while not self.stop.is_set():
            try:
                for kind in ('picture', 'look', 'overhead', 'inspect'):
                    for name in self.job.names(f'requests/{kind}'):
                        path = f'requests/{kind}/{name}'
                        if path in self.seen or not NAME.fullmatch(name) or not self.job.has(f'{path}/request.json'):
                            continue
                        self.seen.add(path)
                        if not self.job.has(f'{path}/receipt.json'):
                            self.pool.submit(self.answer, kind, path)
            except Exception as e:                      # the desk must outlive one bad request
                self.log(f'desk: {type(e).__name__}: {e}')
            self.stop.wait(.5)

    def answer(self, kind: str, path: str) -> None:
        began = time.monotonic()
        try:
            receipt = self.serve(kind, path)
        except Limit as e:
            receipt = dict(ok=False, error=str(e))
        except Exception as e:                           # the reason stays out here: it can name folders and accounts
            self.log(f'{path}: {type(e).__name__}: {e}')
            self.trouble(e)
            receipt = dict(ok=False, error='the request could not be used; send plain picture files and words')
        receipt.setdefault('seconds', round(time.monotonic() - began, 1))
        try:
            self.job.json(f'{path}/receipt.json', receipt)
        except Exception as e:
            self.log(f'{path}: the receipt could not be written: {e}')
        self.log(f"{path}: {'ok' if receipt.get('ok') else receipt.get('error')}")

    def serve(self, kind: str, path: str) -> dict:
        if kind == 'overhead':
            self.count('overhead')
            return dict(ok=False, error=NOT_AVAILABLE)
        ask = json.loads(self.job.read(f'{path}/request.json', 200_000))
        prompt, names = str(ask.get('prompt') or ''), ask.get('images') or []
        if len(prompt) > MAX_PROMPT or not isinstance(names, list) or not 1 <= len(names) <= MAX_IMAGES:
            return dict(ok=False, error=f'send 1 to {MAX_IMAGES} pictures and at most {MAX_PROMPT} characters')
        images = []
        for name in names:
            data = self.job.read(f'{path}/{name}')
            suffix = picture_kind(data)
            if '/' in name or suffix is None:
                return dict(ok=False, error=f'{name} is not a PNG, JPEG or WebP picture')
            images.append((suffix, data))
        if kind == 'inspect':
            if not self.inspecting.acquire(blocking=False):
                return dict(ok=False, error='an inspector is already working; wait for that answer (kit/ask wait FOLDER). This request was not counted')
            try:
                left = self.count('inspect')
                return dict(self.inspect(images[0], path), left=left)
            finally:
                self.inspecting.release()
        if not prompt.strip():
            return dict(ok=False, error='the request has no words')
        left = self.count(kind, path)
        folder = Path(tempfile.mkdtemp(prefix=f'{time.strftime("%H%M%S")}-{kind}-', dir=self.calls))
        files = []
        for i, (suffix, data) in enumerate(images, 1):
            files.append(folder / f'image-{i}{suffix}')
            files[-1].write_bytes(data)
        (folder / 'prompt.txt').write_text(prompt)
        effort = ask.get('effort') if ask.get('effort') in ('low', 'medium', 'high') else 'low'
        got = gpt(kind, folder, files, prompt, 'medium' if kind == 'picture' else effort, 600 if kind == 'picture' else 280)
        (folder / 'receipt.json').write_text(json.dumps(got, indent=1))
        self.spent(kind, got, path)
        receipt = dict(ok=got['ok'], id=path.rsplit('/', 1)[1], seconds=got['seconds'], left=left)
        if got['ok'] and kind == 'picture':
            self.job.write(f"{path}/{got['file']}", (folder / got['file']).read_bytes())
            receipt['file'] = got['file']
        elif got['ok']:
            self.job.write(f'{path}/answer.txt', (folder / 'answer.txt').read_bytes())
            receipt['answer_file'] = 'answer.txt'
        else:
            receipt['error'] = got['error']
        return receipt
