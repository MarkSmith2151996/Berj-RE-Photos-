"""One sealed Claude Code session: no built-in tools, one tool server inside a container, a fresh conversation every time.

The launcher watches the stream. It ends the session when the tools are not exactly the expected ones, when anything but the plan would
pay for it, when the account changes, or when a limit is reached.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from .box import die_with_parent

PRICES = json.loads((Path(__file__).parent / 'prices.json').read_text())
CC_ACCOUNT = shutil.which('cc-account') or '/home/dev/bin/cc-account'
TOOLS = dict(editor=['check_job', 'look', 'read_file', 'run', 'start_job', 'write_file'], reviewer=['list_files', 'read_file', 'zoom'])


class Stop(Exception):
    """The job must end. ``kind``: tools, billing, account, limit, plan, login, failed."""

    def __init__(self, kind: str, text: str):
        super().__init__(text)
        self.kind = kind


# ------------------------------------------------------------ account
def account(name: str) -> dict:
    """The named account, never a fallback to another one."""
    done = subprocess.run([sys.executable, CC_ACCOUNT, 'resolve', '--account', name], capture_output=True, text=True, timeout=30)
    try:
        got = json.loads(done.stdout)
    except ValueError:
        raise Stop('login', f'cc-account did not answer: {done.stderr.strip()[-200:]}')
    if got.get('account') != name or got.get('wanted') != name or got.get('fallback'):
        raise Stop('account', f"cc-account gave {got.get('account')!r} for {name!r} ({got.get('fallback') or 'not the named account'})")
    return dict(name=name, config=got.get('configDir'))


def environment(who: dict) -> dict:
    """Only what Claude Code needs. No key, route or cloud setting of this shell reaches it."""
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'USER') if k in os.environ}
    env.update(LANG='C.UTF-8', DISABLE_AUTOUPDATER='1', MCP_CONNECTION_NONBLOCKING='false', CLAUDE_CODE_DISABLE_AUTO_MEMORY='1',
               CLAUDE_CODE_DISABLE_CLAUDE_MDS='1', CLAUDE_CODE_DISABLE_ENVIRONMENT_INFO='1',
               MCP_TOOL_TIMEOUT='900000', MAX_MCP_OUTPUT_TOKENS='60000')
    if who.get('config'):
        env['CLAUDE_CONFIG_DIR'] = who['config']
    return env


def identity(who: dict) -> str:
    """A fingerprint of the login in use (the organization, never the address), to notice a switch."""
    done = subprocess.run(['claude', 'auth', 'status'], capture_output=True, text=True, timeout=60, env=environment(who), cwd='/')
    try:
        got = json.loads(done.stdout)
    except ValueError:
        raise Stop('login', 'claude auth status did not answer')
    if not got.get('loggedIn') or got.get('authMethod') != 'claude.ai' or not got.get('subscriptionType'):
        raise Stop('billing', 'this login is not a Claude plan')
    return hashlib.sha256(str(got.get('orgId')).encode()).hexdigest()[:16]


# ------------------------------------------------------------ money
def price(model: str, u: dict) -> float:
    p = PRICES['claude'].get(model) or max(PRICES['claude'].values(), key=lambda v: v['output'])
    made = u.get('cache_creation') or {}
    hour = made.get('ephemeral_1h_input_tokens', 0)
    short = max(0, (u.get('cache_creation_input_tokens') or 0) - hour)
    return ((u.get('input_tokens') or 0) * p['input'] + hour * p['write_1h'] + short * p['write_5m']
            + (u.get('cache_read_input_tokens') or 0) * p['read'] + (u.get('output_tokens') or 0) * p['output']) / 1e6


class Meter:
    """List-price cost of a session as it runs: each finished model call, plus the call being written right now."""

    def __init__(self):
        self.calls: dict[str, tuple[str, dict]] = {}
        self.current: str | None = None
        self.reported = 0.0
        self.writing = 0.0                                   # rough tokens of the reply being written, until its real count arrives

    def stream(self, event: dict) -> None:
        if event.get('type') == 'message_start':
            m = event['message']
            self.current, self.writing = m['id'], 0
            self.calls[m['id']] = (m['model'], dict(m.get('usage') or {}))
        elif event.get('type') == 'content_block_delta':
            d = event.get('delta') or {}
            self.writing += max(len(d.get(k) or '') for k in ('text', 'partial_json')) / 3
        elif event.get('type') == 'message_delta' and self.current and event.get('usage'):
            model, u = self.calls[self.current]
            self.calls[self.current] = (model, {**u, **{k: v for k, v in event['usage'].items() if v is not None}})
            self.writing = 0

    @property
    def cost(self) -> float:
        now = price(self.calls[self.current][0], dict(output_tokens=self.writing)) if self.writing and self.current else 0
        return max(self.reported, sum(price(m, u) for m, u in self.calls.values()) + now)

    def tokens(self) -> dict:
        out = dict(input=0, cache_write=0, cache_read=0, output=0)
        for _, u in self.calls.values():
            out['input'] += u.get('input_tokens') or 0
            out['cache_write'] += u.get('cache_creation_input_tokens') or 0
            out['cache_read'] += u.get('cache_read_input_tokens') or 0
            out['output'] += u.get('output_tokens') or 0
        return out


# ------------------------------------------------------------ the session
class Session:
    def __init__(self, role: str, system: str, mcp: dict, who: dict, model: str, effort: str, folder: Path, budget: float):
        """``folder`` is private: it gets the exact prompt and the full stream."""
        self.role, self.who, self.model, self.folder = role, who, model, folder
        folder.mkdir(parents=True)
        (folder / 'system-prompt.md').write_text(system)
        (folder / 'mcp.json').write_text(json.dumps(mcp))
        self.meter, self.started, self.init, self.result, self.plan, self.record_ = Meter(), time.time(), None, None, None, None
        self.expected = sorted(f'mcp__photo__{t}' for t in TOOLS[role])
        # '--setting-sources' with nothing in it also keeps the account's e-mail address out of the conversation.
        self.empty = tempfile.mkdtemp(prefix='sealed-', dir='/tmp')       # an empty place to start in: no project files above it
        command = ['claude', '-p', '--model', model, '--effort', effort, '--input-format', 'stream-json', '--output-format', 'stream-json',
                   '--verbose', '--include-partial-messages', '--no-session-persistence', '--strict-mcp-config', '--mcp-config', str(folder / 'mcp.json'),
                   '--tools', '', '--allowedTools', ','.join(self.expected), '--permission-mode', 'dontAsk', '--setting-sources', '',
                   '--settings', '{"disableAllHooks":true}', '--disable-slash-commands', '--no-chrome', '--system-prompt-file', str(folder / 'system-prompt.md'),
                   '--autocompact', '200000', '--max-budget-usd', f'{max(budget, .01):.2f}']
        self.log = (folder / 'stream.jsonl').open('a')
        self.errors = (folder / 'stderr.txt').open('w')
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors, text=True, cwd=self.empty,
                                        env=environment(who), start_new_session=True, preexec_fn=die_with_parent)
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def say(self, text: str) -> None:
        self.result = None
        message = dict(type='user', message=dict(role='user', content=[dict(type='text', text=text)]))
        try:
            self.process.stdin.write(json.dumps(message) + '\n')
            self.process.stdin.flush()
        except OSError:
            raise Stop('failed', 'the session is no longer running')

    def step(self, wait: float) -> bool:
        """Handle what has arrived within ``wait`` seconds. False when the session has ended. Raises Stop."""
        try:
            line = self.lines.get(timeout=wait)
        except queue.Empty:
            return True
        while line is not None:
            self._take(line)
            try:
                line = self.lines.get_nowait()
            except queue.Empty:
                return True
        return False

    def _take(self, line: str) -> None:
        try:
            m = json.loads(line)
        except ValueError:
            return
        kind = m.get('type')
        if kind == 'stream_event':
            self.meter.stream(m['event'])
            return
        if kind == 'system' and m.get('subtype') == 'thinking_tokens':
            self.meter.writing += m.get('estimated_tokens_delta') or 0
            return
        self.log.write(line)
        self.log.flush()
        if kind == 'system' and m.get('subtype') == 'init':
            self.init = m
            if m.get('apiKeySource') != 'none':
                raise Stop('billing', f"an API key is in use ({m.get('apiKeySource')})")
            if sorted(m.get('tools') or []) != self.expected:
                raise Stop('tools', f"tools are {sorted(m.get('tools') or [])}, expected {self.expected}")
            if m.get('model') != self.model:
                raise Stop('tools', f"the model is {m.get('model')}, asked for {self.model}")
        elif kind == 'rate_limit_event':
            info = m.get('rate_limit_info') or {}
            self.plan = {k: v.get('utilization') for k, v in (info.get('unifiedWindows') or {}).items()}
            if info.get('isUsingOverage'):
                raise Stop('billing', 'paid overage is in use')
            if info.get('status') == 'rejected':
                raise Stop('plan', 'the plan limit is reached')
        elif kind == 'result':
            self.result = m
            self.meter.reported = max(self.meter.reported, float(m.get('total_cost_usd') or 0))

    def close(self) -> dict:
        """End the session and return its record."""
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.process.wait(timeout=20)
        self.log.close()
        self.errors.close()
        shutil.rmtree(self.empty, ignore_errors=True)
        return self.record()

    def record(self) -> dict:
        return dict(role=self.role, account=self.who['name'], model=self.model, started=round(self.started), seconds=round(time.time() - self.started, 1),
                    tokens=self.meter.tokens(), model_calls=len(self.meter.calls), list_cost=round(self.meter.cost, 4), plan_used=self.plan,
                    tools=sorted((self.init or {}).get('tools') or []), claude_code=(self.init or {}).get('claude_code_version'), log=str(self.folder))
