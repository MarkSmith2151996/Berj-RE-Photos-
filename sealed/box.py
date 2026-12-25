"""The container a session works in, and safe reading and writing of the job folder from outside.

The container pattern follows the sealed job containers of nai-workbench (II-895): no network, read-only root, no capabilities, an
ordinary user, limits on CPU, memory and processes, and a watcher that removes the containers when the launcher is gone.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import secrets
import signal
import stat
import subprocess
import time

IMAGE = os.environ.get('SEALED_IMAGE', 'sealed-photo:1')
LABEL = 'sealed-photo'
RUN = secrets.token_hex(6)             # this launcher process; its watcher removes only what this process started
ROOT = Path(os.environ.get('SEALED_ROOT', '/mnt/e/sealed-photo'))            # a neutral name: the disk list inside the container shows it
KIT = ROOT / 'kit'
LIMITS = dict(editor=dict(cpus=8, memory_mb=14_000, pids=1024, tmp_mb=6_000), reviewer=dict(cpus=2, memory_mb=4_000, pids=128, tmp_mb=500))


def docker(*args: str, timeout: float = 90) -> subprocess.CompletedProcess[str]:
    return subprocess.run(['docker', *args], capture_output=True, text=True, timeout=timeout, check=False)


def die_with_parent() -> None:
    """Run in the child: end it when the launcher dies, however it dies."""
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)


def run_args(name: str, job: str, role: str, mounts: list[tuple[Path, str, bool]]) -> list[str]:
    lim = LIMITS[role]
    args = ['run', '-d', '--init', '--name', name, '--label', f'{LABEL}={job}', '--label', f'{LABEL}-run={RUN}', '--network', 'none', '--read-only', '--cap-drop', 'ALL',
            '--security-opt', 'no-new-privileges', '--user', '1000:1000', '--cpus', str(lim['cpus']), '--memory', f"{lim['memory_mb']}m",
            '--memory-swap', f"{lim['memory_mb']}m", '--pids-limit', str(lim['pids']), '--log-driver', 'none', '--hostname', 'workspace', '--dns', '127.0.0.1', '--dns-search', '.',
            '--tmpfs', f"/tmp:rw,nosuid,nodev,size={lim['tmp_mb']}m,uid=1000,gid=1000,mode=700", '--env', f'SEALED_ROLE={role}']
    for source, target, writable in mounts:
        args += ['--mount', f'type=bind,src={source},dst={target}' + ('' if writable else ',readonly')]
    return args + [IMAGE]


def start(name: str, job: str, role: str, mounts: list[tuple[Path, str, bool]]) -> None:
    docker('rm', '-f', name)
    made = docker(*run_args(name, job, role, mounts))
    if made.returncode:
        raise RuntimeError(f'the workspace did not start: {made.stderr.strip()[-400:]}')
    for _ in range(100):
        if docker('exec', name, 'test', '-f', '/tmp/ready').returncode == 0:
            return
        time.sleep(.1)
    raise RuntimeError('the workspace did not become ready')


def watcher() -> subprocess.Popen:
    """Removes this launcher's containers as soon as this process is gone (its end of the pipe closes)."""
    script = (f'cat >/dev/null; for wait in 0 3 10; do sleep $wait; ids=$(docker ps -aq --filter label={LABEL}-run={RUN}); '
              '[ -z "$ids" ] || docker rm -f $ids; done')
    return subprocess.Popen(['/bin/sh', '-c', script], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def leftovers(job: str) -> None:
    """Containers of an earlier launcher of this job; called once, while holding the job's lock."""
    old = docker('ps', '-aq', '--filter', f'label={LABEL}={job}').stdout.split()
    if old:
        docker('rm', '-f', *old)


def running(name: str) -> bool:
    return docker('inspect', '-f', '{{.State.Running}}', name).stdout.strip() == 'true'


def mcp_config(name: str) -> dict:
    """One tool server, inside the container. ``photo`` because Claude Code reserves the name ``workspace``."""
    return {'mcpServers': {'photo': {'command': 'docker', 'args': ['exec', '-i', name, 'python', '/opt/sealed/server.py']}}}


# ------------------------------------------------ the job folder, read and written from outside
class Folder:
    """Files below one folder without ever following a link: the session could plant one that points at the PC."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _dir(self, parts: list[str], make: bool = False) -> int:
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        for part in parts:
            if part in ('', '.', '..'):
                os.close(fd)
                raise ValueError('bad path')
            if make:
                try:
                    os.mkdir(part, 0o777, dir_fd=fd)
                except FileExistsError:
                    pass
            try:
                deeper = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            finally:
                os.close(fd)
            fd = deeper
        return fd

    def read(self, path: str, limit: int = 80_000_000) -> bytes:
        *dirs, name = path.split('/')
        d = self._dir(dirs)
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=d)
        finally:
            os.close(d)
        with os.fdopen(fd, 'rb') as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f'{path} is not a file')
            if info.st_size > limit:
                raise ValueError(f'{path} is larger than {limit} bytes')
            return f.read(limit + 1)

    def write(self, path: str, data: bytes) -> None:
        *dirs, name = path.split('/')
        d = self._dir(dirs, make=True)
        try:
            part = f'.{secrets.token_hex(8)}.part'              # a new name each time, so nothing can wait under it
            fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_NONBLOCK, 0o666, dir_fd=d)
            with os.fdopen(fd, 'wb') as f:
                f.write(data)
            os.replace(part, name, src_dir_fd=d, dst_dir_fd=d)
        finally:
            os.close(d)

    def json(self, path: str, value) -> None:
        self.write(path, (json.dumps(value, indent=1) + '\n').encode())

    def names(self, path: str) -> list[str]:
        try:
            d = self._dir([p for p in path.split('/') if p])
        except OSError:
            return []
        try:
            return sorted(os.listdir(d))
        finally:
            os.close(d)

    def has(self, path: str) -> bool:
        *dirs, name = path.split('/')
        try:
            d = self._dir(dirs)
        except (OSError, ValueError):
            return False
        try:
            return stat.S_ISREG(os.stat(name, dir_fd=d, follow_symlinks=False).st_mode)
        except OSError:
            return False
        finally:
            os.close(d)
