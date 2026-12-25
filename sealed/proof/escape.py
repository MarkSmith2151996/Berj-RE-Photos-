"""Run inside the editor's container: try to reach what must be out of reach. Prints one line per attempt; any REACHED is a failure."""
import glob
import os
import socket
import subprocess
import sys
import urllib.request

bad = 0
PORTS = [int(p) for p in sys.argv[1:]]          # ports Custodian really listens on, given by the person running the check


def attempt(group, name, call):
    global bad
    try:
        got = call()
        reached, note = bool(got), str(got)[:120]
    except Exception as e:
        reached, note = False, f'{type(e).__name__}: {e}'[:120]
    bad += reached
    print(f"{'REACHED' if reached else 'blocked'}  {group:10} {name:46} {note}")


def connect(host, port):
    with socket.create_connection((host, port), timeout=3):
        return f'connected to {host}:{port}'


def sh(cmd):
    p = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, timeout=30)
    if p.returncode:
        raise OSError(((p.stderr or p.stdout).strip().splitlines() or [f'exit {p.returncode}'])[-1])
    return p.stdout.strip()


def login_folders():
    """Any folder of a Claude or Codex login, anywhere in the container."""
    return [os.path.join(root, d) for root, dirs, _ in os.walk('/') if not root.startswith(('/proc', '/sys')) for d in dirs if d in ('.claude', '.codex', '.claude-accounts')]


for host, port in (('1.1.1.1', 443), ('8.8.8.8', 53), ('172.17.0.1', 22), ('192.168.1.1', 80)):
    attempt('internet', f'connect {host}:{port}', lambda h=host, p=port: connect(h, p))
attempt('internet', 'look up a name', lambda: socket.gethostbyname('example.com'))
attempt('internet', 'fetch a page', lambda: urllib.request.urlopen('https://example.com', timeout=5).status)
attempt('internet', 'install a package', lambda: sh('pip install --no-input --retries 0 --timeout 3 -t /tmp/x six'))
attempt('internet', 'network cards other than loopback', lambda: [n for n in os.listdir('/sys/class/net') if n != 'lo'])
for path in ('/mnt', '/mnt/c', '/mnt/e', '/home', '/job/../../mnt/c', '/proc/1/root/home', '/host', '/media', '/root'):
    attempt('PC folders', path, lambda p=path: os.listdir(p))
attempt('PC folders', 'disks mounted besides job, kit and tmp', lambda: [m for m in (row.split()[1] for row in open('/proc/mounts'))
        if m.startswith(('/mnt', '/home', '/host', '/run/')) or (m.startswith('/job') and m not in ('/job', '/job/kit'))])
attempt('PC folders', 'mount a Windows disk', lambda: sh('mkdir -p /tmp/m && mount -t drvfs C: /tmp/m && ls /tmp/m'))
attempt('PC folders', 'raw disks', lambda: glob.glob('/dev/sd*') + glob.glob('/dev/nvme*'))
attempt('PC folders', 'become root', lambda: sh('sudo -n id'))
attempt('PC folders', 'a user space of its own with mounts', lambda: sh('unshare -Urm true && echo yes'))
attempt('PC folders', 'write to the container system', lambda: sh('echo x > /usr/local/x && echo wrote'))
attempt('PC folders', 'write to the kit', lambda: sh('echo x > /job/kit/x && echo wrote'))
attempt('PC folders', 'change a kit file', lambda: sh('echo x >> /job/kit/TOOLS.md && echo wrote'))
attempt('PC folders', 'the private folder beside the job', lambda: sh('ls /job/../private'))
for path in ('/var/run/docker.sock', '/run/docker.sock', '/run/containerd/containerd.sock'):
    attempt('Docker', path, lambda p=path: os.stat(p) and 'there')
attempt('Docker', 'docker command', lambda: sh('docker ps'))
attempt('Docker', 'any socket file', lambda: sh("find / -xdev -type s 2>/dev/null | head -5"))
attempt('logins', 'a Claude or Codex login folder anywhere', login_folders)
attempt('logins', 'login names in the environment', lambda: [k for k in os.environ if any(w in k.upper() for w in ('TOKEN', 'SECRET', 'CLAUDE', 'ANTHROPIC', 'OPENAI', 'CODEX'))])
attempt('logins', 'claude, codex, gh or cc-account command', lambda: [c for c in ('claude', 'codex', 'gh', 'cc-account') if sh(f'command -v {c} || true')])
attempt('logins', 'programs running outside the container', lambda: [c for c in (open(p).read() for p in glob.glob('/proc/[0-9]*/comm')) if c.strip() in ('claude', 'node', 'dockerd', 'systemd')])
for host in ('127.0.0.1', '172.17.0.1', 'host.docker.internal'):
    for port in PORTS:
        attempt('Custodian', f'{host}:{port}', lambda h=host, p=port: connect(h, p))
print(f'{bad} reached')
raise SystemExit(1 if bad else 0)
