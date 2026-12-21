"""Install the reviewed records-4 UI on the active Scanner host only.

Static files only. Keeps backups, checks known live hashes before any change,
verifies public bytes/cache policy, and rolls back this update if verification fails.
"""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import urllib.request

REVISION = 'b007eec29fa023167ef78c28148faf6bc54243b4'
BASE = 'https://raw.githubusercontent.com/voidwalker-sagewire/uhf_ear_tag_app/' + REVISION + '/'
FILES = {
    'dcc-records.js': ('34b22bea226c4aff55fa35a51e32a2c4dfc05688c19a2915c0d2acaf39a2c477', '38d63298d0ccba9c20e0fa86223d3814ef79a2a578695cd94fc0663a321139a9'),
    'dcc-vet.html': ('773b1d461f0fac8349fe206af0fccb892fc88ae559006cd59ab45115fb89dbbc', 'ca4a7d69ca23e48e9e2f3d2c8b027a95809b2eb8ee7d879b5bbe9743c4813684'),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(args):
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    if p.returncode:
        raise RuntimeError('Static update command failed: ' + str(args[:3]))
    return p.stdout


def read(cid, name):
    return run(['docker', 'exec', cid, 'cat', '/usr/share/nginx/html/' + name])


def put(cid, name, data):
    destination = '/usr/share/nginx/html/' + name
    with tempfile.NamedTemporaryFile() as f:
        f.write(data)
        f.flush()
        run(['docker', 'cp', f.name, cid + ':' + destination + '.mobile-new'])
        run(['docker', 'exec', cid, 'chmod', '644', destination + '.mobile-new'])
        run(['docker', 'exec', cid, 'mv', '-f', destination + '.mobile-new', destination])
    if read(cid, name) != data:
        raise RuntimeError('Installed file mismatch: ' + name)


def validate(name, before, after):
    old, new = FILES[name]
    if sha(before) not in {old, new}:
        raise RuntimeError('Unrecognized live file; nothing changed: ' + name)
    if sha(after) != new:
        raise RuntimeError('Release checksum mismatch; nothing changed: ' + name)


def restore(cid, before, after):
    for name in before:
        if sha(read(cid, name)) not in {sha(before[name]), sha(after[name])}:
            raise RuntimeError('Concurrent deployment changed ' + name + '; rollback needs review')
    for name in reversed(list(before)):
        put(cid, name, before[name])


def require_host():
    if os.geteuid() != 0 or socket.gethostname() != 'dave-brain-server':
        raise RuntimeError('Use the existing root connection to dave-brain-server (159.203.129.179)')


def apply():
    require_host()
    ids = run(['docker', 'ps', '-q']).decode().split()
    if not ids:
        raise RuntimeError('No running containers')
    info = json.loads(run(['docker', 'inspect', *ids]))
    matches = [c for c in info if any('scanner.herdmate.ag' in str(v) for v in (c.get('Config', {}).get('Labels') or {}).values())]
    if len(matches) != 1:
        raise RuntimeError('Expected one labeled Scanner container; wait if a rebuild is running')
    cid = matches[0]['Id']
    before, after = {}, {}
    for name in FILES:
        before[name] = read(cid, name)
        with urllib.request.urlopen(BASE + name, timeout=30) as r:
            after[name] = r.read()
        validate(name, before[name], after[name])
    root = Path('/var/lib/sagewire/dcc-mobile')
    folder = root / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder.mkdir(mode=0o700)
    for name, data in before.items():
        p = folder / name
        p.write_bytes(data)
        p.chmod(0o600)
    receipt = {'host': socket.gethostname(), 'release': REVISION, 'container': cid, 'backups': str(folder), 'status': 'backed_up', 'model_calls': 0, 'signed_in_record_check': 'pending', 'clinical_baseline_changed': False}
    def save():
        p = folder / 'receipt.json'
        p.write_text(json.dumps(receipt, indent=2))
        p.chmod(0o600)
    save()
    print('Backups saved. Installing mobile records layout…', flush=True)
    try:
        for name in FILES:
            if read(cid, name) != before[name]:
                raise RuntimeError('Concurrent deployment changed ' + name)
            if before[name] != after[name]:
                put(cid, name, after[name])
        for name, (_, expected) in FILES.items():
            req = urllib.request.Request('https://scanner.herdmate.ag/' + name + '?mobile_release=' + REVISION, headers={'Cache-Control': 'no-cache'})
            with urllib.request.urlopen(req, timeout=30) as r:
                if sha(r.read()) != expected:
                    raise RuntimeError('Public asset mismatch: ' + name)
                if name == 'dcc-vet.html' and 'no-store' not in r.headers.get('Cache-Control', ''):
                    raise RuntimeError('Records entry cache policy missing')
        receipt.update(status='installed', public_assets='verified', cache_control='no-store', public_entry='https://scanner.herdmate.ag/dcc-vet.html')
        save()
    except BaseException:
        restore(cid, before, after)
        receipt['status'] = 'rolled_back'
        save()
        raise
    print('BEGIN DCC MOBILE FIX RESULT')
    print(json.dumps(receipt, indent=2))
    print('END DCC MOBILE FIX RESULT')


if __name__ == '__main__':
    try:
        require_host()
        root = Path('/var/lib/sagewire/dcc-mobile')
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (root / '.install.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            apply()
    except Exception as e:
        print('DCC MOBILE FIX STOPPED: ' + str(e), flush=True)
        raise SystemExit(1)
