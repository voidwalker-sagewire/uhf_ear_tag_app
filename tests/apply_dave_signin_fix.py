"""Hash-checked static-page update on the two inspected Scanner containers.

No API restarts, credentials, model calls, animal writes or sharing changes.
Retains private host-side backups and restores this host on a failed stage.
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

REVISION = 'b0f57808cbf40f8d2cb90f83edb80a9daf306d83'
BASE = 'https://raw.githubusercontent.com/voidwalker-sagewire/uhf_ear_tag_app/' + REVISION + '/'
# Install the script and callback before exposing the new sign-in button.
FILES = {
 'dcc-records.js': ('7cbf304f0e9e6094a5d632f6fc54650c6c140d504c9481d78c904f080c448e48','34b22bea226c4aff55fa35a51e32a2c4dfc05688c19a2915c0d2acaf39a2c477'),
 'index.html': ('09471eb745ea75276b62b0bc522bd54d896a534e2c4ef4677aea2f9a8e03c199','66a0ee15259cfa0d0b5b1685471ec60c8223e3953e47089cfca6e1c60d2b0b7a'),
 'gateway.html': ('96a3ebf8f2a5479e767461331f6f4d68c665e0dc1bbd9087741bbbf3d88fc0f9','f57d3a77021812481c26cd738062190f0e8820bf010ed911e492d0acb3d0556a'),
 'vet.html': ('b951cce0032c801629bbd5b78c237012d50b05640271a92a27c30bc5484c35e6','7de6522976e9dafa6bb13dcd2be98e67ab61a4c08be6bdb6b4017329be94fc9c')
}


def sha(data): return hashlib.sha256(data).hexdigest()


def run(args):
    p = subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=25)
    if p.returncode: raise RuntimeError('Static update command failed: '+str(args[:3]))
    return p.stdout


def read(cid,name): return run(['docker','exec',cid,'cat','/usr/share/nginx/html/'+name])


def put(cid,name,data):
    destination='/usr/share/nginx/html/'+name
    with tempfile.NamedTemporaryFile() as f:
        f.write(data);f.flush()
        run(['docker','cp',f.name,cid+':'+destination+'.signin-new'])
        run(['docker','exec',cid,'chmod','644',destination+'.signin-new'])
        run(['docker','exec',cid,'mv','-f',destination+'.signin-new',destination])
    if read(cid,name)!=data: raise RuntimeError('Installed file mismatch: '+name)


def restore(cid,before,after):
    for name in before:
        if sha(read(cid,name)) not in {sha(before[name]),sha(after[name])}:
            raise RuntimeError('Concurrent deployment changed '+name+'; rollback needs review')
    for name in reversed(list(before)): put(cid,name,before[name])


def apply():
    host=socket.gethostname()
    if os.geteuid()!=0 or host not in ('dave-brain-server','piper-tts'):
        raise RuntimeError('Use the existing root connection to an inspected host')
    ids=run(['docker','ps','-q']).decode().split()
    if not ids: raise RuntimeError('No running containers')
    info=json.loads(run(['docker','inspect',*ids]))
    matches=[c for c in info if any('scanner.herdmate.ag' in str(v) for v in (c.get('Config',{}).get('Labels') or {}).values())]
    if len(matches)!=1: raise RuntimeError('Expected one labeled Scanner container; wait if a rebuild is running')
    cid=matches[0]['Id'];before={};after={}
    for name,(old,new) in FILES.items():
        before[name]=read(cid,name)
        if sha(before[name]) not in {old,new}: raise RuntimeError('Unrecognized live file; nothing changed: '+name)
        with urllib.request.urlopen(BASE+name,timeout=30) as r: after[name]=r.read()
        if sha(after[name])!=new: raise RuntimeError('Release checksum mismatch; nothing changed: '+name)
    root=Path('/var/lib/sagewire/dave-signin');root.mkdir(parents=True,exist_ok=True,mode=0o700)
    folder=root/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder.mkdir(mode=0o700)
    for name,data in before.items():
        p=folder/name;p.write_bytes(data);p.chmod(0o600)
    receipt={'host':host,'release':REVISION,'container':cid,'backups':str(folder),'status':'backed_up','model_calls':0}
    def save():
        p=folder/'receipt.json';p.write_text(json.dumps(receipt,indent=2));p.chmod(0o600)
    save()
    try:
        for name in FILES:
            if before[name]!=after[name]: put(cid,name,after[name])
        if host=='piper-tts':
            for name,(_,expected) in FILES.items():
                url='https://scanner.herdmate.ag/'+name+'?signin_release='+REVISION
                req=urllib.request.Request(url,headers={'Cache-Control':'no-cache'})
                with urllib.request.urlopen(req,timeout=20) as r:
                    if sha(r.read())!=expected: raise RuntimeError('Public asset mismatch: '+name)
            receipt['public_assets']='verified'
        receipt['status']='installed';save()
    except BaseException:
        restore(cid,before,after);receipt['status']='rolled_back';save();raise
    print('BEGIN DAVE SIGN-IN FIX RESULT')
    print(json.dumps(receipt,indent=2))
    print('END DAVE SIGN-IN FIX RESULT')


if __name__=='__main__':
    try:
        if os.geteuid()!=0 or socket.gethostname() not in ('dave-brain-server','piper-tts'):
            raise RuntimeError('Use the existing root connection to an inspected host')
        lock_root=Path('/var/lib/sagewire/dave-signin');lock_root.mkdir(parents=True,exist_ok=True,mode=0o700)
        with (lock_root/'.install.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            apply()
    except Exception as e:
        print('SIGN-IN FIX STOPPED: '+str(e),flush=True)
        raise SystemExit(1)
