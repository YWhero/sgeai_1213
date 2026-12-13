"""Transfer completed volumes to this repository's draft release from hosted runners."""
import hashlib
import json
import os
import pathlib
import re
import subprocess
import tempfile
import time
config=json.loads(os.environ.pop('ORIGIN_CONFIG'))
layer=os.environ['LAYER']
assert layer in ('history','latest','finish')
shard=int(os.environ['SHARD'])
tag='hero-workspace-2026-12-13'
repo=os.environ['GITHUB_REPOSITORY']
def fetch(endpoint,path):
    with open(path,'wb') as stream:
        result=subprocess.run(['curl','-kfSs','--pinnedpubkey','sha256//'+config['pin'],
            '--connect-timeout','15','--max-time','420','--retry','2','-H','Authorization: Bearer '+config['key'],
            config['url']+'/'+endpoint],stdout=stream,stderr=subprocess.DEVNULL)
    return result.returncode==0
def gh(*args):
    return subprocess.check_output(['gh',*args],text=True)
def assets():
    rid=gh('release','view',tag,'--repo',repo,'--json','databaseId','-q','.databaseId').strip()
    pages=json.loads(gh('api','--paginate','--slurp',f'repos/{repo}/releases/{rid}/assets?per_page=100'))
    return {a['name']:a for page in pages for a in page}
with tempfile.TemporaryDirectory() as td:
    root=pathlib.Path(td)
    for _ in range(160):
        if fetch('index/'+layer,root/'list'):break
        time.sleep(12)
    else:raise RuntimeError('Timed out waiting for snapshot index')
    rows=json.loads((root/'list').read_text())
    remote=assets()
    for i,row in enumerate(rows):
        if i%8!=shard:continue
        name=row['name'];assert re.fullmatch(r'[a-z0-9_.-]+',name)
        target=root/name;expected='sha256:'+row['sha256']
        if remote.get(name,{}).get('digest')==expected:continue
        for attempt in range(4):
            if fetch('file/'+name,target) and hashlib.file_digest(target.open('rb'),'sha256').hexdigest()==row['sha256']:break
            time.sleep(4)
        else:raise RuntimeError('Snapshot checksum failed for '+name)
        for attempt in range(4):
            if subprocess.call(['gh','release','upload',tag,str(target),'--repo',repo])==0:break
            if assets().get(name,{}).get('digest')==expected:break
            time.sleep(6)
        if assets().get(name,{}).get('digest')!=expected:raise RuntimeError('Release checksum failed for '+name)
        print('Verified',name,row['size'],flush=True);target.unlink()