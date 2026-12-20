"""Run on the authenticated laptop. Transfer immutable pilot archives directly from GPU to HF."""
import argparse
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from tempfile import gettempdir
from urllib.parse import urlsplit

import httpx
from huggingface_hub import HfApi,get_token
from huggingface_hub.lfs import LFS_HEADERS,UploadInfo,post_lfs_batch_info

args=argparse.ArgumentParser()
args.add_argument('host')
args.add_argument('port',type=int)
opt=args.parse_args()
assert re.fullmatch(r'[a-zA-Z0-9.@-]+',opt.host) and not opt.host.startswith('-')
repo='HYHero/ecm2027-seed13'
branch='augmentation-seed-006'
prefix='augmentation/seed006/campaign1220'
token=get_token()
assert token
api=HfApi(token=token)
with subprocess.Popen(['ssh','-T','-a','-o','ClearAllForwardings=yes','-o','BatchMode=yes','-o','ConnectTimeout=20','-o','ServerAliveInterval=25','-o','ServerAliveCountMax=3','-p',str(opt.port),opt.host,
                       'python3 -u /workspace/hero/campaign1220/dec20/transfer.py'],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as ssh:
    try:
        snapshot=json.loads(ssh.stdout.readline())
        paths=[f'{prefix}/{kind}/{uid}.{ext}' for uid in snapshot['rows']
               for kind,ext in [('rollouts','tar'),('reports','json')]]
        known={}
        for i in range(0,len(paths),80):
            known.update({v.path:v for v in api.get_paths_info(repo,paths[i:i+80],repo_type='dataset',revision=branch)})
        for uid,row in sorted(snapshot['rows'].items(),key=lambda item:(not item[1]['accepted'],item[0])):
            assert re.fullmatch('[A-Za-z0-9_]+',uid)
            sha=row['sha256']
            size=row['bytes']
            path=f'{prefix}/rollouts/{uid}.tar'
            old=known.get(path)
            if old:
                assert old.size==size and old.lfs.sha256==sha
            manifest_path=f'{prefix}/reports/{uid}.json'
            manifest=snapshot['manifests'][uid]
            encoded=json.dumps(dict(archive=row,manifest=manifest),indent=2).encode()
            if old:
                if manifest_path not in known:
                    api.upload_file(path_or_fileobj=encoded,path_in_repo=manifest_path,repo_id=repo,repo_type='dataset',revision=branch)
                continue
            acts,errors,_=post_lfs_batch_info([UploadInfo(size=size,sha256=bytes.fromhex(sha),sample=b'')],token,'dataset',repo,revision=branch,transfers=['multipart','basic'])
            assert not errors and acts[0]['oid']==sha
            if acts[0].get('actions'):
                u=acts[0]['actions']['upload']
                hdr=u.get('header') or {}
                urls={k:v for k,v in hdr.items() if k.isdigit()} or {'1':u['href']}
                ssh.stdin.write(json.dumps(dict(uid=uid,urls=urls,chunk_size=int(hdr.get('chunk_size',size))))+'\n')
                ssh.stdin.flush()
                parts=json.loads(ssh.stdout.readline())
                if 'chunk_size' in hdr:
                    assert urlsplit(u['href']).hostname=='huggingface.co'
                    response=httpx.post(u['href'],headers=LFS_HEADERS,json={'oid':sha,'parts':parts},timeout=240)
                    assert response.is_success,response.status_code
            body=[dict(key='header',value=dict(summary='Archive validated 5090 pilot result '+uid,description='')),
                  dict(key='lfsFile',value=dict(path=path,algo='sha256',oid=sha,size=size))]
            response=httpx.post(f'https://huggingface.co/api/datasets/{repo}/commit/{branch}',content='\n'.join(map(json.dumps,body)).encode(),
                                headers={'Authorization':'Bearer '+token,'Content-Type':'application/x-ndjson'},timeout=240)
            assert response.is_success,response.status_code
            rev=response.json()['commitOid']
            uploaded=api.get_paths_info(repo,[path],repo_type='dataset',revision=rev,token=False)[0]
            assert uploaded.size==size and uploaded.lfs.sha256==sha
            api.upload_file(path_or_fileobj=encoded,path_in_repo=manifest_path,repo_id=repo,repo_type='dataset',revision=branch)
            print(uid,rev,flush=True)
        day=snapshot.get('day')
        if day:
            bucket=int(datetime.fromisoformat(day['time']).timestamp())//900
            checkpoint=Path(gettempdir())/'hero-c1220-day21-published.json'
            mark=[bucket,day['complete']]
            if not checkpoint.exists() or json.loads(checkpoint.read_text())!=mark:
                api.upload_file(path_or_fileobj=json.dumps(day,indent=2).encode(),path_in_repo=prefix+'/day21-status.json',
                                repo_id=repo,repo_type='dataset',revision=branch,commit_message='Update continuous collection status')
                checkpoint.write_text(json.dumps(mark))
    finally:
        ssh.stdin.close()
print('CAMPAIGN_ACTIVE' if snapshot['active'] else 'CAMPAIGN_IDLE',flush=True)
