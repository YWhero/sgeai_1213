"""Publish experiment evidence and physically qualified captures using laptop credentials."""
import hashlib,io,json,re,subprocess,sys,time
from huggingface_hub import HfApi,CommitOperationAdd
from huggingface_hub import get_token
from huggingface_hub.lfs import UploadInfo,post_lfs_batch_info,LFS_HEADERS
import httpx
from urllib.parse import urlsplit

host,port=sys.argv[1:3]
assert re.fullmatch('[a-zA-Z0-9@.-]+',host) and port.isdecimal()
ssh=['ssh','-T','-a','-o','ClearAllForwardings=yes','-o','BatchMode=yes','-o','ConnectTimeout=12','-p',port,host]
repo='HYHero/ecm2027-seed13';branch='augmentation-seed-006';prefix='augmentation/seed006/dec27/'
api=HfApi();seen={}
remote="""
import json,pathlib
p=pathlib.Path('/workspace/hero/results')
data={}
for d in sorted(p.glob('dock-*')):
    if not any(d.name.startswith(t) for t in ('dock-repair4','dock-retarget5','dock-evidence','dock-ablation','dock-phase-extract','dock-carry-reconnect','dock-load-brake','dock-vla450','dock-correction','dock-through-')):continue
    scores=list(d.glob('episodes/**/score.json'))
    if not scores:continue
    s=json.loads(scores[-1].read_text())
    out={'score':s.get('process_score'),'points':s.get('points'),'sim_time_s':s.get('episode_sim_time_s')}
    for f in ('carry-report','controller','experiment'):
        if (d/(f+'.json')).is_file():out[f]=json.loads((d/(f+'.json')).read_text())
    out['capture_bytes']=(d/'extraction.h5').stat().st_size if (d/'extraction.h5').is_file() else 0
    data[d.name]=out
print(json.dumps(data,sort_keys=True))
"""

def read(path):
    assert re.fullmatch(r'/workspace/hero/[a-zA-Z0-9_./-]+',path) and '..' not in path
    return subprocess.check_output(ssh+['cat '+path],timeout=300)

def publish(name,raw):
    sha=hashlib.sha256(raw).hexdigest()
    if seen.get(name)==sha:return
    path=prefix+name
    prior=api.get_paths_info(repo,[path],repo_type='dataset',revision=branch,token=False)
    git_blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    if prior and ((prior[0].lfs and prior[0].lfs.sha256==sha) or prior[0].blob_id==git_blob):
        seen[name]=sha;return
    commit=api.create_commit(repo,repo_type='dataset',revision=branch,operations=[
        CommitOperationAdd(path_in_repo=path,path_or_fileobj=io.BytesIO(raw))],commit_message='Record extraction intervention '+name)
    check=api.get_paths_info(repo,[path],repo_type='dataset',revision=commit.oid,token=False)[0]
    assert check.size==len(raw)
    if check.lfs:assert check.lfs.sha256==sha
    else:assert check.blob_id==git_blob
    seen[name]=sha;print(name,commit.oid,flush=True)

def publish_capture(name,run,size):
    assert re.fullmatch(r'dock-[A-Za-z0-9_-]+',run)
    source='/workspace/hero/results/'+run+'/extraction.h5'
    sha=subprocess.check_output(ssh+['sha256sum '+source],text=True,timeout=60).split()[0]
    path=prefix+name
    present=api.get_paths_info(repo,[path],repo_type='dataset',revision=branch,token=False)
    if present and present[0].lfs and present[0].lfs.sha256==sha:seen[name]=sha;return
    token=get_token()
    items,errors,_=post_lfs_batch_info([UploadInfo(size=size,sha256=bytes.fromhex(sha),sample=b'')],token,'dataset',repo,revision=branch,transfers=['multipart','basic'])
    if errors or items[0]['oid']!=sha:raise RuntimeError('LFS registration failed')
    upload=items[0].get('actions',{}).get('upload')
    if upload:
        header=upload.get('header',{})
        urls={n:u for n,u in header.items() if n.isdigit()} or {'1':upload['href']}
        body={'urls':urls,'chunk':int(header.get('chunk_size',size)),'size':size}
        script="""import json,sys,urllib.request
from urllib.parse import urlsplit
p=json.loads(sys.stdin.readline());parts=[]
with open(sys.argv[1],'rb') as f:
 for n,url in sorted(p['urls'].items(),key=lambda it:int(it[0])):
  h=urlsplit(url);assert h.scheme=='https' and h.hostname.endswith(('.amazonaws.com','.hf.co','.huggingface.co'))
  with urllib.request.urlopen(urllib.request.Request(url,data=f.read(p['chunk']),method='PUT'),timeout=240) as resp:parts.append(dict(partNumber=int(n),etag=resp.headers['ETag']))
 assert f.tell()==p['size']
print(json.dumps(parts))"""
        import shlex
        cmd='python3 -c '+shlex.quote(script)+' '+source
        parts=json.loads(subprocess.check_output(ssh+[cmd],input=json.dumps(body)+'\n',text=True,timeout=1200))
        if 'chunk_size' in header:
            assert urlsplit(upload['href']).hostname=='huggingface.co'
            httpx.post(upload['href'],headers=LFS_HEADERS,json={'oid':sha,'parts':parts},timeout=240).raise_for_status()
    entries=[dict(key='header',value={'summary':'Record verified extraction '+run}),dict(key='lfsFile',value=dict(path=path,algo='sha256',oid=sha,size=size))]
    reply=httpx.post(f'https://huggingface.co/api/datasets/{repo}/commit/{branch}',content='\n'.join(map(json.dumps,entries)).encode(),headers={'Authorization':'Bearer '+token,'Content-Type':'application/x-ndjson'},timeout=120)
    reply.raise_for_status();oid=reply.json()['commitOid']
    verified=api.get_paths_info(repo,[path],repo_type='dataset',revision=oid,token=False)[0]
    assert verified.size==size and verified.lfs.sha256==sha
    seen[name]=sha;print(name,oid,flush=True)

if '--downstream' in sys.argv:
    scan="""
import json,pathlib
root=pathlib.Path('/workspace/hero')
data={}
for folder,pattern in [('results','dock-through-*'),('tmp/debug-results','dock-debug-post-*')]:
    for d in sorted((root/folder).glob(pattern)):
        score=next(d.glob('episodes/**/score.json'),None)
        report=d/'downstream-report.json'
        live=next(d.glob('episodes/**/events.jsonl'),None)
        if not score and (folder.startswith('tmp') or not live):continue
        row=json.loads(report.read_text()) if report.is_file() else {}
        row['isolated_suffix']=folder.startswith('tmp')
        row['finished']=bool(score)
        if not row['isolated_suffix']:
            if score:
                s=json.loads(score.read_text());row.update(score=s['process_score'],points=s['points'])
            else:
                with live.open() as f:
                    lines=[line for line in f if '"type": "score_point"' in line and line.endswith(chr(10))]
                row['awarded_points']=list(dict.fromkeys(json.loads(line)['point'] for line in lines))
                row['score_so_far']=len(row['awarded_points'])
        if (d/'experiment.json').exists():row['settings']=json.loads((d/'experiment.json').read_text())
        data[d.name]=row
print(json.dumps(data,sort_keys=True,indent=2))
"""
    while True:
        try:
            raw=subprocess.check_output(ssh+['python3 -'],input=scan.encode(),timeout=90)
            if json.loads(raw):publish('downstream.json',raw)
        except Exception as exc:print(type(exc).__name__,str(exc)[:160],flush=True)
        time.sleep(180)

while True:
    try:
        for name in ('audit.json','phase_visual.npz','handoff_templates.npz'):
            if name not in seen:publish(name,read('/workspace/hero/training/extract-adapter/'+name))
        data=json.loads(subprocess.check_output(ssh+['python3 -'],input=remote.encode(),timeout=90))
        publish('results.json',json.dumps(data,indent=2,sort_keys=True).encode())
        for name,row in data.items():
            size=row['capture_bytes'];m=row.get('carry-report',{})
            if not (0<size<250*2**20 and m.get('extract_and_carry_verified')):continue
            level='tray_stable' if m.get('tray_credit') and m.get('post_release_stable') else 'extract_and_carry'
            file='captures/'+level+'/'+name+'.h5'
            if file in seen:continue
            publish_capture(file,name,size)
    except Exception as exc:print(type(exc).__name__,str(exc)[:200],flush=True)
    time.sleep(180)
