"""Publish experiment evidence and physically qualified captures using laptop credentials."""
import hashlib,io,json,re,subprocess,sys,time
from huggingface_hub import HfApi,CommitOperationAdd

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
    if not any(d.name.startswith(t) for t in ('dock-repair4','dock-retarget5','dock-evidence6','dock-ablation','dock-phase-extract','dock-carry-reconnect','dock-load-brake','dock-vla450','dock-correction')):continue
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
    if prior and prior[0].lfs and prior[0].lfs.sha256==sha:
        seen[name]=sha;return
    commit=api.create_commit(repo,repo_type='dataset',revision=branch,operations=[
        CommitOperationAdd(path_in_repo=path,path_or_fileobj=io.BytesIO(raw))],commit_message='Record extraction intervention '+name)
    check=api.get_paths_info(repo,[path],repo_type='dataset',revision=commit.oid,token=False)[0]
    assert check.size==len(raw)
    if check.lfs:assert check.lfs.sha256==sha
    else:assert check.blob_id==hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    seen[name]=sha;print(name,commit.oid,flush=True)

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
            raw=read('/workspace/hero/results/'+name+'/extraction.h5');assert len(raw)==size
            publish(file,raw)
    except Exception as exc:print(type(exc).__name__,str(exc)[:200],flush=True)
    time.sleep(180)
