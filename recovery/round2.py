"""Server-side role backup and restore. No credential files are created."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path('/workspace/hero')
P = ROOT / 'augmentation/seed006_pilot'
Q = P / 'production_round2'
REPO = 'HYHero/ecm2027-seed13'
BRANCH = 'augmentation-seed-006'
parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=['backup', 'restore'])
parser.add_argument('role', choices=['A', 'B'])
parser.add_argument('--revision')
args = parser.parse_args()
from huggingface_hub import HfApi, hf_hub_download
token = sys.stdin.readline().strip() or None
api = HfApi(token=token)
stage = ROOT / 'recovery-round2' / args.role
stage.mkdir(parents=True, exist_ok=True)
prefix = 'recovery/2026-12-16/' + args.role + '/'

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def publish(path, key):
    remote = prefix + key
    digest = sha(path)
    existing = api.get_paths_info(REPO,[remote],repo_type='dataset',revision=BRANCH)
    if not existing or not existing[0].lfs or existing[0].lfs.sha256 != digest:
        api.upload_file(path_or_fileobj=str(path),path_in_repo=remote,repo_id=REPO,repo_type='dataset',revision=BRANCH)
    info = api.get_paths_info(REPO,[remote],repo_type='dataset',revision=BRANCH)[0]
    assert info.size == path.stat().st_size
    if info.lfs:assert info.lfs.sha256 == digest
    else:assert info.blob_id==hashlib.sha1(b'blob '+str(info.size).encode()+b'\0'+path.read_bytes()).hexdigest()
    return dict(key=key,sha256=digest,bytes=info.size)

if args.mode == 'restore':
    assert args.revision, 'Pass the immutable revision in the GitHub receipt'
    def fetch(key):
        return Path(hf_hub_download(REPO,prefix+key,repo_type='dataset',revision=args.revision,token=token,cache_dir=stage/'cache'))
    receipt=json.loads(fetch('receipt.json').read_text())
    for entry in receipt['files']:
        source=fetch(entry['key'])
        assert sha(source)==entry['sha256']
        if entry['key']=='workspace.tar.gz':
            with tarfile.open(source) as archive:archive.extractall(ROOT,filter='data')
        else:
            import shutil
            target=ROOT/entry['key'];target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    assets=ROOT/'repo/robofinals/data/assets/Scene'
    for scene in (P/'wave5').glob('*/chamber.json'):
        for asset in assets.iterdir():
            link=scene.parent/asset.name
            if asset.is_dir() and not link.exists():link.symlink_to(asset,target_is_directory=True)
    if args.role=='A':
        from round2_weights import unpack
        unpack(ROOT)
    sys.exit(0)

assert not api.repo_info(REPO,repo_type='dataset',revision=BRANCH).private
entries=[]
if args.role=='A':
    from round2_weights import pack
    for run in sorted((ROOT/'training/runs').glob('*_baseline500/checkpoint-500')):
        for path in pack(ROOT,run,stage):
            entries.append(publish(path,str(path.relative_to(stage))))
# Finish the autonomous queue before sealing conversion manifests and case reports.
while True:
    state=json.loads((Q/'status.json').read_text())
    if state['phase']=='collection complete':break
    if subprocess.run(['tmux','has-session','-t','=hero_production_r2'],capture_output=True).returncode:raise RuntimeError('collection stopped before seal')
    time.sleep(15)
paths=set()
for pat in ['*/raw/*/case_*.json','*/raw/*/done.json','production_round2/status.json','production_round2/plan.json']:
    paths.update(P.glob(pat))
for pat in ['training/datasets/**/*','training/runs/*_baseline500/checkpoint-500/**/*.json','training/groot_model.ok']:
    for path in ROOT.glob(pat):
        if path.is_file() and path.resolve()==path and path.suffix in {'.json','.jsonl','.mp4','.parquet','.ok'}:
            paths.add(path)
# Retain raw accepted cases locally available but not verified in the public archive.
index=json.loads((P/'.archive_state/direct_published.json').read_text())
for camp in ['early_campaign','diverse_campaign','parallel_campaign']:
    for report in (P/camp/'raw').glob('*/case_*.json'):
        row=json.loads(report.read_text())
        raw=report.with_suffix('.h5')
        if row.get('accepted') and index.get(str(raw.relative_to(P)),{}).get('sha256')!=row.get('sha256'):
            if raw.exists():paths.add(raw)
            else:
                key='augmentation/seed006/'+row['split']+'/'+str(raw.relative_to(P))
                info=api.get_paths_info(REPO,[key],repo_type='dataset',revision=BRANCH)
                assert info and info[0].lfs.sha256==row['sha256'],str(raw)
archive=stage/'workspace.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
    for path in sorted(paths):tar.add(path,arcname=str(path.relative_to(ROOT)),recursive=False)
entries.append(publish(archive,'workspace.tar.gz'))
results={j:v for j,v in state['results'].items() if v}
receipt=dict(role=args.role,files=entries,results=results,conversion=state.get('conversion_returncodes'),pins={})
for name,folder in [('official',ROOT/'repo'),('IsaacLab',ROOT/'repo/.deps/IsaacLab'),('GR00T',ROOT/'training/Isaac-GR00T')]:
    if (folder/'.git').exists():receipt['pins'][name]=subprocess.check_output(['git','-C',str(folder),'rev-parse','HEAD'],text=True).strip()
local=stage/'receipt.json';local.write_text(json.dumps(receipt,indent=2))
commit=api.upload_file(path_or_fileobj=str(local),path_in_repo=prefix+'receipt.json',repo_id=REPO,repo_type='dataset',revision=BRANCH).oid
receipt['revision']=commit;local.write_text(json.dumps(receipt,indent=2))
print('VERIFIED',args.role,commit,flush=True)
