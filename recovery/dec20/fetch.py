import concurrent.futures,hashlib,json,subprocess
from pathlib import Path
from urllib.parse import quote
from huggingface_hub import HfApi
root=Path('/workspace/hero/campaign1220/reference');repo='HYHero/ecm2027-seed13';rev='936e9f0908d7304b2e64fd1d8951ef76183d213a'
case='train_d__wipe_left_back_right_resume17priority03/case_31204'
prefix='augmentation/seed006/'
names=[prefix+'metadata/diverse_campaign/raw/'+case+'.json',prefix+'metadata/diverse_campaign/wall_connections/'+case+'.npz',prefix+'train/diverse_campaign/raw/'+case+'.h5',prefix+'train/wave2/floor/reverse3.h5',prefix+'metadata/wave2/floor/reopened_clips.json']
api=HfApi(token=False)
items=api.get_paths_info(repo,names,revision=rev,repo_type='dataset')
assert len(items)==len(names)
def fetch(item):
 p=root/Path(item.path).name
 subprocess.run(['curl','-fsSL','--retry','4','-o',str(p)+'.partial','https://huggingface.co/datasets/'+repo+'/resolve/'+rev+'/'+quote(item.path)],check=True)
 tmp=Path(str(p)+'.partial');assert tmp.stat().st_size==item.size
 with tmp.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
 if item.lfs:assert sha==item.lfs.sha256
 else:assert hashlib.sha1(b'blob '+str(item.size).encode()+b'\0'+tmp.read_bytes()).hexdigest()==item.blob_id
 tmp.replace(p);return dict(path=item.path,sha256=sha,size=item.size)
with concurrent.futures.ThreadPoolExecutor(3) as ex: entries=list(ex.map(fetch,items))
import h5py,numpy as np
report=json.loads((root/'case_31204.json').read_text())
assert report['accepted'] and report['face_clips']['connected_training_pass']
assert entries[[i['path'] for i in entries].index(names[2])]['sha256']==report['sha256']
with h5py.File(root/'case_31204.h5') as f, np.load(root/'case_31204.npz',allow_pickle=False) as trace:
 print('trace',trace.files,'h5',list(f),flush=True)
 for k in set(trace.files).intersection(f['wall_trace']):
  if k!='segment':assert np.array_equal(trace[k],f['wall_trace'][k][:])
 assert all(g['actions'].shape[1]==19 and len(g['obs'])==9 for g in f['data'].values())
with h5py.File(root/'reverse3.h5') as f:print('floor',f['data/demo_0/actions'].shape,flush=True)
(root/'verified.json').write_text(json.dumps(dict(revision=rev,files=entries),indent=2))
