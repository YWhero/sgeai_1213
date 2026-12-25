from pathlib import Path
import json,time,requests
from huggingface_hub import HfApi
root=Path('/workspace/hero/training/snapshots/reports');repo='HYHero/ecm2027-seed13';rev='903462020a3ce97ece75d24382e446bcaf662e6c'
rows=list(HfApi(token=False).list_repo_tree(repo,path_in_repo='augmentation/seed006/campaign1220/reports',revision=rev,repo_type='dataset'))
for v in rows:
 p=root/Path(v.path).name
 if p.exists():continue
 for attempt in range(8):
  r=requests.get(f'https://huggingface.co/datasets/{repo}/raw/{rev}/{v.path}',timeout=45)
  if r.ok:break
  time.sleep(65 if r.status_code==429 else 4)
 r.raise_for_status();j=r.json();assert 'manifest' in j
 t=p.with_suffix('.part');t.write_bytes(r.content);t.replace(p)
print('reports',len(rows),flush=True)
