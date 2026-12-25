"""Hard-link byte-identical final and numbered weight shards once a run is closed."""
import hashlib,json,os,time
from pathlib import Path
from functools import lru_cache
base=Path('/workspace/hero/training/runs')
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').digest()
def compact(run):
    steps=json.loads((run/'done.json').read_text())['steps']
    saved=0
    for target in run.glob('*.safetensors'):
        source=run/f'checkpoint-{steps}'/target.name
        if not source.is_file() or target.samefile(source):continue
        if target.stat().st_size!=source.stat().st_size or digest(target)!=digest(source):continue
        tmp=target.with_suffix('.link')
        if tmp.exists():tmp.unlink()
        os.link(source,tmp);os.replace(tmp,target);saved+=source.stat().st_size
    print(run.name,saved,flush=True)
done=set()
while len(done)<4:
    for p in base.glob('*/done.json'):
        run=p.parent
        if run.name not in done:compact(run);done.add(run.name)
    time.sleep(30)
