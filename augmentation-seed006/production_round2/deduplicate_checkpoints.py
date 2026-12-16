"""Replace byte-identical final/checkpoint weight copies with hardlinks."""
import hashlib,json,os,time
from pathlib import Path
T=Path('/workspace/hero/training');records=[]
for name in ['extract_old_part','pick_sponge']:
    run=T/'runs'/(name+'_n17_baseline500');checkpoint=run/'checkpoint-500'
    assert run.resolve()==run and run.is_relative_to(T/'runs')
    assert json.loads((checkpoint/'trainer_state.json').read_text())['global_step']==500
    for p in run.glob('*.safetensors'):
        q=checkpoint/p.name
        assert not p.is_symlink() and not q.is_symlink() and q.is_file()
        if p.stat().st_ino==q.stat().st_ino:continue
        assert p.stat().st_size==q.stat().st_size
        with p.open('rb') as a,q.open('rb') as b:
            digest=hashlib.file_digest(a,'sha256').hexdigest()
            assert digest==hashlib.file_digest(b,'sha256').hexdigest()
        temporary=p.with_suffix('.dedup-link');assert not temporary.exists()
        os.link(q,temporary);os.replace(temporary,p)
        records.append(dict(file=str(p),kept=str(q),sha256=digest,bytes=p.stat().st_size))
(T/'checkpoint_dedup_receipt.json').write_text(json.dumps(dict(time=time.time(),records=records),indent=2))
print(json.dumps(dict(files=len(records),reclaimed_GiB=sum(r['bytes'] for r in records)/2**30)))
