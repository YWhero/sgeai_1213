"""Reclaim reproducible smoke-only weights after a real baseline is saved."""
import json,shutil,time
from pathlib import Path
T=Path('/workspace/hero/training');first=T/'runs/extract_old_part_n17_baseline500/checkpoint-500'
deadline=time.monotonic()+4*3600
while time.monotonic()<deadline:
 state=first/'trainer_state.json'
 if state.exists() and json.loads(state.read_text()).get('global_step')==500 and list(first.glob('*.safetensors')):break
 time.sleep(20)
else:raise SystemExit('No completed baseline; smoke weights preserved')
smoke=T/'runs/sponge_smoke/checkpoint-20';evidence=T/'smoke_evidence'
if smoke.exists():
 assert smoke.resolve()==smoke and smoke.is_relative_to(T/'runs/sponge_smoke')
 assert json.loads((smoke/'trainer_state.json').read_text())['global_step']==20
 for p in smoke.rglob('*'):
  if p.is_file() and p.suffix in ('.json','.yaml','.yml','.toml','.md','.py'):
   dest=evidence/p.relative_to(smoke);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
 before=shutil.disk_usage(T).free;shutil.rmtree(smoke)
 evidence.mkdir(exist_ok=True)
 (evidence/'weights_reclaimed.json').write_text(json.dumps({'smoke_steps':20,'replacement_checkpoint':str(first),
   'freed_bytes':shutil.disk_usage(T).free-before,'reason':'Reproducible smoke weights; completed 500-step baseline retained'}))
# The official trainer also saves the final model at the run root.
# Keep configuration and metrics, but reclaim these smoke-only duplicate weights.
root=T/'runs/sponge_smoke'
assert root.resolve()==root and root.is_relative_to(T/'runs')
assert json.loads((evidence/'trainer_state.json').read_text())['global_step']==20
removed=[]
for p in root.glob('*.safetensors'):
 assert p.is_file() and not p.is_symlink()
 removed.append({'path':str(p),'bytes':p.stat().st_size});p.unlink()
if removed:
 (evidence/'root_weights_reclaimed.json').write_text(json.dumps({'replacement_checkpoint':str(first),'removed':removed},indent=2))
