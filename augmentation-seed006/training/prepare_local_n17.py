"""Offline local paths; original checkpoint weights and architecture unchanged."""
import json
from pathlib import Path
T=Path('/workspace/hero/training');models=T/'models'
alias=models/'nvidia/Cosmos-Reason2-2B';alias.parent.mkdir(exist_ok=True)
if not alias.exists():alias.symlink_to(models/'Cosmos-Reason2-2B',target_is_directory=True)
view=models/'GR00T-N1.7-3B-local';view.mkdir(exist_ok=True)
def replace(value):
 if isinstance(value,str):return str(alias) if value=='nvidia/Cosmos-Reason2-2B' else value
 if isinstance(value,list):return [replace(v) for v in value]
 if isinstance(value,dict):return {k:replace(v) for k,v in value.items()}
 return value
for p in (models/'GR00T-N1.7-3B').iterdir():
 if p.name.startswith('.'):continue
 dest=view/p.name
 if p.suffix=='.json':dest.write_text(json.dumps(replace(json.loads(p.read_text())),indent=2))
 elif not dest.exists():dest.symlink_to(p,target_is_directory=p.is_dir())
source=T/'Isaac-GR00T/gr00t/experiment/launch_finetune.py'
s=source.read_text();old='config.model.model_name = "nvidia/Cosmos-Reason2-2B"'
assert s.count(old)==1
s=s.replace(old,'config.model.model_name = '+repr(str(alias)))
s=s.replace('config.model.load_bf16 = False',
    'config.model.letter_box_transform = True\n    config.model.load_bf16 = False')
(T/'launch_n17_local.py').write_text(s)
script=T/'run_sponge_smoke.sh';s=script.read_text()
s=s.replace('gr00t/experiment/launch_finetune.py','/workspace/hero/training/launch_n17_local.py')
s=s.replace('/models/GR00T-N1.7-3B ','/models/GR00T-N1.7-3B-local ')
script.write_text(s)
print('Local N1.7 view ready; weights are symlinks, not duplicate downloads')
