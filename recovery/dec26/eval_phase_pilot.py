"""Evaluate the exact published phase checkpoint without sharing account credentials."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from huggingface_hub import HfApi,snapshot_download
from huggingface_hub.errors import RepositoryNotFoundError

root=Path('/workspace/hero')
repo='HYHero/sgeai-1213-gr00t-n17-extract-phase450'
model=root/'training/models/parts-phase450/latest'
while True:
    try:
        info=HfApi(token=False).model_info(repo)
        if 'comparison.json' in {f.rfilename for f in info.siblings}:break
    except RepositoryNotFoundError:pass
    except Exception as exc:print('registry',type(exc).__name__,flush=True)
    time.sleep(90)
if not model.exists() and shutil.disk_usage(root).free<11*2**30:raise RuntimeError('pilot needs 11 GiB on eval server')
snapshot_download(repo,revision=info.sha,token=False,local_dir=model,
    allow_patterns=['*.safetensors','config.json','processor_config.json','statistics.json','embodiment_id.json','inputs.json','model.safetensors.index.json','comparison.json','source_revision.json'])
(model/'revision.txt').write_text(info.sha)
for seed in (42,45):
    tag='dock-vla450-'+str(seed)
    env=dict(os.environ,ECM_DOCK_PORT='50001',ECM_RUN_TAG=tag,ECM_CASE_SEED=str(seed),ECM_POLICY_SEED='42',
        ECM_PARTS_PHASE='1',ECM_CARRY_ONLY='1',ECM_GRASP_EVIDENCE='1',ECM_LOAD_BRAKE='1',ECM_CAPTURE_EXTRACT='1')
    if seed==45:env.update(ECM_ALIGNED_DOCK='1',ECM_WRIST_SUPPORT='1')
    subprocess.run(['bash','training/run_linked.sh','dock-control'],cwd=root,env=env)
    d=root/'results'/tag
    if (d/'parts-trace.jsonl').exists():
        subprocess.run([root/'training/Isaac-GR00T/.venv/bin/python','training/carry_report.py',d],cwd=root)
