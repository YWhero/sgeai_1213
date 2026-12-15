from pathlib import Path
import shutil
from huggingface_hub import snapshot_download,HfApi
root=Path('/workspace/hero')
assert shutil.disk_usage(root).free>35*2**30
repo='nvidia/GR00T-N1.7-3B'
info=HfApi(token=False).model_info(repo)
print('revision',info.sha,flush=True)
path=snapshot_download(repo_id=repo,revision=info.sha,local_dir='/workspace/hero/training/models/GR00T-N1.7-3B',token=False,
 ignore_patterns=['*.png','training_args.bin','trainer_state.json','scheduler.pt','zero_to_fp32.py','wandb_config.json'])
print('downloaded',path,flush=True)
(Path('/workspace/hero/training/groot_model.ok')).write_text(info.sha+'\n')
print('free_GiB',round(shutil.disk_usage(root).free/2**30,1),flush=True)
