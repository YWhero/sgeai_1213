from huggingface_hub import HfApi,snapshot_download
from pathlib import Path
import json
r="HYHero/sgeai-1213-gr00t-n17-sponge-v4"
rev=HfApi(token=False).model_info(r).sha
p=Path(snapshot_download(r,revision=rev,token=False,local_dir="training/idle-source",allow_patterns=["latest/*.json","latest/*.safetensors"],max_workers=3))/"latest"
assert json.loads((p/"validation.json").read_text())["step"]==15000
for n in ("config.json","processor_config.json"):
    path=p/n
    text=path.read_text().replace("nvidia/Cosmos-Reason2-2B","/workspace/hero/training/models/nvidia/Cosmos-Reason2-2B")
    path.write_text(text)
(p/"source_revision.txt").write_text(rev)
print("ready",rev,flush=True)
