set -euo pipefail
cd /workspace/hero;source env.sh
export HF_HUB_OFFLINE=0
/venv/main/bin/python - <<'PY'
from huggingface_hub import HfApi,snapshot_download
from pathlib import Path
r='HYHero/sgeai-1213-gr00t-n17-parts-v4'
rev=HfApi(token=False).model_info(r,revision='67c262036').sha
kw=dict(repo_id=r,revision=rev,local_dir='training/models/parts20k',token=False)
snapshot_download(**kw,allow_patterns=['latest/*.json'])
import json
old=Path('training/models/parts99k/latest');new=Path('training/models/parts20k/latest')
hashes=json.loads((new/'sha256.json').read_text());oldhash=json.loads((old/'sha256.json').read_text())
for n,sha in hashes.items():
 if oldhash.get(n)==sha:
  if not (new/n).exists():(new/n).hardlink_to(old/n)
 else:snapshot_download(**kw,allow_patterns=['latest/'+n])
assert json.loads((new/'validation.json').read_text())['step']==20000
PY
until ! ss -lnt | grep -q ':50001 '; do sleep 20;done
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
bash training/run_20k_sim.sh
