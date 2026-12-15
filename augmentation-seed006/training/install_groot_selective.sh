#!/usr/bin/env bash
set -euo pipefail
cd /workspace/hero/training/Isaac-GR00T
export UV_CACHE_DIR=/workspace/hero/cache/groot-uv
uv pip install --python .venv/bin/python torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
python3 - <<'PY'
import tomllib
p=tomllib.load(open('pyproject.toml','rb'))
skip=('torch==','torchvision==','torchcodec==','flash-attn==','tensorrt-','onnx','deepspeed==')
req=[x for x in p['project']['dependencies'] if not x.startswith(skip)]
open('/workspace/hero/training/groot_runtime_requirements.txt','w').write('\n'.join(req)+'\n')
print('selective requirements',len(req),flush=True)
PY
uv pip install --python .venv/bin/python -r /workspace/hero/training/groot_runtime_requirements.txt
uv pip install --python .venv/bin/python -e . --no-deps
.venv/bin/python - <<'PY'
import torch
print('torch',torch.__version__,'cuda',torch.cuda.is_available(),flush=True)
assert torch.cuda.is_available()
from gr00t.configs.finetune_config import FinetuneConfig
print('finetune import OK',flush=True)
PY
touch /workspace/hero/training/groot_install.ok
df -BG /workspace/hero
