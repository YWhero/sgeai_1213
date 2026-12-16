#!/usr/bin/env bash
set -euo pipefail
role=${1:?Specify A or B}
[[ "$role" == A || "$role" == B ]]
root=/workspace/hero
kit="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
if [[ "$kit" != "$root" ]]; then cp "$kit"/{env.sh,download.py,Batch1.ipynb} "$root/"; fi
bash "$kit/install.sh"
"$root/repo/.venv/bin/python" -m pip install -c "$root/repo/requirements/runtime-constraints.txt" ipywidgets==8.1.9
python3.12 "$kit/recovery/seed006.py" seed
base="$root/augmentation/seed006_pilot"
mkdir -p "$base" "$root/seed_full/revision06/jobs" "$root/training"
cp -a "$kit/augmentation-seed006/." "$base/"
cp -a "$kit/augmentation-seed006/training/." "$root/training/"
cp "$kit/recovery/dec16/sponge_pilot.py" "$base/"
(cd "$kit/recovery/dec16" && sha256sum -c "$role.sha256")
python3.12 -m zipfile -e "$kit/recovery/dec16/$role.zip" "$root"
export HF_HOME="$root/cache/hf"
py="$root/tools/actenv/bin/python"
"$py" -m pip install h5py pandas==2.2.3 pyarrow==19.0.1 scipy==1.15.3
if [[ "$role" == A ]]; then
  gr="$root/training/Isaac-GR00T"
  [[ -d "$gr/.git" ]] || git clone https://github.com/NVIDIA/Isaac-GR00T.git "$gr"
  git -C "$gr" checkout --detach 83485ee431d67abd90f3d7032e917df368bef05f
  python3.12 -m venv "$gr/.venv"
  bash "$root/training/install_groot_selective.sh"
  py="$gr/.venv/bin/python"
  "$py" -m pip install h5py==3.13.0
  "$py" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('nvidia/GR00T-N1.7-3B',revision='373d34e2723d928870157d07dc216a19a624b5bb',local_dir='/workspace/hero/training/models/GR00T-N1.7-3B')
snapshot_download('nvidia/Cosmos-Reason2-2B',revision='9ce19a195e423419c349abfc86fd07178b230561',local_dir='/workspace/hero/training/models/Cosmos-Reason2-2B')
PY
  python3.12 "$root/training/prepare_local_n17.py"
fi
rev="$(python3.12 -c 'import json,sys;print(json.load(open(sys.argv[1]))["revision"])' "$kit/recovery/dec16/$role-receipt.json")"
"$py" "$kit/recovery/round2.py" restore "$role" --revision "$rev" </dev/null
python3.12 - "$root" "$kit/recovery/dec16/$role-raw.json" <<'PY'
import hashlib,json,sys
from pathlib import Path
r=Path(sys.argv[1])
for name in json.load(open(sys.argv[2]))['check_bundle']:
    path=r/name
    expected=json.loads(path.with_suffix('.json').read_text())['sha256']
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==expected,name
for manifest in (r/'training/datasets').glob('*/conversion_manifest.json'):
    for rec in json.loads(manifest.read_text()):
        split=manifest.parent/rec['split'];ep=rec['episode_index']
        assert (split/f'data/chunk-000/episode_{ep:06d}.parquet').is_file()
        for camera in ('head','left_wrist','right_wrist'):
            assert (split/f'videos/chunk-000/observation.images.{camera}/episode_{ep:06d}.mp4').is_file()
print('Restored datasets verified')
PY
# Apply the versioned wall collector after restoring the older server archives.
cp "$kit/augmentation-seed006/diverse_campaign/"{collect,wall_clips}.py "$base/diverse_campaign/"
cp "$kit/augmentation-seed006/linked-improvement/campaign_probe.py" "$base/linked-improvement/"
