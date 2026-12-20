set -eu
source /workspace/hero/env.sh
export PIP_NO_CACHE_DIR=1
kit=$HERO/.restore-tools
p=$HERO/augmentation/seed006_pilot
mkdir -p "$p" tools/{debs,sysroot} seed_full/revision06/jobs
cp -a "$kit/augmentation-seed006/." "$p/"
(cd "$kit/recovery/dec16" && sha256sum -c B.sha256)
python3 -m zipfile -e "$kit/recovery/dec16/B.zip" "$HERO"
cp "$kit/augmentation-seed006/diverse_campaign/"{collect,wall_clips}.py "$p/diverse_campaign/"
cp "$kit/augmentation-seed006/linked-improvement/campaign_probe.py" "$p/linked-improvement/"
cp "$kit/recovery/dec16/sponge_pilot.py" "$p/"
(cd tools/debs && apt-get download libxt6t64 libglu1-mesa libsm6 libice6 && for f in *.deb;do dpkg-deb -x "$f" ../sysroot;done)
python3 "$kit/recovery/seed006.py" seed >logs/seed.log 2>&1 &
seedpid=$!
GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/rocochallenge/ecm2027_sim_track.git repo
GIT_LFS_SKIP_SMUDGE=1 git -C repo checkout --detach 9759226b84e46bb157df43878368c5a8b226f6b5
cd repo
python3.12 -m venv .venv
source .venv/bin/activate
git lfs install --local
bash scripts/install_env.sh
python -m pip install -r requirements/policy-grpc.txt -c requirements/runtime-constraints.txt ipywidgets==8.1.9
python scripts/check_environment.py
cd "$HERO"
wait "$seedpid"
(cd seed_full/validated/seed_006 && sha256sum -c "$kit/seed/seed_006/SHA256SUMS")
python3 - <<'PY'
from pathlib import Path
p=Path('augmentation/seed006_pilot/wave5')
for cfg in p.glob('*/chamber.json'):
 for a in Path('repo/robofinals/data/assets/Scene').resolve().iterdir():
  if a.is_dir() and not (cfg.parent/a.name).exists():(cfg.parent/a.name).symlink_to(a,target_is_directory=True)
PY
touch migration/base.ready
