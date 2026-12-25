set -eu
cd /workspace/hero
source env.sh
mkdir -p tools/debs tools/sysroot
export PIP_NO_CACHE_DIR=1 GIT_LFS_SKIP_SMUDGE=1
git init -q repo
git -C repo remote get-url origin >/dev/null 2>&1 || git -C repo remote add origin https://github.com/rocochallenge/ecm2027_sim_track.git
git -C repo fetch -q --depth 1 origin 9759226b84e46bb157df43878368c5a8b226f6b5
git -C repo checkout -q --detach FETCH_HEAD
cd repo
python3.12 -m venv .venv
source .venv/bin/activate
git lfs install --local
bash scripts/install_env.sh
python -m pip install -r requirements/policy-grpc.txt -c requirements/runtime-constraints.txt ipywidgets==8.1.9
python scripts/check_environment.py
touch /workspace/hero/logs/sim.ready
