#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
command -v git-lfs ffmpeg python3.12 ss nvidia-smi
revision=9759226b84e46bb157df43878368c5a8b226f6b5
if [[ ! -d repo/.git ]]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/rocochallenge/ecm2027_sim_track.git repo
  GIT_LFS_SKIP_SMUDGE=1 git -C repo checkout --detach "$revision"
fi
[[ "$(git -C repo rev-parse HEAD)" == "$revision" ]] || { echo 'Unexpected simulator revision'; exit 1; }
(
  cd repo
  python3.12 -m venv .venv
  source .venv/bin/activate
  git lfs install --local
  bash scripts/install_env.sh
  python -m pip install -r requirements/policy-grpc.txt
  python scripts/check_environment.py
)
python3.12 -m venv tools/actenv
tools/actenv/bin/pip install lerobot==0.6.1 torch==2.11.0 torchvision==0.26.0 grpcio protobuf
python3.12 download.py
python3.12 -m venv tools/viewenv
tools/viewenv/bin/pip install h5py pillow jupyterlab nbconvert
tools/viewenv/bin/jupyter nbconvert --execute --to html Batch1.ipynb
