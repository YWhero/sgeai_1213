set -eu
cd /workspace/hero
source env.sh
export UV_CACHE_DIR="$HERO/cache/uv" UV_NO_CACHE=1 GIT_LFS_SKIP_SMUDGE=1
mkdir -p training
cp team/augmentation-seed006/training/{install_groot_selective.sh,prepare_local_n17.py,run_sponge_smoke.sh} training/
if ! test -d training/Isaac-GR00T/.git; then
 git init -q training/Isaac-GR00T
 git -C training/Isaac-GR00T remote add origin https://github.com/NVIDIA/Isaac-GR00T.git
fi
git -C training/Isaac-GR00T fetch -q --depth 1 origin 83485ee431d67abd90f3d7032e917df368bef05f
git -C training/Isaac-GR00T checkout -q --detach FETCH_HEAD
python3.12 -m venv training/Isaac-GR00T/.venv
bash training/install_groot_selective.sh
uv pip install --python training/Isaac-GR00T/.venv/bin/python h5py==3.13.0 grpcio protobuf
