#!/usr/bin/env bash
set -euo pipefail
setup_dir="$(cd "$(dirname "$0")/.." && pwd)"
root=/workspace/hero
source "$root/env.sh"
mkdir -p "$root"/{tmp,data,cache,weights,tools,home}
meta="$root/seed_full/complete13/environment"
pin="$(cat "$meta/official-commit.txt")"
if [[ ! -d "$root/repo/.git" ]]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/rocochallenge/ecm2027_sim_track.git "$root/repo"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$root/repo" checkout --detach "$pin"
fi
[[ "$(git -C "$root/repo" rev-parse HEAD)" == "$pin" ]]
(
 cd "$root/repo"
 python3.12 -m venv .venv
 source .venv/bin/activate
 git lfs install --local
 bash scripts/install_env.sh
 python -m pip install -r requirements/policy-grpc.txt
 python scripts/check_environment.py
)
for env in actenv viewenv; do
 python3.12 -m venv "$root/tools/$env"
 "$root/tools/$env/bin/python" -m pip install -r "$meta/$env-freeze.txt"
done
python3.12 "$setup_dir/download.py"
if [[ -f "$meta/assets.sha256" ]]; then
 (cd "$root" && sha256sum -c "$meta/assets.sha256")
fi
if [[ -f "$meta/gui-packages.tsv" ]]; then
 mkdir -p "$root/tools/debs" "$root/tools/sysroot" "$root/tools/gui"
 while IFS=$'\t' read -r name version sum; do
  (cd "$root/tools/debs" && apt-get download "$name=$version")
  archive=$(find "$root/tools/debs" -maxdepth 1 -name "${name}_*.deb" -print -quit)
  [[ -n "$archive" ]]
  echo "$sum  $archive" | sha256sum -c -
  dpkg-deb -x "$archive" "$root/tools/sysroot"
 done < "$meta/gui-packages.tsv"
 if [[ -x "$root/tools/sysroot/usr/bin/Xvfb" ]]; then cp "$root/tools/sysroot/usr/bin/Xvfb" "$root/tools/gui/Xvfb"; fi
 if [[ ! -e "$root/tools/gui/bin" ]]; then ln -s ../sysroot/usr/bin "$root/tools/gui/bin"; fi
 if [[ -d "$root/tools/sysroot/usr/share/novnc" ]]; then cp -a "$root/tools/sysroot/usr/share/novnc/." "$root/tools/gui/novnc/"; fi
fi
if [[ -d "$meta/gui" ]]; then cp -a "$meta/gui/." "$root/tools/gui/"; fi
echo "Runtime restored under $root"