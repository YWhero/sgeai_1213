#!/usr/bin/env bash
set -euo pipefail
setup_dir="$(cd "$(dirname "$0")/.." && pwd)"
root=/workspace/hero
source "$root/env.sh"
mkdir -p "$root"/{tmp,data,cache,weights,tools,home}
meta="$root/seed_full/complete13/environment"
pin="$(cat "$meta/official-commit.txt")"
mkdir -p "$root/weights" "$root/data"
cp "$meta/batch1-index.json" "$root/data/batch1-index.json"
cp "$meta/weight-revision.txt" "$root/weights/revision.txt"
cp "$setup_dir/Batch1.ipynb" "$root/Batch1.ipynb"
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
 grep -E '^[[:alnum:]_.-]+==' "$meta/venv-freeze.txt" > "$root/tmp/simulator-pins.txt"
 export PIP_CONSTRAINT="$root/tmp/simulator-pins.txt"
 PIP_EXTRA_INDEX_URL=https://pypi.org/simple bash scripts/install_env.sh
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
 if [[ -x "$root/tools/sysroot/usr/bin/Xvfb" ]]; then
  python3 - "$root" <<'PYTHON'
import hashlib, pathlib, sys
root = pathlib.Path(sys.argv[1])
source = root / 'tools/sysroot/usr/bin/Xvfb'
target = root / 'tools/gui/Xvfb'
contents = bytearray(source.read_bytes())
offset = 1704712
if contents[offset:offset+9] != b'/usr/bin\0':
    raise ValueError('Unexpected pinned Xvfb helper path')
contents[offset:offset+9] = b'./bin\0\0\0\0'
if hashlib.sha256(contents).hexdigest() != '55101f148f2118040770b8d1e4304b8ef65b4b53100bb09a1736d3a9a494c189':
    raise ValueError('Xvfb workspace relocation checksum mismatch')
target.write_bytes(contents)
target.chmod(0o755)
PYTHON
 fi
 if [[ ! -e "$root/tools/gui/bin" ]]; then ln -s ../sysroot/usr/bin "$root/tools/gui/bin"; fi
 if [[ -d "$root/tools/sysroot/usr/share/novnc" ]]; then cp -a "$root/tools/sysroot/usr/share/novnc/." "$root/tools/gui/novnc/"; fi
fi
if [[ -d "$meta/gui" ]]; then cp -a "$meta/gui/." "$root/tools/gui/"; fi
if [[ -f "$meta/analysis-packages.tsv" ]]; then
 visp="$root/analysis/docking/compare/visp"
 mkdir -p "$visp/debs" "$visp/root"
 while IFS=$'\t' read -r name version sum; do
  (cd "$visp/debs" && apt-get download "$name=$version")
  archive=$(find "$visp/debs" -maxdepth 1 -name "${name}_*.deb" -print -quit)
  echo "$sum  $archive" | sha256sum -c -
  dpkg-deb -x "$archive" "$visp/root"
 done < "$meta/analysis-packages.tsv"
 inc=$(find "$visp/root/usr/include" -type d -name visp3 -print -quit)
 if [[ -n "$inc" && -f "$visp/interaction.cc" ]]; then
  c++ -std=c++17 -shared -fPIC -O2 "$visp/interaction.cc" -I"$(dirname "$inc")" -I"$visp/root/usr/include" -I"$visp/root/usr/include/opencv4" -L"$visp/root/usr/lib/x86_64-linux-gnu" -lvisp_visual_features -lvisp_core -o "$visp/interaction.so"
 fi
fi
(cd "$root" && tools/viewenv/bin/jupyter nbconvert --execute --to html Batch1.ipynb)
echo "Runtime restored under $root"
