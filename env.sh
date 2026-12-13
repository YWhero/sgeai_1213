export HERO=/workspace/hero HOME=/workspace/hero/home TMPDIR=/workspace/hero/tmp XDG_CACHE_HOME=/workspace/hero/cache
export HF_HOME=$HERO/cache/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 PIP_CACHE_DIR=$HERO/cache/pip
export XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share HISTFILE=/dev/null PYTHONNOUSERSITE=1 GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0 PIP_CONFIG_FILE=/dev/null
unset SSH_AUTH_SOCK GH_TOKEN GITHUB_TOKEN HF_TOKEN HUGGING_FACE_HUB_TOKEN
umask 077
mkdir -p "$HOME/runtime" "$TMPDIR" "$HERO"/{cache/optix,weights,data,results,logs,preview,tools}
cd "$HERO"
export XDG_RUNTIME_DIR="$HERO/home/runtime" CUDA_CACHE_PATH="$HERO/cache/cuda" MPLCONFIGDIR="$HERO/cache/matplotlib"
export LD_LIBRARY_PATH="$HERO/tools/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OPTIX_CACHE_PATH="$HERO/cache/optix"
