set -euo pipefail
cd /workspace/hero;source env.sh
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ECM_ENDPOINT=127.0.0.1:50001 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
port=50001; mode=mixed; model=linked; name=linked-lid-parts
if test "${1:-}" = dock-control; then
    port=50000; mode=dock-control; model=lid146k; name="dock-feedback-$(date -u +%Y%m%dT%H%M%SZ)"
fi
export ECM_ENDPOINT="127.0.0.1:$port"
if ss -lnt | grep -q ":$port "; then echo "port $port is already active"; exit 1; fi
d="$HERO/results/$name";mkdir -p "$d"
bash repo/scripts/run_eval_env.sh --ipc_port="$port" --eval_env_config "$HERO/chamber.json" --eval_record_dir "$d/episodes" --eval_metrics_path "$d/metrics.json" --viz=none --kit_args="--no-window --/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/telemetry/enableAnonymousData=false --/telemetry/enableSentry=false" >"$d/sim.log" 2>&1 &
sim=$!;trap 'kill -TERM "$sim" 2>/dev/null || true' EXIT
for i in {1..600}; do kill -0 "$sim" || exit 1;if ss -lnt | grep -q ":$port ";then break;fi;sleep 2;done
training/Isaac-GR00T/.venv/bin/python -u training/linked.py "$mode" "$model" >"$d/client.log" 2>&1
