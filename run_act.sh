#!/bin/bash
set -euo pipefail
source /workspace/hero/env.sh
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y HF_HUB_OFFLINE=1 WANDB_MODE=disabled
mkdir -p results
run_dir=$(mktemp -d "$HERO/results/act40000-XXXXXXXX")
export RUN_NAME=$(basename "$run_dir")
echo "$run_dir"
ln -sfn "$run_dir" "$HERO/preview/evaluation"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
if ss -lnt | grep -q ':50000 '; then echo "Port 50000 occupied"; exit 1; fi
bash repo/scripts/run_eval_env.sh --eval_env_config "$HERO/chamber.json" --eval_record_dir "$run_dir/episodes" --eval_metrics_path "$run_dir/metrics.json" --viz=none --kit_args="--no-window --/plugins/carb.tasking.plugin/threadCount=16 --/plugins/omni.tbb.globalcontrol/maxThreadCount=16 --/telemetry/enableAnonymousData=false --/telemetry/enableSentry=false" >"$run_dir/sim.log" 2>&1 &
sim_pid=$!
trap 'kill -TERM "$sim_pid" 2>/dev/null || true' EXIT
for _ in {1..900}; do
  kill -0 "$sim_pid" || { tail -50 "$run_dir/sim.log"; exit 1; }
  if ss -lnt | grep -q ':50000 '; then break; fi
  sleep 1
done
if ! kill -0 "$sim_pid" || ! ss -lnt | grep -q ":50000 "; then echo "Evaluator failed to start"; exit 1; fi
episode=$(find "$run_dir/episodes" -type d -name episode_000000 | head -1)
if [[ -n "$episode" ]]; then ln -sfn "$episode" "$HERO/preview/active-episode"; fi
tools/actenv/bin/python -u tools/act_eval.py >"$run_dir/act.log" 2>&1
