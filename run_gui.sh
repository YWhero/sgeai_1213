#!/bin/bash
set -euo pipefail
source /workspace/hero/env.sh
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y HF_HUB_OFFLINE=1 WANDB_MODE=disabled
if [[ ${1:-} != --on-display ]]; then
  exec xvfb-run -a -s "-screen 0 1440x900x24 -nolisten tcp" bash "$HERO/run_gui.sh" --on-display
fi
export ECM27_EVAL_ENDPOINT=127.0.0.1:50083 ACT_PREVIEW_DIR="$HERO/tools/gui"
mkdir -p results
run_dir=$(mktemp -d "$HERO/results/gui40000-XXXXXXXX")
export RUN_NAME=$(basename "$run_dir")
echo "$run_dir"
ln -sfn "$run_dir" "$HERO/tools/gui/evaluation"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
if ss -lnt | grep -q ':50083 '; then echo "Port 50083 occupied"; exit 1; fi
bash repo/scripts/run_eval_env.sh --eval_env_config "$HERO/chamber.json" --eval_record_dir "$run_dir/episodes" --eval_metrics_path "$run_dir/metrics.json" --ipc_port=50083 --viz=kit --kit_args="--/plugins/carb.tasking.plugin/threadCount=16 --/plugins/omni.tbb.globalcontrol/maxThreadCount=16 --/telemetry/enableAnonymousData=false --/telemetry/enableSentry=false" >"$run_dir/sim.log" 2>&1 &
sim_pid=$!
trap 'kill -TERM "$sim_pid" 2>/dev/null || true' EXIT
for _ in {1..900}; do
  kill -0 "$sim_pid" || { tail -50 "$run_dir/sim.log"; exit 1; }
  if ss -lnt | grep -q ':50083 '; then break; fi
  sleep 1
done
if ! kill -0 "$sim_pid" || ! ss -lnt | grep -q ":50083 "; then echo "Evaluator failed to start"; exit 1; fi
episode=$(find "$run_dir/episodes" -type d -name episode_000000 | head -1)
if [[ -n "$episode" ]]; then ln -sfn "$episode" "$HERO/tools/gui/active-episode"; fi
tools/actenv/bin/python -u tools/act_eval.py >"$run_dir/act.log" 2>&1 &
policy_pid=$!
trap 'kill -TERM "$policy_pid" "$sim_pid" 2>/dev/null || true' EXIT
python3 tools/gui/record_viewport.py "$run_dir" "$policy_pid" >"$run_dir/viewport-encoder.log" 2>&1 &
recorder_pid=$!
status=0
wait "$policy_pid" || status=$?
wait "$recorder_pid" || status=$?
exit "$status"
