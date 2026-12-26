set -euo pipefail
cd /workspace/hero;source env.sh
exec 8>>training/evaluation.lock
if ! flock -sn 8; then touch training/eval-requested; flock -s 8; fi
exec 9>>training/eval-lane-50001.lock
flock -x 9
while ss -lnt | grep -q ':50001 '; do sleep 5; done
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ECM_ENDPOINT=127.0.0.1:50001 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
model=${1:-parts20k}
[[ "$model" =~ ^(parts20k|parts99k|sponge2000|wipe2000|(sponge|wipe)-best-[0-9]+)$ ]] || exit 2
d="$HERO/results/matched-$model";mkdir -p "$d"
bash repo/scripts/run_eval_env.sh --ipc_port=50001 --eval_env_config "$HERO/chamber.json" --eval_record_dir "$d/episodes" --eval_metrics_path "$d/metrics.json" --viz=none --kit_args="--no-window --/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/telemetry/enableAnonymousData=false --/telemetry/enableSentry=false" >"$d/sim.log" 2>&1 &
sim=$!;trap 'kill -TERM "$sim" 2>/dev/null || true' EXIT
for i in {1..600}; do kill -0 "$sim" || exit 1;if ss -lnt | grep -q ':50001 ';then break;fi;sleep 2;done
training/Isaac-GR00T/.venv/bin/python -u training/linked.py mixed "$model" >"$d/client.log" 2>&1
kill -TERM "$sim" 2>/dev/null || true
wait "$sim" || true
trap - EXIT
test -n "$(find "$d/episodes" -name score.json -size +2c -print -quit)"
touch "$d/finished"
