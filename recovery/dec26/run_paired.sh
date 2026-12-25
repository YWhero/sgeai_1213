set -euo pipefail
cd /workspace/hero
source env.sh
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
for mode in control lid146k parts99k; do
 directory="$HERO/results/paired-$mode"
 mkdir -p "$directory"
 if test -f "$directory/finished"; then continue; fi
 if [[ "$mode" != control ]]; then
   until test -f logs/adapter.ready; do sleep 5; done
 fi
 if ss -lnt | grep -q ':50000 '; then echo 'endpoint already in use';exit 1;fi
 bash repo/scripts/run_eval_env.sh --eval_env_config "$HERO/chamber.json" --eval_record_dir "$directory/episodes" --eval_metrics_path "$directory/metrics.json" --viz=none --kit_args="--no-window --/plugins/carb.tasking.plugin/threadCount=12 --/plugins/omni.tbb.globalcontrol/maxThreadCount=12 --/telemetry/enableAnonymousData=false --/telemetry/enableSentry=false" >"$directory/sim.log" 2>&1 &
 sim=$!
 trap 'kill -TERM "$sim" 2>/dev/null || true' EXIT
 for t in {1..600}; do kill -0 "$sim" || exit 1; if ss -lnt | grep -q ':50000 '; then break;fi;sleep 2;done
 if test "$mode" = control; then action=control;model=lid146k;else action=mixed;model="$mode";fi
 training/Isaac-GR00T/.venv/bin/python -u training/rpc_skill_test.py "$action" "$model" >"$directory/client.log" 2>&1
 kill -TERM "$sim" 2>/dev/null || true
 wait "$sim" || true
 trap - EXIT
 if [[ "$mode" = control ]];then
   python3 - "$directory" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
scores=[json.loads(f.read_text()) for f in p.rglob('score.json')]
print('reference scores',scores,flush=True)
if not any(s.get('process_score')==13 for s in scores):raise SystemExit('Reference control did not reproduce 13. Inspect the initial condition before attributing scores to a policy.')
PY
 fi
 touch "$directory/finished"
done
