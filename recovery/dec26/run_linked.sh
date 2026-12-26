set -euo pipefail
cd /workspace/hero;source env.sh
exec 8>>training/evaluation.lock
if ! flock -sn 8; then touch training/eval-requested; flock -s 8; fi
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ECM_ENDPOINT=127.0.0.1:50001 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
port=50001; mode=mixed; model=linked; name=linked-lid-parts
if test "${1:-}" = dock-control; then
    port=${ECM_DOCK_PORT:-50000}; mode=dock-control; model=lid146k; name="dock-feedback-$(date -u +%Y%m%dT%H%M%SZ)-$port"
    case "$port" in 50000|50001) ;; 50002|50003) [[ "${ECM_RUN_TAG:-}" == dock-debug-post-* && "${ECM_DEBUG_POST:-0}" == 1 ]] || exit 2 ;; *) exit 2 ;; esac
    if test -n "${ECM_RUN_TAG:-}"; then [[ "$ECM_RUN_TAG" =~ ^dock-[A-Za-z0-9_-]+$ ]] || exit 2; name="$ECM_RUN_TAG"; fi
    if test "${ECM_LEARNED_PARTS:-0}" = 1; then model=parts99k; fi
    if test "${ECM_PARTS_PHASE:-0}" = 1; then model=parts-phase450; fi
fi
export ECM_ENDPOINT="127.0.0.1:$port"
exec 9>>"training/eval-lane-$port.lock"
flock -x 9
while ss -lnt | grep -q ":$port "; do sleep 10; done
d="$HERO/results/$name"
if test "${ECM_DEBUG_POST:-0}" = 1; then
    [[ "$name" == dock-debug-post-* && ( "$port" = 50002 || "$port" = 50003 ) ]] || exit 2
    d="$HERO/tmp/debug-results/$name"
fi
mkdir -p "$d"
if test -s "$d/metrics.json"; then echo "$name already completed"; exit 0; fi
if test "$mode" = dock-control; then
    export ECM_EXPERIMENT_DIR="$d"
    python3 - <<'PY'
import json,os
from pathlib import Path
keys=('ECM_RUN_TAG','ECM_CASE_SEED','ECM_DOCK_REPAIR','ECM_ALIGNED_DOCK','ECM_ISOLATE_EXTRACT','ECM_EXTRACT_TEST','ECM_EXTRACT_ADAPTER','ECM_POLICY_SEED','ECM_CAPTURE_EXTRACT','ECM_LOAD_BRAKE','ECM_PARTS_PHASE','ECM_WRIST_SUPPORT','ECM_GRASP_EVIDENCE','ECM_INTERVENE','ECM_LEARNED_PARTS')
keys+=('ECM_POST_TRAY','ECM_SPONGE_RGB','ECM_SPONGE_WRIST','ECM_GRASP_RETARGET','ECM_WIPE_STROKE','ECM_WALL_APPROACH','ECM_DEBUG_POST','ECM_DEBUG_FACES','ECM_DEBUG_START','ECM_DEBUG_END','ECM_EVENT_CAPTURE','ECM_SUPPORT_RECOVERY')
(Path(os.environ['ECM_EXPERIMENT_DIR'])/'experiment.json').write_text(json.dumps({k:os.environ[k] for k in keys if k in os.environ},indent=2))
PY
    printf '{"seed":%d,"port":%d,"fk":%d,"place_servo":%d,"prefix_only":%d,"learned_parts":%d,"wrist_support":%d,"physical_stage":%d}\n' "${ECM_CASE_SEED:-42}" "$port" "${ECM_BASE_FK:-0}" "${ECM_PLACE_SERVO:-0}" "${ECM_CARRY_ONLY:-0}" "${ECM_LEARNED_PARTS:-0}" "${ECM_WRIST_SUPPORT:-0}" "${ECM_STAGE_PHYSICAL:-0}" >"$d/controller.json"
fi
evalcfg="$HERO/chamber.json"
if test "$mode" = dock-control && test -n "${ECM_CASE_SEED:-}"; then
    python3 - "$evalcfg" "$d/chamber.json" "$ECM_CASE_SEED" <<'PY'
import json,sys
config=json.load(open(sys.argv[1]))
config['seed']=int(sys.argv[3])
with open(sys.argv[2],'w') as target:json.dump(config,target)
PY
    evalcfg="$d/chamber.json"
fi
server=(bash repo/scripts/run_eval_env.sh)
if test "$mode" = dock-control; then
    export ECM_PART_TRACE="$d/parts-trace.jsonl" PYTHONPATH="$HERO/repo:$HERO/repo/vendor/isaaclab_arena:${PYTHONPATH:-}"
    server=("$HERO/repo/.venv/bin/python" "$HERO/training/trace_parts.py" --remote_protocol=grpc --ipc_host=127.0.0.1 --enable_cameras)
fi
"${server[@]}" --ipc_port="$port" --eval_env_config "$evalcfg" --eval_record_dir "$d/episodes" --eval_metrics_path "$d/metrics.json" --viz=none --kit_args="--no-window --/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/telemetry/enableAnonymousData=false --/telemetry/enableSentry=false" >"$d/sim.log" 2>&1 &
sim=$!
finish_eval() {
    kill -TERM "$sim" 2>/dev/null || true
    if test "${ECM_POST_TRAY:-0}" = 1; then
        for _ in {1..30}; do
            if ! kill -0 "$sim" 2>/dev/null; then break; fi
            sleep 1
        done
        if kill -0 "$sim" 2>/dev/null && grep -Fzqx -- "$d/episodes" "/proc/$sim/cmdline" 2>/dev/null; then
            kill -KILL "$sim" 2>/dev/null || true
        fi
        wait "$sim" 2>/dev/null || true
        training/Isaac-GR00T/.venv/bin/python training/downstream_report.py "$d" || true
    fi
}
trap finish_eval EXIT
for i in {1..600}; do kill -0 "$sim" || exit 1;if ss -lnt | grep -q ":$port ";then break;fi;sleep 2;done
training/Isaac-GR00T/.venv/bin/python -u training/linked.py "$mode" "$model" >"$d/client.log" 2>&1
