set -eu
cd /workspace/hero
py=training/Isaac-GR00T/.venv/bin/python
export ECM_POST_TRAY=1 ECM_SPONGE_RGB=1 ECM_SPONGE_WRIST=1 ECM_LOAD_BRAKE=1 ECM_GRASP_EVIDENCE=1
for seed in 42 45; do
    free_kb=$(df -Pk . | awk 'END {print $4}')
    test "$free_kb" -gt 5242880 || exit 1
    tag="dock-debug-post-wrist-v2-$seed"
    d="tmp/debug-results/$tag"
    if ! test -s "$d/downstream-report.json"; then
        ECM_DEBUG_POST=1 ECM_CASE_SEED=$seed ECM_DOCK_PORT=50002 ECM_RUN_TAG=$tag bash training/run_linked.sh dock-control || true
        test -d "$d" || exit 1
        "$py" training/downstream_report.py "$d"
    fi
    if "$py" -c 'import json,sys;r=json.load(open(sys.argv[1]));sys.exit(not(r.get("sponge_carry_xy_m",0)>.55 and r.get("sponge_carry_min_lift_m",0)>.10))' "$d/downstream-report.json"; then
        port=50001;align=0
        if test "$seed" = 45; then port=50000;align=1;fi
        full="dock-through-sponge-wrist-v2-$seed"
        (
            ECM_CASE_SEED=$seed ECM_ALIGNED_DOCK=$align ECM_WRIST_SUPPORT=$align ECM_DOCK_PORT=$port ECM_RUN_TAG=$full bash training/run_linked.sh dock-control || true
            "$py" training/downstream_report.py "results/$full"
        ) >"logs/$full.log" 2>&1 &
    fi
done
wait
