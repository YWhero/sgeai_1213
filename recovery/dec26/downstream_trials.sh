set -eu
cd /workspace/hero
py=training/Isaac-GR00T/.venv/bin/python
export ECM_POST_TRAY=1 ECM_SPONGE_RGB=1 ECM_SPONGE_WRIST=1 ECM_LOAD_BRAKE=1 ECM_GRASP_EVIDENCE=1
if test "${1:-}" = grasp-wipe || test "${1:-}" = wall-approach; then
    mode=$1
    d=tmp/debug-results/dock-debug-post-grasp-delta42
    needed=1
    if test "$mode" = wall-approach; then
        d=tmp/debug-results/dock-debug-post-wall-force42
        needed=3
        export ECM_WALL_APPROACH=1
    fi
    until test -s "$d/metrics.json";do sleep 20;done
    "$py" training/downstream_report.py "$d"
    grep -q '"grasp_offset_at_close_mm"' "$d/client.log" || exit 1
    "$py" -c 'import json,sys;r=json.load(open(sys.argv[1]));sys.exit(not(r.get("sponge_carry_xy_m",0)>.55 and r.get("sponge_carry_min_lift_m",0)>.10 and sum(v>=.5 for v in r.get("held_face_peak_s",{}).values())>=int(sys.argv[2])))' "$d/downstream-report.json" "$needed" || exit 0
    export ECM_GRASP_RETARGET=1 ECM_WIPE_STROKE=1
    for seed in 42 45;do
        port=50001;align=0;brake=0
        if test "$seed" = 45;then port=50000;align=1;brake=1;fi
        full="dock-through-$mode-$seed"
        (
            ECM_CASE_SEED=$seed ECM_ALIGNED_DOCK=$align ECM_WRIST_SUPPORT=$align ECM_LOAD_BRAKE=$brake ECM_DOCK_PORT=$port ECM_RUN_TAG=$full bash training/run_linked.sh dock-control || true
            "$py" training/downstream_report.py "results/$full"
        ) >"logs/$full.log" 2>&1 &
    done
    wait
    exit 0
fi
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
