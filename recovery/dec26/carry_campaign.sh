set -eu
cd /workspace/hero
# First analyse the already running development trial. Only spend validation
# seeds on a candidate that actually earned the official stable tray point.
parent="$1"
port=${ECM_DOCK_PORT:-50000}
until test -s "$parent/metrics.json"; do sleep 15;done
qualify() {
    training/Isaac-GR00T/.venv/bin/python training/carry_report.py "$1"
    python3 -c 'import json,sys;r=json.load(open(sys.argv[1]));sys.exit(not(r.get("tray_credit") and r.get("post_release_stable")))' "$1/carry-report.json"
}
for n in $(seq 1 15); do
    test -n "$(find "$parent/episodes" -name score.json -print -quit)" && break
    sleep 2
done
qualify "$parent" || { echo "development trial needs repair before multi-seed testing"; exit 0; }
for seed in 43 44 45; do
    if test -s "$parent/validation-$seed.txt"; then continue; fi
    tag="$(basename "$parent")-case-$seed"
    result="results/$tag"
    ECM_RUN_TAG="$tag" ECM_CASE_SEED="$seed" ECM_CARRY_ONLY=1 bash training/run_linked.sh dock-control || true
    for n in $(seq 1 25); do
        test -n "$(find "$result/episodes" -name score.json -print -quit 2>/dev/null)" && break
        sleep 2
    done
    if qualify "$result"; then
        echo "passed $result" >"$parent/validation-$seed.txt"
    elif test -s "$result/carry-report.json"; then
        echo "failed $result" >"$parent/validation-$seed.txt"
    else
        echo "incomplete $result" >&2
    fi
done
