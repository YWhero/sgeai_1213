set -euo pipefail
cd /workspace/hero
source env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$HERO/training:${PYTHONPATH:-}"
py="$HERO/training/Isaac-GR00T/.venv/bin/python"
until test -s training/runs/wipe-full/heldout.json || { test -s training/runs/wipe-full/done.json && ! pgrep -f '[v]alidate_groups.py' >/dev/null; }; do sleep 20; done
while true; do
    completed=0
    for group in sponge wipe; do
        if "$py" -c "import json,sys,pathlib;p=pathlib.Path('training/long/$group/retained.json');sys.exit(not(p.exists() and json.loads(p.read_text())['stop']))"; then
            completed=$((completed+1)); continue
        fi
        until test "$(df --output=avail -B1 training | tail -1)" -gt 30064771072; do sleep 60; done
        echo "$(date -u +%FT%TZ) $group"
        (cd training/Isaac-GR00T && HERO_GROUP="$group" "$py" -u ../long_train.py) >> "logs/long-$group.log" 2>&1
    done
    if test "$completed" -eq 2; then break; fi
done
