#!/usr/bin/env bash
set -u
cd /workspace/hero || exit 1
source env.sh
exec 9>campaign1220/day21/service.lock
flock -n 9 || exit 0
while [[ -f campaign1220/day21/enabled ]]; do
    python3 -u campaign1220/dec20/day_queue.py 9>&-
    if python3 - <<'PY'
import json,time
from datetime import datetime
from pathlib import Path
s=json.loads(Path('campaign1220/day21/status.json').read_text())
raise SystemExit(0 if s['complete'] and time.time()>=datetime.fromisoformat(s['min_service_until']).timestamp() else 1)
PY
    then
        break
    fi
    sleep 8
done
