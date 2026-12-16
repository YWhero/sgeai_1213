set -eu
source /workspace/hero/env.sh
# The first dispatcher holds this lock until every worker exits.
flock resume17/parallel/dispatch.lock true
python3 - <<'PY'
from pathlib import Path
import json
s=json.loads(Path('resume17/parallel/status.json').read_text())
print('First pass errors',s['errors'])
PY
python3 resume17/parallel/dispatch.py
bash resume17/parallel/convert_loop.sh
