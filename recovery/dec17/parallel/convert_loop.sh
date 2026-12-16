set -eu
source /workspace/hero/env.sh
exec 9>resume17/parallel/conversion.lock
flock -n 9
while true; do
 OPENBLAS_NUM_THREADS=1 tools/faceenv/bin/python resume17/parallel/convert_new.py
 if test -s resume17/parallel/status.json && python3 -c "import json; s=json.load(open('resume17/parallel/status.json'));exit(bool(s['pending'] or s['active']))" && test -f augmentation/seed006_pilot/diverse_campaign/raw/train_d__set_down_sponge_resume17/done.json; then break; fi
 sleep 45
done
for face in left back right; do tools/faceenv/bin/python resume17/export_faces.py "$face"; done
