set -eu
source /workspace/hero/env.sh
tools/faceenv/bin/pip install --no-cache-dir pandas pyarrow
curl -fsSL --retry 3 https://huggingface.co/datasets/HYHero/ecm2027-seed13/resolve/d359870b05f0127ee075eb4034a5fa78df4324ad/scene.json -o resume17/scene.json
while true; do
 for f in left back right; do tools/faceenv/bin/python resume17/export_faces.py "$f"; done
 test ! -f augmentation/seed006_pilot/diverse_campaign/raw/train_d__wipe_left_back_right_resume17/done.json || break
 sleep 25
done
for f in left back right; do tools/faceenv/bin/python resume17/export_faces.py "$f"; done
