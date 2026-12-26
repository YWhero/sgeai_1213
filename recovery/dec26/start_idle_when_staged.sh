set -euo pipefail
cd /workspace/hero
source env.sh
expected=${HERO_IDLE_SNAPSHOT_SHA256:-af5cfcf0398abd4211a1fdadd215793705c65eac04665cb5f7f1622d6060fb17}
if ! test -s training/idle-snapshots.ready; then
    until echo "$expected  tmp/sponge-idle-snapshots.tar" | sha256sum --status -c -; do sleep 30; done
    tar -xf tmp/sponge-idle-snapshots.tar -C training
    printf '%s\n' "$expected" >training/idle-snapshots.ready
    rm -f tmp/sponge-idle-snapshots.tar
fi
PYTHONPATH="$HERO/training/idle-deps:$HERO/training" training/Isaac-GR00T/.venv/bin/python -c 'import av,pyarrow,torchcodec;from gr00t.experiment.trainer import Gr00tTrainer'
exec python3 -u training/idle_worker.py
