set -eu
source /workspace/hero/env.sh
exec 9>resume17/queue.lock
flock -n 9
while ! grep -q 'Restored datasets verified' logs/restore-B.log; do
 if ! kill -0 "$(cat logs/restore-B.pid)" 2>/dev/null; then echo 'Restore exited, inspect logs/restore-B.log'; exit 2; fi
 sleep 10
done
p=$HERO/augmentation/seed006_pilot
for skill in wipe_left_back_right set_down_sponge; do
 export HERO_LAYOUT=train_d HERO_SKILL=$skill HERO_OUT_TAG=_resume17 HERO_TARGET=3 HERO_CASE_PLAN=$HERO/resume17/$skill.json
 dest=$p/diverse_campaign/raw/train_d__${skill}_resume17
 if test -e "$dest/done.json"; then continue; fi
 export HERO_JOB_QUEUE="resume17_${skill}_$(date +%s)"
 q=$HERO/seed_full/revision06/jobs/$HERO_JOB_QUEUE
 mkdir -p "$q"
 echo "import runpy;runpy.run_path('$p/diverse_campaign/collect.py',init_globals=dict(env=env,raw=raw,task=task))" > "$q/10collect.py"
 echo "(queue/'stop').touch()" > "$q/99stop.py"
 sed "s|\$HERO/chamber.json|$p/wave5/train_d/chamber.json|" "$HERO/seed_full/revision06/server.sh" > resume17/worker.sh
 bash resume17/worker.sh > "logs/resume17_$skill.log" 2>&1
 test -f "$q/10collect.done" && test -f "$dest/done.json" || exit 3
 cat "$dest/done.json"
done
