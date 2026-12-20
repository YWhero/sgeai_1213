"""Single GPU queue. Run under nohup in /workspace/hero after copying this directory."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


root = Path('/workspace/hero')
c = root / 'campaign1220'
p = root / 'augmentation/seed006_pilot'
code = Path(__file__).resolve().parent
lock = (c/'queue.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
record = c/'jobs.json'
state = json.loads(record.read_text()) if record.exists() else {}


def save():
    temp = record.with_suffix('.partial')
    temp.write_text(json.dumps(state, indent=2))
    temp.replace(record)


while not (root/'migration/base.ready').exists():
    time.sleep(10)

plan_rows = [
    ('wall_control','train_d','wipe_left_back_right',[[-11.88132,-.81226,-.00114]]*2),
    ('floor_control','nominal','wipe_floor',[]),
    ('setdown_pilot','nominal','set_down_sponge',[[.18,0,0]]),
    ('wall_pilot','train_d','wipe_left_back_right',[[x,-.81226,-.00114] for x in [-11.72,-12.04,-11.57,-12.19]]),
    ('floor_pilot','nominal','wipe_floor',[]),
]
if '--wall-alignment' in sys.argv:
    baseline=list((p/'diverse_campaign/raw/train_d__wipe_left_back_right_c1220wallcontrol').glob('case_*.json'))
    if len(baseline)<2 or any(json.loads(r.read_text())['accepted'] for r in baseline):
        raise SystemExit('Two unsuccessful controls required for docking diagnosis')
    plan_rows=[('wall_alignment','train_d','wipe_left_back_right',
                [[-11.88132,y,-.00114] for y in [0.,.8,1.6]])]
for phase, layout, skill, variants in plan_rows:
    if state.get(phase,{}).get('status')=='finished':
        continue
    if phase=='floor_pilot':
        audited=c/'floor/reopened_clips.json'
        if not audited.exists() or not any(r['file']=='reverse3_control.h5' for r in json.loads(audited.read_text())):
            continue
    if phase=='wall_pilot':
        rows=(p/'diverse_campaign/raw/train_d__wipe_left_back_right_c1220wallcontrol').glob('case_*.json')
        if not any(json.loads(r.read_text())['accepted'] for r in rows):
            continue
    job='c1220'+phase.replace('_','')
    tag='_'+job
    q=root/'seed_full/revision06/jobs'/job
    q.mkdir(parents=True,exist_ok=True)
    for stale in ['stop','10work.running','99stop.running','10work.failed']:
        (q/stale).unlink(missing_ok=True)
    plan=c/(phase+'.json')
    plan.write_text(json.dumps([dict(case=1220000+100*(['wall_control','floor_control','setdown_pilot','wall_pilot','floor_pilot','wall_alignment'].index(phase))+i,variant=v) for i,v in enumerate(variants)]))
    (q/'10work.py').write_text(f"import runpy\nrunpy.run_path({str(code/'work.py')!r},init_globals=dict(env=env,raw=raw,task=task))")
    (q/'99stop.py').write_text("(queue/'stop').touch()")
    config=p/'wave5'/layout/'chamber.json' if layout!='nominal' else root/'chamber.json'
    env=dict(os.environ,HERO_PHASE=phase,HERO_LAYOUT=layout,HERO_SKILL=skill,HERO_OUT_TAG=tag,
             HERO_JOB_QUEUE=job,HERO_CASE_PLAN=str(plan),HERO_TARGET='10')
    launcher=(root/'seed_full/revision06/server.sh').read_text().replace('"$HERO/chamber.json"',str(config))
    log=root/'logs'/(job+'.log')
    state[phase]=dict(status='running',started=time.time(),log=str(log.relative_to(root)))
    save()
    with log.open('ab') as stream:
        rc=subprocess.run(['bash','-c',launcher],env=env,cwd=root,stdout=stream,stderr=subprocess.STDOUT).returncode
    done=(q/'10work.done').exists() and not (q/'10work.failed').exists()
    state[phase].update(status='finished' if done else 'error',exit_code=rc,ended=time.time())
    save()
    if not done and 'OFFICIAL_READY' not in log.read_text(errors='replace'):
        raise SystemExit('Environment did not become ready: '+str(log))
