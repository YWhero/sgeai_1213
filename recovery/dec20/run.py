"""Single GPU queue. Run under nohup in /workspace/hero after copying this directory."""
import fcntl
import json
import os
import subprocess
import shutil
import sys
import time
from pathlib import Path


root = Path('/workspace/hero')
c = root / 'campaign1220'
p = root / 'augmentation/seed006_pilot'
code = Path(__file__).resolve().parent
feedback = '--wall-feedback' in sys.argv
bank = '--wall-bank' in sys.argv or feedback
yaw_pilot = '--setdown-yaw' in sys.argv
linked = '--setdown-linked' in sys.argv or yaw_pilot
shard = next((s for s in ('a','b') if '--floor-'+s in sys.argv),None)
alignment = '--wall-alignment' in sys.argv or bank
lane='floor-'+shard if shard else 'setdown-yaw' if yaw_pilot else 'setdown-linked' if linked else 'alignment' if bank else 'dock-comparison' if alignment else 'queue'
lock = (c/(lane+'.lock')).open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
record = c/(lane+'.json' if shard or linked else 'feedback.json' if feedback else 'bank-jobs.json' if bank else 'alignment.json' if alignment else 'jobs.json')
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
if alignment:
    baseline=list((p/'diverse_campaign/raw/train_d__wipe_left_back_right_c1220wallcontrol').glob('case_*.json'))
    if len(baseline)<2 or any(json.loads(r.read_text())['accepted'] for r in baseline):
        raise SystemExit('Two unsuccessful controls required for docking diagnosis')
    plan_rows=[('wall_alignment','train_d','wipe_left_back_right',
                [[-11.88132,y,-.00114] for y in [0.,.8,1.6]])]
    if bank:
        plan_rows=[('wall_bank_control','train_d','wipe_left_back_right',[[-11.88132,-.81226,-.00114]]),
                   ('wall_bank_pilot','train_d','wipe_left_back_right',[[-11.88132,y,-.00114] for y in [-.68,-.94]])]
        if feedback:
            previous=p/'diverse_campaign/raw/train_d__wipe_left_back_right_c1220wallbankcontrol/case_1220600.json'
            reference=json.loads(previous.read_text())
            assert not reference['accepted'] and reference['report']['wall_bank']['donor']==31013
            plan_rows=[('wall_bank_feedback_control','train_d','wipe_left_back_right',[[-11.88132,-.81226,-.00114]]*2)]
if linked:
    assert (c/'reference/front_400.h5').is_file()
    plan_rows=[('setdown_linked','train_d','set_down_sponge',[[.18,0.,0.]])]
    if yaw_pilot:
        ref=p/'diverse_campaign/raw/train_d__set_down_sponge_c1220setdownlinked/case_1220800.json'
        checks=json.loads(ref.read_text())['report']['checks']
        assert {k for k,v in checks.items() if not v}=={'base_drift'}
        plan_rows=[('setdown_yaw','train_d','set_down_sponge',[[.18,0,y] for y in [-.14,.14,-.28,.28]])]
if shard:
    plan_rows=[('floor_'+shard+str(i),'nominal','wipe_floor',[]) for i in range(3)]
for phase, layout, skill, variants in plan_rows:
    if state.get(phase,{}).get('status')=='finished':
        continue
    if shard:
        i=int(phase[-1])
        prior=c/('floor_'+shard+str(i-1) if i else 'floor')/'reopened_clips.json'
        if not prior.exists() or sum('control' not in x['file'] for x in json.loads(prior.read_text()))<2:
            break
        if shutil.disk_usage(root).free<22*2**30:
            break
    if phase=='floor_pilot':
        audited=c/'floor/reopened_clips.json'
        if not audited.exists() or not any(r['file']=='reverse3_control.h5' for r in json.loads(audited.read_text())):
            continue
    if phase=='wall_pilot':
        rows=(p/'diverse_campaign/raw/train_d__wipe_left_back_right_c1220wallcontrol').glob('case_*.json')
        if not any(json.loads(r.read_text())['accepted'] for r in rows):
            continue
    if phase=='wall_bank_pilot':
        rows=(p/'diverse_campaign/raw/train_d__wipe_left_back_right_c1220wallbankcontrol').glob('case_*.json')
        if not any(json.loads(r.read_text())['accepted'] for r in rows):
            continue
    job='c1220'+phase.replace('_','')
    tag='_'+job
    q=root/'seed_full/revision06/jobs'/job
    q.mkdir(parents=True,exist_ok=True)
    for stale in ['stop','10work.running','99stop.running','10work.failed','10work.done']:
        (q/stale).unlink(missing_ok=True)
    plan=c/(phase+'.json')
    plan.write_text(json.dumps([dict(case=1220000+100*(['wall_control','floor_control','setdown_pilot','wall_pilot','floor_pilot','wall_alignment','wall_bank_control','wall_bank_pilot','setdown_linked','setdown_yaw','wall_bank_feedback_control'].index(phase))+i,variant=v) for i,v in enumerate(variants)]))
    (q/'10work.py').write_text(f"import runpy\nrunpy.run_path({str(code/'work.py')!r},init_globals=dict(env=env,raw=raw,task=task))")
    if not (c/'smoke.json').exists():
        (q/'80smoke.py').write_text((code/'smoke.py').read_text())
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
