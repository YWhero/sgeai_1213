"""Two independent simulator processes avoid preceding-case reset history."""
import fcntl,json,os,shutil,subprocess,time
from pathlib import Path
B=Path('/workspace/hero/augmentation/seed006_pilot/linked-improvement');ROOT=Path('/workspace/hero');R6=ROOT/'seed_full/revision06'
layout=os.environ.get('HERO_REPAIR_LAYOUT','train_j')
assert layout in ('train_j','train_c')
lock=(B/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
base=dict(variant='lift3',phase_scale=1,placement_clearance_m=.003,slow_carry=True,release_body_frame=True,left_m=0,forward_m=0,placement_case=2,rng_seed=17,control_frame_compensation=True)
recipes=[dict(base,name='isolated_stationary_nominal',stationary_carry_steps=446),dict(base,name='isolated_normal_nominal',slow_carry=False)]
experiment=os.environ.get('HERO_REPAIR_EXPERIMENT','carry')
if experiment=='reference_speed':
    recipes=[dict(base,name='reference_speed075',slow_carry=False,carry_speed=.75,settled_endpoint=True),
             dict(base,name='reference_speed085',slow_carry=False,carry_speed=.85,settled_endpoint=True),
             dict(base,name='reference_speed065',slow_carry=False,carry_speed=.65,settled_endpoint=True)]
if experiment=='dockalign':
    assert layout=='train_c'
    target=[0.5736669898033142,-0.993303656578064,0.03196188807487488,-4.005059599876404e-05,3.810971975326538e-05,0.7217690348625183,0.6921343207359314]
    recipes=[dict(base,name='isolated_align08',slow_carry=False,dock_target_pose=target,dock_align_speed=.08),
             dict(base,name='isolated_align12',slow_carry=False,dock_target_pose=target,dock_align_speed=.12)]
if experiment=='dockfeedback':
    assert layout=='train_c'
    target=[0.5736669898033142,-0.993303656578064,0.03196188807487488,-4.005059599876404e-05,3.810971975326538e-05,0.7217690348625183,0.6921343207359314]
    recipes=[dict(base,name='isolated_feedback08',slow_carry=False,dock_target_pose=target,dock_align_speed=.08)]
if experiment=='settled_normal':
    recipes=[dict(base,name='settled_normal_v1',slow_carry=False,settled_endpoint=True)]
if experiment=='settled_endpoint':
    recipes=[dict(base,name='settled_endpoint_v1',slow_carry=True,settled_endpoint=True)]
if experiment=='dockslow02':
    assert layout=='train_c'
    target=[0.5736669898033142,-0.993303656578064,0.03196188807487488,-4.005059599876404e-05,3.810971975326538e-05,0.7217690348625183,0.6921343207359314]
    recipes=[dict(base,name='isolated_slow02',slow_carry=False,dock_target_pose=target,dock_align_speed=.02,stow_retract_m=.08)]
if experiment=='dockstow20':
    assert layout=='train_c'
    target=[0.5736669898033142,-0.993303656578064,0.03196188807487488,-4.005059599876404e-05,3.810971975326538e-05,0.7217690348625183,0.6921343207359314]
    recipes=[dict(base,name='isolated_stow20',slow_carry=False,dock_target_pose=target,dock_align_speed=.08,
                  stow_retract_m=.20,stow_inward_m=.08,stow_lift_m=.03)]
if experiment=='dockstow':
    assert layout=='train_c'
    target=[0.5736669898033142,-0.993303656578064,0.03196188807487488,-4.005059599876404e-05,3.810971975326538e-05,0.7217690348625183,0.6921343207359314]
    recipes=[dict(base,name='isolated_stow08',slow_carry=False,dock_target_pose=target,dock_align_speed=.08,stow_retract_m=.08)]
if experiment=='docksteady':
    assert layout=='train_c'
    target=[0.5715869069099426,-0.9880895018577576,0.032018668949604034,1.1615455150604248e-05,-5.653500556945801e-05,0.7331762313842773,0.6800388693809509]
    recipes=[dict(base,name='isolated_steady08',slow_carry=False,dock_target_pose=target,dock_align_speed=.08)]
def report(n):return B/'carryprobe'/layout/(n+'.json')
pending=[r for r in recipes if not report(r['name']).exists()];active={};failed=[];last=0.
while pending or active:
    for n,p in list(active.items()):
        if p.poll() is not None:
            del active[n]
            if not report(n).exists():failed.append(n)
    cg=Path('/sys/fs/cgroup');st=dict(x.split() for x in (cg/'memory.stat').read_text().splitlines())
    free_ram=int((cg/'memory.max').read_text())-int((cg/'memory.current').read_text())+int(st['inactive_file'])
    free_gpu=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    if pending and len(active)<2 and free_ram>10*2**30 and free_gpu>7200 and shutil.disk_usage(B).free>18*2**30 and time.monotonic()-last>35:
        r=pending.pop(0);n=r['name'];recipe=B/(n+'_recipe.json');recipe.write_text(json.dumps([r]))
        q=R6/'jobs'/(n+'_'+str(time.time_ns()));q.mkdir(parents=True)
        (q/'10trial.py').write_text("import runpy\nrunpy.run_path("+repr(str(B/'run_trials.py'))+",init_globals=dict(env=env,raw=raw,task=task))\n")
        (q/'99stop.py').write_text("(queue/'stop').touch()\n")
        cmd=(R6/'server.sh').read_text().replace('"$HERO/chamber.json"',str(B.parent/'wave5'/layout/'chamber.json'))
        with (B/(n+'.log')).open('ab') as log:
            active[n]=subprocess.Popen(['bash','-c',cmd],cwd=ROOT,env={**os.environ,'HERO_REPAIR_GROUP':'carryprobe','HERO_REPAIR_RECIPE':str(recipe),'HERO_LAYOUT':layout,'HERO_JOB_QUEUE':q.name},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        last=time.monotonic()
    data=dict(active={n:p.pid for n,p in active.items()},pending=[r['name'] for r in pending],failed=failed,finished=[r['name'] for r in recipes if report(r['name']).exists()])
    tmp=B/('isolated_'+layout+'_'+experiment+'_status.next');tmp.write_text(json.dumps(data,indent=2));tmp.replace(B/('isolated_'+layout+'_'+experiment+'_status.json'))
    if active or pending:time.sleep(10)
if failed:raise SystemExit(1)
