"""Bounded detached paired trials; one persistent official simulator per layout."""
import fcntl
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

base=Path(__file__).resolve().parent;root=Path('/workspace/hero');r6=root/'seed_full/revision06'
names=os.environ['HERO_REPAIR_LAYOUTS'].split(',')
group=os.environ.get('HERO_REPAIR_GROUP','trials')
assert group in ('trials','validation','diagnostics','framefix','carryprobe')
lock=(base/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
pending=[n for n in names if not (base/group/n/'done.json').exists()]
active={};attempts={n:0 for n in names};failed=[];last_start=0.
def done(n):return (base/group/n/'done.json').exists()
def atomic(p,d):
    t=p.with_suffix('.next');t.write_text(json.dumps(d,indent=2));t.replace(p)
while pending or active:
    for n,proc in list(active.items()):
        if proc.poll() is not None:
            del active[n]
            if not done(n):
                if attempts[n]<2:pending.append(n)
                else:failed.append(n)
    cg=Path('/sys/fs/cgroup');stats=dict(x.split() for x in (cg/'memory.stat').read_text().splitlines())
    ram=int((cg/'memory.max').read_text())-int((cg/'memory.current').read_text())+int(stats['inactive_file'])
    gpu=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    if pending and len(active)<2 and gpu>7200 and ram>9*2**30 and shutil.disk_usage(base).free>14*2**30 and time.monotonic()-last_start>32:
        n=pending.pop(0);attempts[n]+=1
        queue=r6/'jobs'/('repair_'+n+'_'+str(time.time_ns()));queue.mkdir(parents=True)
        (queue/'10repair.py').write_text("import runpy\nrunpy.run_path("+repr(str(base/'run_trials.py'))+",init_globals=dict(env=env,raw=raw,task=task))\n")
        (queue/'99stop.py').write_text("(queue/'stop').touch()\n")
        command=(r6/'server.sh').read_text().replace('"$HERO/chamber.json"',str(base.parent/'wave5'/n/'chamber.json'))
        folder=base/group/n;folder.mkdir(parents=True,exist_ok=True)
        with (folder/'worker.log').open('ab') as log:
            active[n]=subprocess.Popen(['bash','-c',command],cwd=root,env={**os.environ,'HERO_LAYOUT':n,'HERO_JOB_QUEUE':queue.name},
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        last_start=time.monotonic()
    atomic(base/('status.json' if group=='trials' else group+'_status.json'),dict(active={n:p.pid for n,p in active.items()},pending=pending,failed=failed,finished=[n for n in names if done(n)]))
    if pending or active:time.sleep(10)
if failed:raise SystemExit(1)
