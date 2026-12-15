"""Detached bounded collection, with resource limits and restartable journals."""
import fcntl,json,os,shutil,subprocess,time
from pathlib import Path
BASE=Path(__file__).resolve().parent;ROOT=Path('/workspace/hero');R6=ROOT/'seed_full/revision06'
lock=(BASE/'collection.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
names=['train_c_r2','train_d_r2','train_e_r2','train_f_r2']
def done(n):return (BASE/'raw'/n/'done.json').exists()
pending=[n for n in names if not done(n)];active={};attempts={n:0 for n in names};failed=[];last=0.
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
    if pending and len(active)<4 and ram>14*2**30 and gpu>7200 and shutil.disk_usage(BASE).free>20*2**30 and time.monotonic()-last>35:
        n=pending.pop(0);attempts[n]+=1
        q=R6/'jobs'/('production_'+n+'_'+str(time.time_ns()));q.mkdir(parents=True)
        (q/'10collect.py').write_text("import runpy\nrunpy.run_path("+repr(str(BASE/'collect.py'))+",init_globals=dict(env=env,raw=raw,task=task))\n")
        (q/'99stop.py').write_text("(queue/'stop').touch()\n")
        command=(R6/'server.sh').read_text().replace('"$HERO/chamber.json"',str(BASE.parent/'wave5'/n.split('_r2')[0]/'chamber.json'))
        folder=BASE/'raw'/n;folder.mkdir(parents=True,exist_ok=True)
        with (folder/'worker.log').open('ab') as log:
            active[n]=subprocess.Popen(['bash','-c',command],cwd=ROOT,env={**os.environ,'HERO_LAYOUT':n,'HERO_JOB_QUEUE':q.name},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        last=time.monotonic()
    results={}
    for n in names:
        rows=[json.loads(f.read_text()) for f in (BASE/'raw'/n).glob('case_*.json')]
        results[n]=dict(accepted=sum(r['accepted'] for r in rows),attempted=len(rows),target=45 if n.endswith('_r2') else (8 if n=='holdout_g' else 30))
    status=dict(active={n:p.pid for n,p in active.items()},pending=pending,failed=failed,finished=[n for n in names if done(n)],results=results)
    temp=BASE/'status.next';temp.write_text(json.dumps(status,indent=2));temp.replace(BASE/'status.json')
    if active or pending:time.sleep(10)
if failed:raise SystemExit(1)
