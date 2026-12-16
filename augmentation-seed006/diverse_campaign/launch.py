"""Detached resource-aware multi-skill queue; resumable after SSH disconnect."""
import fcntl,json,os,shutil,subprocess,time
from pathlib import Path
B=Path(__file__).resolve().parent;R=Path('/workspace/hero');R6=R/'seed_full/revision06'
lock=(B/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
skills=os.environ.get('HERO_SKILLS','place_old_part,set_down_sponge,pick_new_part,install_new_part,close_lid,wipe_front').split(',')
layouts=os.environ.get('HERO_LAYOUTS','train_c,train_d,holdout_g').split(',')
jobs=[(layout,skill) for layout in layouts for skill in skills];tag=os.environ.get('HERO_OUT_TAG','')
assert not tag or tag.replace('_','').isalnum()
limit=int(os.environ.get('HERO_SIM_WORKERS','4'));active={};failed=[];last=0.
pending=[j for j in jobs if not (B/'raw'/('__'.join(j)+tag)/'done.json').exists()]
while pending or active:
 for n,p in list(active.items()):
  if p.poll() is not None:
   del active[n]
   if not (B/'raw'/n/'done.json').exists():failed.append(n)
 cg=Path('/sys/fs/cgroup');st=dict(x.split() for x in (cg/'memory.stat').read_text().splitlines())
 free=int((cg/'memory.max').read_text())-int((cg/'memory.current').read_text())+int(st['inactive_file'])
 gpu=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
 if pending and len(active)<limit and free>14*2**30 and gpu>7200 and shutil.disk_usage(B).free>20*2**30 and time.monotonic()-last>35:
  layout,skill=pending.pop(0);n=layout+'__'+skill+tag;q=R6/'jobs'/('diverse_'+n+'_'+str(time.time_ns()));q.mkdir(parents=True)
  (q/'10collect.py').write_text('import runpy\nrunpy.run_path('+repr(str(B/'collect.py'))+',init_globals=dict(env=env,raw=raw,task=task))\n')
  (q/'99stop.py').write_text("(queue/'stop').touch()\n")
  command=(R6/'server.sh').read_text().replace('"$HERO/chamber.json"',str(B.parent/'wave5'/layout/'chamber.json'))
  d=B/'raw'/n;d.mkdir(parents=True,exist_ok=True)
  with (d/'worker.log').open('ab') as log:
   active[n]=subprocess.Popen(['bash','-c',command],cwd=R,env={**os.environ,'HERO_LAYOUT':layout,'HERO_SKILL':skill,'HERO_JOB_QUEUE':q.name},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
  last=time.monotonic()
 tmp=B/'status.next';tmp.write_text(json.dumps(dict(active={n:p.pid for n,p in active.items()},pending=pending,failed=failed),indent=2));tmp.replace(B/'status.json')
 if pending or active:time.sleep(10)
