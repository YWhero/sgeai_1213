import csv,fcntl,json,os,random,shutil,subprocess,time
from pathlib import Path
root=Path('/workspace/hero'); out=root/'resume17/parallel';pilot=root/'augmentation/seed006_pilot'; revision=root/'seed_full/revision06'
lock=(out/'dispatch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def save(p,obj):
 tmp=p.with_suffix('.next');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)
jobs=[(l,s) for l,s in [('train_h','set_down_sponge'),('train_i','open_lid_handoff'),('train_k','wipe_front'),('train_h','close_lid'),('train_c','place_old_part'),('train_j','set_down_sponge'),('train_h','wipe_left_back_right'),('train_j','install_new_part'),('train_i','pick_new_part')]]
def folder(l,s):return pilot/'diverse_campaign/raw'/(l+'__'+s+'_resume17p')
active={};errors={};last=0;previous=None
for l,s in jobs:
 path=out/(l+'__'+s+'.json')
 if not path.exists():
  rng=random.Random(l+s+'resume17'); center=-12 if s=='open_lid_handoff' else -4 if s=='wipe_left_back_right' else 0
  save(path,[dict(case=6100+i,variant=[round(center+rng.uniform(-2,2),4),round(rng.uniform(-1.5,1.5),4),round(rng.uniform(-.06,.06),4)]) for i in range(6)])
def stats():
 cg=Path('/sys/fs/cgroup');usage=int((cg/'memory/memory.usage_in_bytes').read_text());limit=int((cg/'memory/memory.limit_in_bytes').read_text());mem=dict((k,int(v)) for k,v in (x.split() for x in (cg/'memory/memory.stat').read_text().splitlines()))
 gpu,free=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(','))
 cpu=int((cg/'cpuacct/cpuacct.usage').read_text())/1e9
 workers=0
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:args=p.read_bytes().split(b'\0')
  except (OSError,PermissionError):continue
  workers+=b'/workspace/hero/seed_full/revision06/server.py' in args
 return gpu,free,(limit-usage+mem.get('total_inactive_file',0))/2**30,shutil.disk_usage(root).free/2**30,cpu,workers
def launch(l,s):
 q=revision/'jobs'/('resume17p_'+l+'_'+s+'_'+str(time.time_ns()));q.mkdir(parents=True)
 (q/'10collect.py').write_text("import runpy\nrunpy.run_path("+repr(str(pilot/'diverse_campaign/collect.py'))+",init_globals=dict(env=env,raw=raw,task=task))\n")
 (q/'99stop.py').write_text("(queue/'stop').touch()\n")
 command=(revision/'server.sh').read_text().replace('"$HERO/chamber.json"',str(pilot/'wave5'/l/'chamber.json'))
 env=dict(os.environ,HERO_LAYOUT=l,HERO_SKILL=s,HERO_JOB_QUEUE=q.name,HERO_TARGET='3',HERO_CASE_PLAN=str(out/(l+'__'+s+'.json')),HERO_OUT_TAG='_resume17p')
 with (out/(l+'__'+s+'.log')).open('ab') as log:
  proc=subprocess.Popen(['bash','-c',command],cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
 return proc
while True:
 now=time.monotonic();gpu,free,ram,disk,cpu,workers=stats()
 cores=(cpu-previous[0])/(now-previous[1]) if previous else 0;previous=(cpu,now)
 for j,p in list(active.items()):
  if p.poll() is not None:
   if not (folder(*j)/'done.json').exists(): errors['/'.join(j)]=p.returncode
   del active[j]
 pending=[j for j in jobs if j not in active and '/'.join(j) not in errors and not (folder(*j)/'done.json').exists()]
 counts={}
 for l,s in jobs+[('train_d','wipe_left_back_right'),('train_d','set_down_sponge')]:
  d=folder(l,s) if l!='train_d' else pilot/'diverse_campaign/raw'/(l+'__'+s+'_resume17')
  rows=[json.loads(p.read_text()) for p in d.glob('case_*.json')]
  counts[l+'/'+s]=[len(rows),sum(r['accepted'] for r in rows),sum(v['accepted'] for r in rows for v in r.get('face_clips',{}).get('faces',{}).values())]
 state=dict(at=time.time(),gpu_pct=gpu,vram_free_mib=free,available_ram_gib=round(ram,1),disk_free_gib=round(disk,1),cpu_cores=round(cores,1),workers=workers,pending=pending,active={'/'.join(j):p.pid for j,p in active.items()},errors=errors,counts=counts)
 save(out/'status.json',state)
 with (out/'samples.jsonl').open('a') as f:f.write(json.dumps(state)+'\n')
 # Keep room for an in-flight worker's scene, images and final HDF5 copy.
 if pending and workers<5 and len(active)<5 and free>8000 and ram>20 and disk>28+4*workers and cores<27 and gpu<92 and now-last>45:
  j=pending[0];active[j]=launch(*j);last=now;print('launched',j,flush=True)
 if not active and not pending:break
 time.sleep(12)
