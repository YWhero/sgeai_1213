"""Finish active rollouts, reserve GPU for N1.7 smoke training, then resume collection."""
import fcntl,json,os,signal,subprocess,time
from pathlib import Path
R=Path('/workspace/hero');T=R/'training';B=R/'augmentation/seed006_pilot/diverse_campaign'
lock=(T/'n17_queue.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def status(**values):
 p=T/'n17_queue_status.next';p.write_text(json.dumps(values,indent=2));p.replace(T/'n17_queue_status.json')
def controller():
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:a=p.read_bytes().split(b'\0')
  except OSError:continue
  if len(a)>1 and a[0].endswith(b'python3') and a[1]==b'augmentation/seed006_pilot/diverse_campaign/launch.py':return int(p.parent.name)
 return None
def alive(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().split(') ')[1][0] not in ('Z','X')
 except FileNotFoundError:return False
pid=controller();workers=[]
try:
 if pid:
  os.kill(pid,signal.SIGSTOP)
  q=json.loads((B/'status.json').read_text());workers=list(q['active'].values())
 status(phase='finishing active rollouts before N1.7 smoke',workers=workers,controller=pid)
 deadline=time.monotonic()+3600
 while any(alive(p) for p in workers):
  if time.monotonic()>deadline:raise TimeoutError('Active rollouts did not finish')
  time.sleep(15)
 while int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())<30000:time.sleep(10)
 status(phase='N1.7 smoke training',steps=20)
 env={**os.environ,'HF_HOME':str(T/'hf-public'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
   'HF_HUB_DISABLE_IMPLICIT_TOKEN':'1','NO_ALBUMENTATIONS_UPDATE':'1','WANDB_DISABLED':'true',
   'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','TOKENIZERS_PARALLELISM':'false'}
 with (T/'n17_smoke_current.log').open('ab') as log:
  code=subprocess.call(['bash',str(T/'run_sponge_smoke.sh')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
 status(phase='smoke completed' if code==0 else 'smoke failed; collection resumed',returncode=code)
finally:
 if pid and alive(pid):os.kill(pid,signal.SIGCONT)
