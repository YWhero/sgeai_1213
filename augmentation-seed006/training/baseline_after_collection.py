"""Run a first N1.7 sponge baseline only after smoke success and current collection."""
import fcntl,json,os,shutil,subprocess,time
from pathlib import Path
R=Path('/workspace/hero');T=R/'training';B=R/'augmentation/seed006_pilot/diverse_campaign'
lock=(T/'baseline_queue.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def report(**value):
 p=T/'baseline_status.next';p.write_text(json.dumps(value,indent=2));p.replace(T/'baseline_status.json')
deadline=time.monotonic()+4*3600
while True:
 smoke=json.loads((T/'n17_queue_status.json').read_text())
 q=json.loads((B/'status.json').read_text())
 if smoke['phase'].startswith('smoke failed'):
  report(phase='blocked by smoke failure');raise SystemExit(1)
 if smoke['phase']=='smoke completed' and not q.get('active') and not q.get('pending'):break
 if time.monotonic()>deadline:report(phase='timed out waiting for collection');raise SystemExit(1)
 report(phase='waiting for smoke and collection');time.sleep(20)
for skill,dataset in [('extract_old_part','extract_round1'),('pick_sponge','sponge_round1')]:
 info=json.loads((T/'datasets'/dataset/'train/meta/info.json').read_text());assert info['total_episodes']>=20
 while shutil.disk_usage(R).free<22*2**30:report(phase='waiting for disk reclamation');time.sleep(30)
 while int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())<30000:time.sleep(15)
 cmd=[str(T/'Isaac-GR00T/.venv/bin/python'),str(T/'launch_n17_local.py'),
  '--base-model-path',str(T/'models/GR00T-N1.7-3B-local'),
  '--dataset-path',str(T/'datasets'/dataset/'train'),'--embodiment-tag','new_embodiment',
  '--modality-config-path',str(R/'augmentation/seed006_pilot/parallel_campaign/galbot_groot_config.py'),
  '--output-dir',str(T/'runs'/(skill+'_n17_baseline500')),'--num-gpus','1','--global-batch-size','1',
  '--gradient-accumulation-steps','4','--max-steps','500','--save-steps','500','--save-total-limit','1',
  '--save-only-model','--dataloader-num-workers','2','--episode-sampling-rate','1.0',
  '--shard-size','256','--num-shards-per-epoch','100','--no-use-wandb']
 env={**os.environ,'HF_HOME':str(T/'hf-public'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
  'HF_HUB_DISABLE_IMPLICIT_TOKEN':'1','NO_ALBUMENTATIONS_UPDATE':'1','WANDB_DISABLED':'true',
  'PYTORCH_ALLOC_CONF':'expandable_segments:True','TOKENIZERS_PARALLELISM':'false'}
 report(phase='training',skill=skill,steps=500,episodes=info['total_episodes'],effective_batch=4)
 with (T/(skill+'_baseline500.log')).open('ab') as log:
  code=subprocess.call(cmd,cwd=T/'Isaac-GR00T',env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
 report(phase='training completed; policy rollout evaluation pending' if code==0 else 'training failed',skill=skill,returncode=code)
 if code:raise SystemExit(code)
