import fcntl,os,subprocess,time
from pathlib import Path
b=Path('/workspace/hero/augmentation/seed006_pilot/diverse_campaign')
with (b/'controller.lock').open('a+') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
options={**os.environ,'HERO_SKILLS':'open_lid_handoff','HERO_LAYOUTS':'train_c,train_d,holdout_g',
 'HERO_CASES':'5,6,7,8,9','HERO_OPENING_FINE':'1','HERO_OUT_TAG':'_seed_dock_fine','HERO_SIM_WORKERS':'1'}
with (b/'fine_controller.log').open('ab') as log:
 p=subprocess.Popen(['python3',str(b/'launch.py')],cwd='/workspace/hero',env=options,stdout=log,stderr=subprocess.STDOUT)
 time.sleep(3)
 with (b/'fine_convert.log').open('ab') as cv:
  c=subprocess.Popen(['/workspace/hero/tools/actenv/bin/python',str(b/'prepare_groot.py')],cwd='/workspace/hero',
      env={**os.environ,'HERO_SKILL':'open_lid_handoff'},stdout=cv,stderr=subprocess.STDOUT)
 p.wait();c.wait()
