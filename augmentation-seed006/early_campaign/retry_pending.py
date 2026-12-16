import fcntl,os,subprocess,time
from pathlib import Path
b=Path('/workspace/hero/augmentation/seed006_pilot/early_campaign')
with (b/'controller.lock').open('a+') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
# The previous collection finished. Resume only the repaired holdout condition.
with (b/'recovery_controller.log').open('ab') as log:
 p=subprocess.Popen(['python3',str(b/'launch.py')],cwd='/workspace/hero',env={**os.environ,'HERO_LAYOUTS':'holdout_g','HERO_SIM_WORKERS':'1'},stdout=log,stderr=subprocess.STDOUT)
 time.sleep(3)
 with (b/'recovery_convert.log').open('ab') as cv:
  c=subprocess.Popen(['/workspace/hero/tools/actenv/bin/python',str(b/'prepare_groot.py')],cwd='/workspace/hero',stdout=cv,stderr=subprocess.STDOUT)
 p.wait();c.wait()
