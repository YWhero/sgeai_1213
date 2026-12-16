from pathlib import Path
import fcntl,os
base=Path('/workspace/hero/augmentation/seed006_pilot/linked-improvement')
with (base/'controller.lock').open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX)
 for name in os.environ['HERO_REPAIR_LAYOUTS'].split(','):
  p=base/'trials'/name/'done.json'
  if p.exists():p.replace(p.with_suffix('.round1'))
os.execv('/workspace/hero/tools/viewenv/bin/python',['python',str(base/'launch_trials.py')])
