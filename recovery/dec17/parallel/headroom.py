"""Try one short extra batch only while five workers leave measured capacity."""
from pathlib import Path
import json,os,time,subprocess,statistics
root=Path('/workspace/hero'); out=root/'resume17/parallel';p=root/'augmentation/seed006_pilot';r=root/'seed_full/revision06'
for _ in range(60):
 rows=[json.loads(x) for x in (out/'samples.jsonl').read_text().splitlines() if x.endswith('}')]
 window=rows[-5:]
 if len(window)==5 and all(s['workers']==5 for s in window) and statistics.mean(s['cpu_cores'] for s in window)<24.5 and max(s['gpu_pct'] for s in window)<80 and min(s['vram_free_mib'] for s in window)>9000 and min(s['disk_free_gib'] for s in window)>45 and min(s['available_ram_gib'] for s in window)>22:break
 time.sleep(12)
else:raise SystemExit('No sustained capacity for a sixth worker')
l='train_d';s='close_lid';plan=out/'headroom_plan.json';plan.write_text(json.dumps([{'case':6200,'variant':[1.125,-.375,.02]},{'case':6201,'variant':[-.875,.625,-.04]}]))
q=r/'jobs'/('resume17_extra_'+str(time.time_ns()));q.mkdir()
(q/'10collect.py').write_text("import runpy\nrunpy.run_path("+repr(str(p/'diverse_campaign/collect.py'))+",init_globals=dict(env=env,raw=raw,task=task))\n")
(q/'99stop.py').write_text("(queue/'stop').touch()")
env=dict(os.environ,HERO_LAYOUT=l,HERO_SKILL=s,HERO_OUT_TAG='_resume17p',HERO_TARGET='2',HERO_CASE_PLAN=str(plan),HERO_JOB_QUEUE=q.name)
start=time.time();print('starting sixth worker',start,flush=True)
with (out/'headroom_worker.log').open('ab') as log:
 proc=subprocess.run(['bash','-c',(r/'server.sh').read_text().replace('"$HERO/chamber.json"',str(p/'wave5'/l/'chamber.json'))],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
done=p/'diverse_campaign/raw/train_d__close_lid_resume17p/done.json'
print('elapsed seconds',round(time.time()-start), 'result',done.read_text() if done.exists() else 'incomplete',flush=True)
