"""Record observed production and distinguish case outcomes from per-face clips."""
from collections import Counter
from pathlib import Path
from datetime import datetime,timezone
import json,statistics,time
root=Path('/workspace/hero');base=root/'augmentation/seed006_pilot/diverse_campaign';out=root/'resume17/parallel'
started=time.time()
while True:
 now=time.time()
 samples=[json.loads(l) for l in (out/'samples.jsonl').read_text().splitlines() if l.endswith('}')]
 recent=[s for s in samples if s['at']>=now-180]
 cases=[];masks=Counter()
 for p in (base/'raw').glob('*_resume17*/case_*.json'):
  r=json.loads(p.read_text());faces=r.get('face_clips',{}).get('faces',{})
  for f,v in faces.items():
   if v['accepted']:masks[f]+=1
  cases.append((p.stat().st_mtime,r['accepted']))
 done=sum(t>=now-900 for t,_ in cases);passed=sum(t>=now-900 and ok for t,ok in cases)
 mins=min(15,(now-samples[0]['at'])/60)
 state=dict(utc=datetime.now(timezone.utc).isoformat(),finished_cases=len(cases),accepted_cases=sum(ok for _,ok in cases),qualified_faces=dict(masks),
    window_minutes=round(mins,2),cases_in_window=done,accepted_in_window=passed,
    gpu_mean_pct=round(statistics.mean(s['gpu_pct'] for s in recent),1) if recent else None,
    cpu_mean_cores=round(statistics.mean(s['cpu_cores'] for s in recent),1) if recent else None,
    active_recordings={str(p.relative_to(base/'raw')):round(p.stat().st_size/2**20) for p in (base/'raw').glob('*_resume17*/*.partial') if p.exists()})
 tmp=out/'production.next';tmp.write_text(json.dumps(state));tmp.replace(out/'production.json')
 if now-started>60 and now-samples[-1]['at']>180 and not state['active_recordings']:break
 time.sleep(20)
