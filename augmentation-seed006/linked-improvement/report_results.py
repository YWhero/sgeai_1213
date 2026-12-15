"""Small result table; does not count comparison clips as new training data."""
from pathlib import Path
import json

base=Path(__file__).resolve().parent
rows=[]
for p in sorted((base/'trials').glob('*/*.json')):
    if p.name in ('progress.json','done.json'):continue
    d=json.loads(p.read_text());x=d.get('extraction',{});q=d.get('placement',{})
    if d['accepted']:failure=None
    elif not x.get('physically_held'):failure='extraction_grip'
    elif not x.get('better_base_than_seed'):failure='extraction_base_drift'
    else:failure=','.join(k for k,v in q.get('checks',{}).items() if not v) or 'file_audit'
    rows.append(dict(layout=d['layout'],method=d['method'],accepted=d['accepted'],extraction_accepted=d['extraction_accepted'],
        extraction_drift_mm=x.get('drift_mm'),extraction_drift_deg=x.get('drift_deg'),
        placement_drift_mm=q.get('drift_mm'),placement_drift_deg=q.get('drift_deg'),
        first_command_jump_mm=q.get('first_command_jump_mm'),failure=failure,seconds=d.get('seconds')))
(base/'comparison.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows))
