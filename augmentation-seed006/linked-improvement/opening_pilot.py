import sys,runpy,json,hashlib,time
from pathlib import Path
import h5py
B=Path(__file__).resolve().parent;P=B.parent
sys.path[:0]=[str(B),str(P/'wave4')]
from config4 import SEED,atomic
from mimic_source import MimicSkillSource
from left_mimic_source import LeftMimicSkillSource
scene=json.loads((P/'wave5/train_c/scene_check.json').read_text())
api=runpy.run_path(str(B/'opening_probe.py'),init_globals=dict(env=env,raw=raw,task=task,layout=scene['layout'],scene_check=scene))
out=B/'opening_pilot';out.mkdir(exist_ok=True)
with h5py.File(SEED/'demo.h5') as h:
 g=h['data/demo_0'];skill=api['skills']['open_lid_handoff'];start,end=skill['start'],skill['stop']
 pair=dict(left=LeftMimicSkillSource(g,start,end,'articulation/Chamber001_01'),right=MimicSkillSource(g,start,end,'articulation/Chamber001_01'))
 api['generate'].__globals__['official_pair']=pair
 for case in [0,1,2]:
  dest=out/f'case_{case:02d}.json'
  if dest.exists():continue
  tmp=dest.with_suffix('.partial');beg=time.monotonic()
  try:
   with h5py.File(tmp,'w') as cap:
    report=api['generate'](g,'open_lid_handoff',case,cap)
    cap.attrs['skill']='open_lid_handoff';cap.attrs['layout']='train_c';cap.attrs['split']='development'
    cap.attrs['joint_names']=json.dumps(list(raw.scene['robot'].data.joint_names))
    cap.attrs['validation']=json.dumps(report)
   accepted=bool(report['passed'] and api['audit_file'](tmp))
   row=dict(accepted=accepted,report=report,seconds=time.monotonic()-beg,split='development')
   if accepted:
    p=dest.with_suffix('.h5');tmp.replace(p)
    with p.open('rb') as f:row['sha256']=hashlib.file_digest(f,'sha256').hexdigest()
   atomic(dest,row)
   print('OPENING_PILOT',case,accepted,flush=True)
  finally:tmp.unlink(missing_ok=True)
