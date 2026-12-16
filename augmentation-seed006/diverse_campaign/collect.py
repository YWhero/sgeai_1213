"""Single-pass, independent manipulation augmentation with official Mimic core."""
import hashlib,json,os,runpy,sys,time,shutil
from pathlib import Path
import h5py,numpy as np
B=Path(__file__).resolve().parent;P=B.parent;L=P/'linked-improvement'
sys.path[:0]=[str(P/'wave4'),str(L)]
from config4 import SEED,atomic
from mimic_source import MimicSkillSource
from left_mimic_source import LeftMimicSkillSource
layout_name=os.environ['HERO_LAYOUT'];name=os.environ['HERO_SKILL'];tag=os.environ.get('HERO_OUT_TAG','')
assert not tag or tag.replace('_','').isalnum()
folder=B/'raw'/(layout_name+'__'+name+tag);folder.mkdir(parents=True,exist_ok=True)
scene=json.loads((P/'wave5'/layout_name/'scene_check.json').read_text());layout=scene['layout']
api=runpy.run_path(str(L/'campaign_probe.py'),init_globals=dict(env=env,raw=raw,task=task,layout=layout,scene_check=scene))
if name=='open_lid_handoff' and os.environ.get('HERO_OPENING_FINE')=='1':
 api['generate'].__globals__['CASES']={5:(-12,0,0),6:(-13,0,0),7:(-11,0,0),8:(-12,1,0),9:(-12,-1,0)}
plan=json.loads(Path(os.environ['HERO_CASE_PLAN']).read_text()) if os.environ.get('HERO_CASE_PLAN') else None
if plan:
 api['generate'].__globals__['CASES']={int(r['case']):r['variant'] for r in plan}
split='validation' if layout_name.startswith('holdout') else 'development' if layout_name=='nominal' else 'train'
target=int(os.environ.get('HERO_TARGET',1 if split!='train' else 3))
with h5py.File(SEED/'demo.h5') as h:
 g=h['data/demo_0'];skill=api['skills'][name];start,end=skill['start'],skill['stop']
 if name in ('open_lid_handoff','close_lid','wipe_front','wipe_left_back_right','install_new_part'):
  anchor=api['pose'](g['pre_action_states/articulation/Chamber001_01/root_pose'][start])
 else:
  asset=api['parts'].get(name,'spongebody')
  t=start if name=='pick_new_part' else end-1
  anchor=api['pose'](g['pre_action_states/rigid_object/'+asset+'/root_pose'][t])
 if name in ('open_lid_handoff','close_lid'):
  pair={side:cls(g,start,end,reference_pose=anchor) for side,cls in [('left',LeftMimicSkillSource),('right',MimicSkillSource)]}
  api['generate'].__globals__['official_pair']=pair
 else:api['generate'].__globals__['official_source']=MimicSkillSource(g,start,end,reference_pose=anchor)
 for case in ([int(r['case']) for r in plan] if plan else [int(x) for x in os.environ.get('HERO_CASES','0,1,2,3,4').split(',')]):
  rows=[json.loads(p.read_text()) for p in sorted(folder.glob('case_*.json'))]
  if sum(r['accepted'] for r in rows)>=target:break
  if plan and len(rows)>=8 and sum(r['accepted'] for r in rows[-8:])<2:break
  # A failed nominal replay needs repair, not a larger failed batch.
  if split=='development' and rows:break
  dest=folder/f'case_{case:03d}.json'
  if dest.exists():continue
  while shutil.disk_usage(B).free<18*2**30:time.sleep(30)
  tmp=dest.with_suffix('.partial');beg=time.monotonic()
  row=dict(accepted=False,skill=name,layout=layout_name,split=split,condition=dict(scene=layout,case=case),
    generator='official Isaac Lab Mimic',source='seed_006',linked_episode=False)
  try:
   with h5py.File(tmp,'w') as cap:
    report=api['generate'](g,name,case,cap)
    cap.attrs['joint_names']=json.dumps(list(raw.scene['robot'].data.joint_names))
    for key in ('skill','layout','split','generator','source'):cap.attrs[key]=row[key]
    cap.attrs['condition']=json.dumps(row['condition']);cap.attrs['validation']=json.dumps(report)
    if name=='wipe_left_back_right':
     export=runpy.run_path(str(B/'wall_clips.py'))['export_faces']
     archive=B/'wall_faces'/folder.name/dest.with_suffix('.h5').name
     row['face_clips']=export(cap,archive,row,report,api['audit_groups'])
     row['face_archive']=str(archive.relative_to(B))
   row['report']=report
   row['accepted']=bool(report['passed'] and api['audit_file'](tmp))
   if row['accepted']:
    p=dest.with_suffix('.h5');tmp.replace(p)
    with p.open('rb') as f:row['sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    row['bytes']=p.stat().st_size
  finally:tmp.unlink(missing_ok=True)
  row['seconds']=time.monotonic()-beg;atomic(dest,row)
  print('DIVERSE',layout_name,name,case,row['accepted'],flush=True)
rows=[json.loads(p.read_text()) for p in folder.glob('case_*.json')]
atomic(folder/'done.json',dict(attempted=len(rows),accepted=sum(r['accepted'] for r in rows),target=target))
