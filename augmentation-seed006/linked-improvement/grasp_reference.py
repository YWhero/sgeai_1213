"""Compare successful donors and linked trials without decoding camera video."""
from pathlib import Path
import json,h5py,numpy as np
from scipy.spatial.transform import Rotation as R
B=Path(__file__).resolve().parent;ROOT=Path('/workspace/hero')
def poses(v):
 a=np.repeat(np.eye(4)[None],len(v),axis=0);a[:,:3,3]=v[:,:3];a[:,:3,:3]=R.from_quat(v[:,3:]).as_matrix();return a
def metrics(rel):
 e=np.linalg.inv(rel[0])@rel
 return dict(translation_mm=float(np.linalg.norm(e[:,:3,3],axis=1).max()*1000),rotation_deg=float(np.rad2deg(R.from_matrix(e[:,:3,:3]).magnitude()).max()))
rows=[]
with h5py.File(ROOT/'seed_full/validated/seed_006/demo.h5') as h:
 g=h['data/demo_0'];a=g['actions'][:];hand=poses(np.c_[g['obs/eef_pos'][:,1],g['obs/eef_quat'][:,1]])
 part=poses(g['pre_action_states/rigid_object/Chamber002/root_pose'][:]);rel=np.linalg.inv(hand)@part
 for name,lo,hi in [('seed_extract_end',5007,5057),('seed_carry_and_settle',5057,5318),('seed_place_held',5318,5643)]:
  rows.append(dict(source=name,range=[lo,hi],grip=rel[lo].tolist(),closed_values=np.unique(a[lo:hi,15]).tolist(),**metrics(rel[lo:hi])))
for p in sorted(B.glob('*/train_*/*/detailed_trace.npz')):
 f=p.parent.with_suffix('.json')
 if not f.exists():continue
 d=json.loads(f.read_text());q=d.get('placement')
 if not q:continue
 a=np.load(p)['trace'];first=len(a)-451-50
 rel=np.linalg.inv(poses(a[:,40:47]))@poses(a[:,33:40]);err=np.linalg.inv(np.asarray(q['hand_to_part_at_extraction']))@rel
 slip=1000*np.linalg.norm(err[:,:3,3],axis=1);twist=np.rad2deg(R.from_matrix(err[:,:3,:3]).magnitude())
 hit=np.flatnonzero(slip[:first]>=10)
 rows.append(dict(source=str(p.relative_to(B)),accepted=d['accepted'],carry_frames=first,closed_values=np.unique(a[:first,15]).tolist(),
  carry_slip_mm=float(slip[:first].max()),carry_twist_deg=float(twist[:first].max()),first_slip_frame=int(hit[0]) if len(hit) else None,
  first_slip_time_s=float(hit[0]*.02) if len(hit) else None,
  grasp_at_start=q['hand_to_part_at_extraction'],grasp_at_dock=q['hand_to_part_at_dock']))
with h5py.File(ROOT/'data/ChamberServiceTask_1793172869923601/galbot_success.hdf5') as h:
 g=h['data/demo_0'];a=g['actions'][:]
 # Original states are post-action. Pair state[t] with obs[t+1] to avoid
 # attributing one-step tracking delay to slip.
 n=min(len(a)-1,len(g['states/rigid_object/Chamber002/root_pose'])-1)
 part_values=g['states/rigid_object/Chamber002/root_pose'][:n]
 hand_values=np.c_[g['obs/eef_pos'][1:n+1,1],g['obs/eef_quat'][1:n+1,1]]
 part=poses(part_values);rel=np.linalg.inv(poses(hand_values))@part
 z0=float(g['initial_state/rigid_object/Chamber002/root_pose'][0,2]);mask=(part_values[:,2]>z0+.05)&(a[:n,15]<0)
 changes=np.diff(np.r_[False,mask,False].astype(int));runs=list(zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)))
 longest=sorted(runs,key=lambda t:t[1]-t[0],reverse=True)[:3]
 for lo,hi in longest:
  if hi-lo<50:continue
  windows=[(i,metrics(rel[i:i+50])) for i in range(lo,hi-49,25)]
  i,best=min(windows,key=lambda x:x[1]['translation_mm'])
  rows.append(dict(source='public_batch1_success',range=[int(lo),int(hi)],stable_window=[int(i),int(i+50)],
   stable_window_metrics=best,closed_values=np.unique(a[lo:hi,15]).tolist(),grip=rel[i].tolist(),
   alignment='post state[t] paired with obs[t+1]; original convention retained'))
(B/'grasp_reference.json').write_text(json.dumps(rows,indent=2))
for r in rows:
 if r['source'].startswith(('seed_','public_')) or 'settled_' in r['source']:
  print(json.dumps({k:v for k,v in r.items() if 'grip' not in k and 'grasp' not in k}))
