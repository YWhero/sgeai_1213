"""Build object-relative bimanual references aligned to pre-action observations."""
from pathlib import Path
import json,sys,h5py,numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.linalg import logm,expm
def poses(pos,quat):
 shape=pos.shape[:-1];t=np.tile(np.eye(4),(*shape,1,1));t[...,:3,:3]=R.from_quat(quat.reshape(-1,4)).as_matrix().reshape(*shape,3,3);t[...,:3,3]=pos;return t
def pose(arr):return poses(arr[...,:3],arr[...,3:7])
def dataset(g,k,v):
 return g.create_dataset(k,data=v,compression='gzip',compression_opts=1,shuffle=True)
def generate(folder,scene):
 scene=json.loads(scene.read_text());skills=json.loads((folder/'skills.json').read_text())['skills']
 refs=['lid','old_part','tray','sponge','chamber','chamber','chamber','table','replacement_part','chamber','lid']
 with h5py.File(folder/'demo.h5') as file,h5py.File(folder/'augmentation.h5','w') as output:
  d=file['data/demo_0'];a=d['actions'][:];n=len(a);time=d['pre_action_states'];world=pose(time['articulation/robot/root_pose'][:])
  sample=d['obs'];eef=poses(sample['eef_pos'][:],sample['eef_quat'][:])
  cmd=np.stack([a[:,:7],a[:,7:14]],1);commanded=world[:,None]@pose(cmd)
  info=output.create_group('data/demo_0/obs/datagen_info');env=output.create_group('calibration')
  for side,name in enumerate(['left','right']):
   dataset(info,'eef_pose/'+name,eef[:,side].astype('f4'));dataset(info,'target_eef_pose/'+name,commanded[:,side].astype('f4'));dataset(info,'gripper_action/'+name,a[:,14+side:15+side])
  frames={}
  for key,label in [('Chamber002','old_part'),('Chamber002_01','replacement_part'),('spongebody','sponge')]:frames[label]=pose(time['rigid_object/'+key+'/root_pose'][:])
  frames['chamber']=pose(time['articulation/Chamber001_01/root_pose'][:]);frames['base']=world
  ax=scene['lid_fk_samples'];angles=np.array([row['q'] for row in ax]);local=np.stack([np.linalg.inv(pose(np.array(row['root'])))@pose(np.array(row['lid'])) for row in ax])
  twist=np.real_if_close(logm(np.linalg.inv(local[0])@local[2]))/(angles[2]-angles[0])
  def lid(q):return local[0]@expm((q-angles[0])[...,None,None]*twist)
  predicted=lid(angles);rel=np.linalg.inv(predicted)@local
  mm=1000*np.linalg.norm(rel[:,:3,3],axis=1).max();deg=np.rad2deg(R.from_matrix(rel[:,:3,:3]).magnitude()).max()
  if mm>1.0 or deg>.2:raise ValueError(f'Lid FK error {mm} mm {deg} deg')
  env.attrs['lid_fk_max_sample_error_mm']=mm;env.attrs['lid_fk_max_sample_error_deg']=deg
  q=time['articulation/Chamber001_01/joint_position'][:];frames['lid']=frames['chamber']@lid(q[:,0])
  tray=np.eye(4);x,y,half,rim=scene['tray_geometry'];tray[:3,3]=[x,y,rim]
  frames['tray']=np.broadcast_to(tray,(n,4,4));table=np.eye(4);table[:3,3]=frames['sponge'][0,:3,3];frames['table']=np.broadcast_to(table,(n,4,4))
  for key,val in frames.items():dataset(info,'object_pose/'+key,val.astype('f4'))
  dataset(env,'chamber_joint_positions',q);env.attrs['scene_json']=json.dumps(scene)
  sg=output.create_group('skills')
  for i,skill in enumerate(skills):
   label=skill['name'];idx=np.concatenate([np.arange(lo,hi) for lo,hi in skill['ranges']]);anchor=refs[i];g=sg.create_group(label)
   dataset(g,'source_index',idx);g.attrs['reference_object']=anchor
   # Use each range's first observed reference. A moving held object or lid must not be applied twice.
   ref=np.concatenate([np.broadcast_to(frames[anchor][lo],(hi-lo,4,4)) for lo,hi in skill['ranges']])
   dataset(g,'world_reference_at_range_start',ref.astype('f4'))
   local_target=np.linalg.inv(ref[:,None])@commanded[idx];dataset(g,'reference_relative_target',local_target.astype('f4'))
   assert np.max(np.abs(ref[:,None]@local_target-commanded[idx]))<1e-5
   sig=np.zeros(n,dtype='uint8');sig[idx[-1]:]=1;dataset(info,'subtask_term_signals/'+label,sig)
   mask=np.zeros(n,dtype='uint8');mask[idx]=1;dataset(info,'subtask_active/'+label,mask)
  output.attrs['sample_alignment']='Use demo.h5 actions and observations at identical integer indices. Pre-action object, EEF and base matrices are in scene coordinates (metres); composition left multiplies column vectors.'
  output.attrs['action_target']='Absolute official IK target in robot base frame, transformed into world. The observed EEF frame can have a fixed link-to-controller offset. Keep observation and command frames separate.'
  output.attrs['reference_frames']='Tray origin is its rim centre. Table anchor is the initial sponge centre with world axes. These two are static reference frames.'
  print('AUGMENTATION',n,len(skills),'lid FK mm/deg',mm,deg,flush=True)
if __name__=='__main__':generate(Path(sys.argv[1]),Path(sys.argv[2]))
