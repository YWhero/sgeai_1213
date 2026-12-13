"""Retarget a chosen manipulation skill around a translated/rotated fixture without inventing observations."""
import argparse,csv,json
from pathlib import Path
import h5py,numpy as np
from scipy.spatial.transform import Rotation as R
def main():
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('skill');p.add_argument('output',type=Path)
 p.add_argument('--translate',type=float,nargs=3,default=(0,0,0));p.add_argument('--yaw-deg',type=float,default=0.)
 args=p.parse_args()
 with h5py.File(args.folder/'augmentation.h5') as aug,h5py.File(args.folder/'demo.h5') as demo:
  skill=aug['skills/'+args.skill];idx=skill['source_index'][:];targets=skill['reference_relative_target'][:]
  ref=skill['world_reference_at_range_start'][:].astype('f8');ref[:,:3,3]+=args.translate
  ref[:,:3,:3]=R.from_euler('z',args.yaw_deg,degrees=True).as_matrix()@ref[:,:3,:3]
  base=aug['data/demo_0/obs/datagen_info/object_pose/base'][idx]
  projected=np.linalg.inv(base)[:,None]@ref[:,None]@targets
  actions=demo['data/demo_0/actions'][idx];previous=actions[0].copy()
  roles=np.full(len(idx),'',dtype='U6')
  with (args.folder/'segments.csv').open() as f:
   for row in csv.DictReader(f):
    roles[(idx>=int(row['start']))&(idx<int(row['stop']))]=row['active_arm']
  assert np.all(np.isin(roles,['left','right','both'])) and not np.any(actions[:,16:])
  for j,name in enumerate(['left','right']):
   mask=(roles==name)|(roles=='both');rot=R.from_matrix(projected[:,j,:3,:3]).as_quat()
   rot[np.sum(rot*actions[:,7*j+3:7*j+7],axis=1)<0]*=-1
   actions[mask,7*j:7*j+3]=projected[mask,j,:3,3];actions[mask,7*j+3:7*j+7]=rot[mask]
   if np.any(args.translate) or args.yaw_deg:
    for t in range(1,len(idx)):
     if idx[t]==idx[t-1]+1 and not mask[t]:
      actions[t,7*j:7*j+7]=actions[t-1,7*j:7*j+7];actions[t,14+j]=actions[t-1,14+j]
  with args.output.open('xb') as out:
   np.savez_compressed(out,source_index=idx,actions=actions,range_starts=np.flatnonzero(np.r_[True,np.diff(idx)!=1]),reference_object=skill.attrs['reference_object'],translation=args.translate,yaw_degrees=args.yaw_deg,validation='offline control targets only; generate new images and accept only after official simulation validation')
if __name__=='__main__':main()
