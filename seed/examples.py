"""Read a training window or retarget one manipulation step. Quaternions use xyzw."""
from pathlib import Path
import argparse,json,h5py,numpy as np
from scipy.spatial.transform import Rotation
def window(folder,name,length=16):
 skills=json.loads((folder/'skills.json').read_text())['skills'];skill=next(s for s in skills if s['name']==name)
 low,high=next((a,b) for a,b in skill['ranges'] if b-a>=length)
 with h5py.File(folder/'demo.h5') as h:
  d=h['data/demo_0'];frames=slice(low,low+length)
  return ({k:v[frames] for k,v in d['obs'].items()},d['actions'][frames])
def retarget(folder,name,i,new_reference,new_base):
 with h5py.File(folder/'augmentation.h5') as f,h5py.File(folder/'demo.h5') as demo:
  skill=f['skills/'+name];t=int(skill['source_index'][i]);cmd=demo['data/demo_0/actions'][t].copy()
  original=cmd.copy();assert not np.any(cmd[16:])
  goals=np.linalg.inv(new_base)[None]@new_reference[None]@skill['reference_relative_target'][i]
  import csv
  with (folder/'segments.csv').open() as inp:
   seg=next(row for row in csv.DictReader(inp) if int(row['start'])<=t<int(row['stop']))
  for side,label in enumerate(('left','right')):
   if seg['active_arm'] not in ('both',label):continue
   m=goals[side];q=Rotation.from_matrix(m[:3,:3]).as_quat()
   if np.dot(q,original[7*side+3:7*side+7])<0:q=-q
   cmd[7*side:7*side+7]=[*m[:3,3],*q]
  return cmd
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);parser.add_argument('--skill',default='pick_sponge')
 args=parser.parse_args();o,a=window(args.folder,args.skill)
 print('window',a.shape,{k:v.shape for k,v in o.items()})
 with h5py.File(args.folder/'augmentation.h5') as f:
  block=f['skills/'+args.skill];idx=0;t=int(block['source_index'][idx])
  ref=block['world_reference_at_range_start'][idx];base=f['data/demo_0/obs/datagen_info/object_pose/base'][t]
 result=retarget(args.folder,args.skill,idx,ref,base)
 np.testing.assert_allclose(result,a[0],atol=2e-5)
 print('Identity retarget passed')
