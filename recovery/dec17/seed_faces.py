import csv,json,hashlib
from pathlib import Path
import h5py,numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation
root=Path('/workspace/hero');src=root/'seed_full/validated/seed_006/demo.h5'
out=root/'resume17/seed_faces';out.mkdir(exist_ok=True)
with h5py.File(src) as h:
 g=h['data/demo_0']
 for name,a,b,idx in [('left',7405,7597,0),('back',8052,9184,3),('right',9442,10290,1)]:
  mask=g['diagnostics/face_contact_time_s'][a:b,idx]>0
  pre=g['pre_action_states'];obj=pre['rigid_object/spongebody/root_pose'][a:b,:3]
  base=pre['articulation/robot/root_pose'][a:b]; hand=g['obs/eef_pos'][a:b,1]
  offset=Rotation.from_quat(g['obs/eef_quat'][a:b,1]).inv().apply(obj-hand)
  yaw=np.unwrap(Rotation.from_quat(base[:,3:]).as_euler('xyz')[:,2])
  edges=np.diff(np.r_[False,mask,False].astype(int));axes=[0,2] if name=='back' else [1,2]
  width=max((pdist(obj[i:j,axes]).max()*1000 for i,j in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)) if j-i>=125),default=0)
  cmd=g['actions'][a:b];stats=dict(span_mm=float(width),yaw_deg=float(np.rad2deg(abs(yaw-yaw[0]).max())),base_mm=float(np.linalg.norm(base[:,:2]-base[0,:2],axis=1).max()*1000),slip_mm=float(np.linalg.norm(offset-offset[0],axis=1).max()*1000))
  assert width>=20 and stats['base_mm']<28 and stats['yaw_deg']<5 and stats['slip_mm']<35
  assert not cmd[:,16:].any() and (cmd[:,15]==cmd[0,15]).all() and cmd[0,15]<0 and np.allclose(cmd[:,:7],cmd[0,:7]) and (cmd[:,14]==cmd[0,14]).all()
  tmp=out/(name+'.partial')
  with h5py.File(tmp,'w') as f:
   d=f.create_group('data/demo_0');d.attrs['source']='seed_006';d.attrs['frames']=[a,b];d.attrs['scope']='contact_stroke' if name=='left' else 'full_face';d.attrs['qa']=json.dumps(stats)
   for k in ['actions']+['obs/'+key for key in g['obs']]:
    v=g[k];ds=d.create_dataset(k,(b-a,*v.shape[1:]),dtype=v.dtype,chunks=(1,*v.shape[1:]),compression='lzf')
    for t in range(a,b,16):
     x=v[t:min(t+16,b)];assert np.isfinite(x).all()
     if k.endswith('_rgb'):assert np.all(np.ptp(x,axis=(1,2,3))>0)
     ds[t-a:t-a+len(x)]=x
   assert np.allclose(d['obs/actions'][1:],cmd[:-1],atol=.0001)
   d['qa/contact']=mask
  tmp.replace(out/(name+'.h5'));print(name,b-a,stats,flush=True)
