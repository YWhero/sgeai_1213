"""Measure the observation frame relative to the link controlled by official IK."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from robofinals.utils.isaac_data_compat import as_torch,sim_quat_raw_to_xyzw_np

def arr(v):
    if hasattr(v,'torch'):v=v.torch
    if hasattr(v,'detach'):v=v.detach().cpu().numpy()
    return np.asarray(v)

robot=raw.scene['robot'];data=robot.data
names=list(data.body_names)
ob=raw.observation_manager.compute()['policy']
rows=[]
for i,side in enumerate(['left','right']):
    j=names.index(side+'_arm_link7')
    bq=sim_quat_raw_to_xyzw_np(arr(data.body_quat_w)[0,j])
    oq=arr(ob['eef_quat'])[0,i];bp=arr(data.body_pos_w)[0,j];op=arr(ob['eef_pos'])[0,i]
    delta=R.from_quat(bq).inv()*R.from_quat(oq)
    term=raw.action_manager.get_term(side+'_arm_action')
    rows.append(dict(side=side,body_quat_xyzw=bq.tolist(),observation_quat=oq.tolist(),
        body_pos=bp.tolist(),observation_pos=op.tolist(),observed_from_link_matrix=delta.as_matrix().tolist(),
        action_offset=term.cfg.body_offset.to_dict(),sensor_offset=raw.scene['ee_frame'].cfg.target_frames[i].offset.to_dict()))
p=Path('/workspace/hero/augmentation/seed006_pilot/linked-improvement/frame_probe.json')
p.write_text(json.dumps(rows,indent=2));print('FRAME_PROBE',json.dumps(rows),flush=True)
