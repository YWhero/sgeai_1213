"""Read-only diagnostic of actual wrist tracking, part motion and carry timing."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation as R

def pose(values):
    result=np.repeat(np.eye(4)[None],len(values),axis=0)
    result[:,:3,:3]=R.from_quat(values[:,3:7]).as_matrix()
    result[:,:3,3]=values[:,:3]
    return result

base=Path(__file__).resolve().parent
rows=[]
for path in sorted(base.glob('*/train_*/*/detailed_trace.npz')):
    result_file=path.parent.with_suffix('.json')
    if not result_file.exists():continue
    report=json.loads(result_file.read_text());q=report['placement']
    a=np.load(path)['trace'];n=len(a);first=n-451-50
    goal=pose(a[:,26:33])@pose(a[:,7:14]);hand_observed=pose(a[:,40:47]);part=pose(a[:,33:40])
    # Runtime frame_probe confirms T_world_observed = T_world_control @ C.
    C=np.diag([1.,-1.,-1.,1.])
    hand=hand_observed@np.linalg.inv(C)
    relative=np.linalg.inv(hand_observed)@part
    grip=np.asarray(q['hand_to_part_at_extraction'])
    relative_error=np.linalg.inv(grip)@relative
    slip=1000*np.linalg.norm(relative_error[:,:3,3],axis=1)
    twist=R.from_matrix(relative_error[:,:3,:3]).magnitude()*180/np.pi
    poserr=1000*np.linalg.norm(hand[:,:3,3]-goal[:,:3,3],axis=1)
    roterr=R.from_matrix(np.linalg.inv(goal[:,:3,:3])@hand[:,:3,:3]).magnitude()*180/np.pi
    # Frame indices here include every physical BASE substep.
    selected=sorted(set([0,25,50,100,150,200,250,300,369,first-1]+[first+i for i in [0,50,75,100,150,200,225,275,300,324,325,350,450,500]]))
    sample=[dict(frame=int(i),manip_frame=int(i-first),wrist_error_mm=round(float(poserr[i]),2),wrist_error_deg=round(float(roterr[i]),2),
        slip_from_extraction_mm=round(float(slip[i]),2),twist_from_extraction_deg=round(float(twist[i]),2),
        goal_xyz=goal[i,:3,3].round(4).tolist(),hand_xyz=hand[i,:3,3].round(4).tolist(),part_xyz=a[i,33:36].round(4).tolist()) for i in selected if i<n]
    over=np.flatnonzero((slip[:first]>=10)|(twist[:first]>=15))
    rows.append(dict(group=path.parents[2].name,layout=report['layout'],method=report['method'],accepted=report['accepted'],first_manip=first,
        first_carry_threshold_frame=int(over[0]) if len(over) else None,samples=sample))
out=base/'motion_analysis.json'
out.write_text(json.dumps(rows,indent=2))
print(json.dumps(rows))
