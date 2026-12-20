"""Use successful continuous wall rollouts as donors at a measured post-dock state."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def choose(directory, root_pose, grip, case=None):
    options=[]
    for row in json.loads((directory/'wall-success-bank.json').read_text()):
        # Earlier archives predate explicit link flags; require a re-audited
        # trace or the original explicit two-transition qualification.
        if not row.get('audited_donor',row['strict_record'] is True):
            continue
        if case is not None and row['case']!=case:
            continue
        with np.load(directory/'walls'/('case_%d.npz'%row['case']),allow_pickle=False) as trace:
            pose=trace['base_before'][0]
            delta_xy=np.linalg.norm(root_pose[:2]-pose[:2])
            turn=(Rotation.from_quat(pose[3:]).inv()*Rotation.from_quat(root_pose[3:])).magnitude()
            slip=np.linalg.norm(grip-trace['grasp_offset'][0])
            # Convert angular residual to hand displacement at 0.4 m reach.
            metric=float(delta_xy+.4*turn+slip)
            options.append((metric,row['case'],trace['frame'].copy(),trace['action'].copy(),
                            dict(dock_xy_mm=float(1000*delta_xy),angle_deg=float(np.rad2deg(turn)),grip_mm=float(1000*slip))))
    score,case,frames,actions,delta=min(options,key=lambda x:x[0])
    assert np.all(np.diff(frames)==1) and actions.shape==(len(frames),19)
    return int(frames[0]),actions,dict(donor=case,selection_m=score,delta=delta)
