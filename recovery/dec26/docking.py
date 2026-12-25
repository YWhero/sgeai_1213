"""Observation feedback during the end of a base move, followed by a stopped dwell."""
import json
import numpy as np
from scipy.spatial.transform import Rotation

def heading(points):
    delta = points[0, :2] - points[1, :2]
    return np.arctan2(delta[1], delta[0])

def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))

def dock(cli, pb, transition, target, yaw, hold, label):
    from collections import deque
    trace = deque(maxlen=25)
    dwell = 0
    braking = False
    yaw_integral = 0.
    # The first approach is a staging waypoint. A separate precise handle dock follows it.
    coarse = label == 'settle_approach_front_handle'
    for n in range(500):
        if any(transition.terminated) or any(transition.truncated):
            raise RuntimeError("episode ended during dock "+label)
        pos = np.frombuffer(transition.observations[0].eef_pos, dtype="<f4").reshape(2,3)
        if not np.isfinite(pos).all() or np.linalg.norm(pos[0,:2]-pos[1,:2]) < .045:
            raise ValueError("wrist pair cannot estimate planar yaw")
        angle = wrap(heading(target)-heading(pos))
        diff = (target-pos).mean(axis=0)[:2]
        distance = float(np.linalg.norm(diff))
        angle = float(angle)
        trace.append(pos.mean(axis=0)[:2].copy())
        moving = len(trace)<25 or np.max(np.linalg.norm(np.stack(trace)-trace[-1],axis=1))>.003
        cmd = np.array(hold,copy=True)
        cmd[16:]=0
        if braking:
            braking = distance<=.010 and abs(angle)<=np.deg2rad(3 if coarse else 2)
        else:
            braking = distance<=.007 and abs(angle)<=np.deg2rad(2 if coarse else 1.25)
        if not braking:
            dwell=0
            body = Rotation.from_euler("z", -(yaw-angle)).apply([*diff,0])[:2]
            cmd[16:18] = body * min(1.15,.10/max(distance,1e-6))
            yaw_integral=float(np.clip(yaw_integral+.02*angle,-.12,.12))
            cmd[18]=np.clip(2.8*angle+.7*yaw_integral,-.18,.18)
        else:
            yaw_integral=0.
            dwell = 0 if moving else dwell+1
        if dwell>=75:
            print(json.dumps(dict(dock=label,steps=n,settled=True,wrist_center_error_mm=1000*distance,yaw_error_deg=np.rad2deg(angle))),flush=True)
            return transition
        transition=cli.step(pb.ActionBatch(actions=[pb.Action(values=cmd.tolist())]),timeout=300)
    print(json.dumps(dict(dock=label,settled=False,wrist_center_error_mm=1000*distance,yaw_error_deg=np.rad2deg(angle))),flush=True)
    raise RuntimeError("dock failed to settle: "+label)

def finish_arm_transition(cli,pb,transition,hold,indices,target,label):
    from collections import deque
    samples=deque(maxlen=12)
    cmd=hold.copy()
    cmd[16:]=0
    for n in range(150):
        if any(transition.terminated) or any(transition.truncated):
            raise RuntimeError("episode ended during arm transition "+label)
        joints=np.frombuffer(transition.observations[0].joint_pos,dtype="<f4")[indices]
        samples.append(joints.copy())
        err=float(np.max(abs(wrap(joints-target))))
        if len(samples)==samples.maxlen and err<.15 and np.max(np.ptp(np.stack(samples),axis=0))<.015:
            print(json.dumps(dict(arm_transition=label,steps=n,max_joint_error_rad=err)),flush=True)
            return transition
        transition=cli.step(pb.ActionBatch(actions=[pb.Action(values=cmd.tolist())]),timeout=300)
    raise RuntimeError(f"arm clearance pose not reached before driving: {label}, joint error {err:.3f} rad")
