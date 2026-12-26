"""Observation feedback during the end of a base move, followed by a stopped dwell."""
import json
import os
import numpy as np
from scipy.spatial.transform import Rotation

def heading(points):
    delta = points[0, :2] - points[1, :2]
    return np.arctan2(delta[1], delta[0])

def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))

class DockTimeout(RuntimeError):
    pass

def dock(cli, pb, transition, target, yaw, hold, label):
    from collections import deque
    trace = deque(maxlen=25)
    dwell = 0
    braking = False
    yaw_integral = 0.
    # The first approach is a staging waypoint. A separate precise handle dock follows it.
    coarse = label == 'settle_approach_front_handle'
    loaded = label == 'settle_carry_old_part_to_tray'
    staging = coarse and os.environ.get('ECM_WRIST_SUPPORT')=='1'
    enter = .012 if staging else (.0095 if loaded else .007)
    leave = .015 if staging else .010
    integral = np.zeros(2)
    for n in range(500):
        if any(transition.terminated) or any(transition.truncated):
            raise RuntimeError("episode ended during dock "+label)
        pos = np.frombuffer(transition.observations[0].eef_pos, dtype="<f4").reshape(2,3)
        if not np.isfinite(pos).all() or np.linalg.norm(pos[0,:2]-pos[1,:2]) < .045:
            raise ValueError("wrist pair cannot estimate planar yaw")
        angle = wrap(heading(target)-heading(pos))
        diff = (target[1]-pos[1])[:2] if loaded else (target-pos).mean(axis=0)[:2]
        distance = float(np.linalg.norm(diff))
        angle = float(angle)
        trace.append(pos.mean(axis=0)[:2].copy())
        moving = len(trace)<25 or np.max(np.linalg.norm(np.stack(trace)-trace[-1],axis=1))>.003
        cmd = np.array(hold,copy=True)
        cmd[16:]=0
        if braking:
            braking = distance<=leave and abs(angle)<=np.deg2rad(3 if coarse else 2)
        else:
            braking = distance<=enter and abs(angle)<=np.deg2rad(2 if coarse else 1.25)
        if not braking:
            dwell=0
            body = Rotation.from_euler("z", -(yaw-angle)).apply([*diff,0])[:2]
            cmd[16:18] = body * min(1.15,.10/max(distance,1e-6))
            if loaded:
                integral=np.clip(integral+.02*body,-.025,.025)
                cmd[16:18]=np.clip(2.5*body+.7*integral,-.10,.10)
            yaw_integral=float(np.clip(yaw_integral+.02*angle,-.12,.12))
            cmd[18]=np.clip(2.8*angle+.7*yaw_integral,-.18,.18)
        else:
            yaw_integral=0.
            integral[:]=0
            dwell = 0 if moving else dwell+1
        if dwell>=75:
            print(json.dumps(dict(dock=label,steps=n,settled=True,wrist_center_error_mm=1000*distance,yaw_error_deg=np.rad2deg(angle))),flush=True)
            return transition
        transition=cli.step(pb.ActionBatch(actions=[pb.Action(values=cmd.tolist())]),timeout=300)
    print(json.dumps(dict(dock=label,settled=False,wrist_center_error_mm=1000*distance,yaw_error_deg=np.rad2deg(angle))),flush=True)
    if os.environ.get('ECM_DOCK_REPAIR')=='1':
        from recovery_control import correct_park
        return correct_park(cli,pb,transition,target,yaw,hold,label)
    if loaded and os.environ.get('ECM_LOAD_BRAKE')=='1':
        from recovery_control import brake_loaded
        return brake_loaded(cli,pb,transition,target,hold)
    raise DockTimeout("dock failed to settle: "+label)

def finish_arm_transition(cli,pb,transition,hold,indices,target,label,hand_goal=None):
    from collections import deque
    samples=deque(maxlen=12)
    wrist_history=deque(maxlen=25)
    cmd=hold.copy()
    cmd[16:]=0
    for n in range(150):
        if any(transition.terminated) or any(transition.truncated):
            raise RuntimeError("episode ended during arm transition "+label)
        joints=np.frombuffer(transition.observations[0].joint_pos,dtype="<f4")[indices]
        samples.append(joints.copy())
        err=float(np.max(abs(wrap(joints-target))))
        if hand_goal is not None:
            o=transition.observations[0]
            xyz=np.frombuffer(o.eef_pos,"<f4").reshape(2,3)
            quat=np.frombuffer(o.eef_quat,"<f4").reshape(2,4)
            wrist_history.append(xyz.copy())
            position_error=np.linalg.norm(xyz-hand_goal[0],axis=1)
            cosine=np.abs(np.sum(quat*hand_goal[1],axis=1))/(np.linalg.norm(quat,axis=1)*np.linalg.norm(hand_goal[1],axis=1))
            angle_error=np.rad2deg(2*np.arccos(np.clip(cosine,0,1)))
            if (len(wrist_history)==25 and np.max(np.ptp(np.stack(wrist_history),axis=0))<.004
                    and max(position_error)<.025 and max(angle_error)<12):
                print(json.dumps(dict(arm_transition=label,wrist_error_mm=(1000*position_error).tolist(),
                         wrist_angle_deg=angle_error.tolist(),joint_error_rad=err)),flush=True)
                return transition
        elif len(samples)==samples.maxlen and err<.15 and np.max(np.ptp(np.stack(samples),axis=0))<.015:
            print(json.dumps(dict(arm_transition=label,steps=n,max_joint_error_rad=err)),flush=True)
            return transition
        transition=cli.step(pb.ActionBatch(actions=[pb.Action(values=cmd.tolist())]),timeout=300)
    details=f", wrist errors {position_error.tolist()} m, {angle_error.tolist()} deg" if hand_goal is not None else ""
    if hand_goal is not None and os.environ.get('ECM_SUPPORT_RECOVERY')=='1':
        from recovery_control import recover_lid_support
        return recover_lid_support(cli,pb,transition,hold,hand_goal)
    raise RuntimeError(f"arm clearance pose not reached before driving: {label}, joint error {err:.3f} rad"+details)
