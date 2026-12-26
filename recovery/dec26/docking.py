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

def dock(cli, pb, transition, target, yaw, hold, label, repark=None):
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
        return brake_loaded(cli,pb,transition,target,hold,repark)
    raise DockTimeout("dock failed to settle: "+label)

def arm_height_over_table(o, loc, xyz):
    from base_pose import fk
    q=np.frombuffer(o.joint_pos,'<f4')+loc.default
    lowest=np.inf
    for side,chain in enumerate(loc.frames):
        wrist=fk(chain,q)@loc.offsets[side]
        for joint in (3,4,5,6,7):
            link=fk(chain[:len(chain)-7+joint],q)
            z=xyz[side,2]+link[2,3]-wrist[2,3]
            lowest=min(lowest,z)
    return float(lowest)


def commanded_wrist_goal(reference,reference_cmd,cmd,reference_base,base_now,scalar_first):
    """Map the measured seed wrist through the change in executed root-frame target."""
    base_xy,yaw=base_now
    source_rot=Rotation.from_euler('z',reference_base[2])
    current_rot=Rotation.from_euler('z',yaw)
    xyz,quats=(a.copy() for a in reference)
    for side,idx in enumerate((0,7)):
        local=source_rot.inv().apply(xyz[side]-np.r_[reference_base[:2],0.])
        xyz[side]=np.r_[base_xy,0.]+current_rot.apply(local+cmd[idx:idx+3]-reference_cmd[idx:idx+3])
        moved=Rotation.from_quat(cmd[idx+3:idx+7])*Rotation.from_quat(reference_cmd[idx+3:idx+7]).inv()
        old=Rotation.from_quat(np.roll(quats[side],-1) if scalar_first else quats[side])
        new=(current_rot*moved*source_rot.inv()*old).as_quat()
        quats[side]=np.roll(new,1) if scalar_first else new
    return xyz,quats


def finish_arm_transition(cli,pb,transition,hold,indices,target,label,hand_goal=None,post_tray=False,expected_jaw=None,loc=None):
    from collections import deque
    samples=deque(maxlen=12)
    wrist_history=deque(maxlen=25)
    cmd=hold.copy()
    cmd[16:]=0
    tray_bias=np.zeros(2)
    for n in range(600 if post_tray else 150):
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
            pos_limit, angle_limit = (.065, 22.) if post_tray else (.025, 12.)
            if post_tray and label in ('raise_for_right_dock','raise_sponge_for_front_dock','withdraw_sponge'):
                pos_limit,angle_limit=.110,25.
            jaw = float(np.frombuffer(o.gripper_pos, '<f4')[1])
            jaw_tol=.055 if label=='replacement_pick' else .38
            jaw_ok = expected_jaw is None or abs(jaw-expected_jaw)<jaw_tol
            # Over the open tray, a redundant elbow configuration can differ by
            # radians while both hands remain high and clear for lateral travel.
            high = False
            raised_transfer=label in ('raise_sponge_for_front_dock','raise_for_right_dock','withdraw_sponge')
            if post_tray and (label in ('old_part_place_in_tray','sponge_pick') or raised_transfer) and loc is not None and n>=24:
                low=arm_height_over_table(o,loc,xyz)
                high=low>1.035 and min(xyz[:,2])>1.14
                if n in (24,100):
                    print(json.dumps(dict(clearance=label,lowest_arm_link_m=low,wrist_height_m=xyz[:,2].tolist(),
                          joint_error_rad=err,wrist_error_mm=(1000*position_error).tolist(),angle_deg=angle_error.tolist(),jaw=jaw)),flush=True)
            short_dock_clear=(high and label in ('raise_sponge_for_front_dock','raise_for_right_dock')
                              and xyz[1,2]>1.42 and xyz[0,2]>1.32 and low>1.15
                              and max(position_error)<.21 and max(angle_error)<42)
            if (len(wrist_history)==25 and np.max(np.ptp(np.stack(wrist_history),axis=0))<.004
                    and ((max(position_error)<pos_limit and max(angle_error)<angle_limit)
                        or (high and label=='old_part_place_in_tray' and max(position_error)<.24 and max(angle_error)<40)
                        or (high and raised_transfer and xyz[1,2]>1.27 and max(position_error)<.12 and max(angle_error)<32)
                        or short_dock_clear
                        or (high and label=='sponge_pick' and min(xyz[:,2])>1.32 and max(position_error)<.18 and max(angle_error)<25))
                    and jaw_ok
                    and (not post_tray or ((err<.55 or high) and np.max(np.ptp(np.stack(samples),axis=0))<.025))):
                print(json.dumps(dict(arm_transition=label,wrist_error_mm=(1000*position_error).tolist(),
                         wrist_angle_deg=angle_error.tolist(),joint_error_rad=err,jaw=jaw,
                         short_dock_clearance=bool(short_dock_clear))),flush=True)
                hold[:16]=cmd[:16]
                return transition
            if (post_tray and label=='old_part_place_in_tray' and loc is not None and n>=110
                    and xyz[1,2]>1.11 and position_error[1]>.055 and cmd[15]>0):
                _,yaw=loc.read(o)
                diff=Rotation.from_euler('z',-yaw).apply(hand_goal[0][1]-xyz[1])[:2]
                tray_bias+=np.clip(.012*diff,-.0012,.0012)
                tray_bias*=min(1.,.085/max(1e-9,np.linalg.norm(tray_bias)))
                cmd[7:9]=hold[7:9]+tray_bias
        elif len(samples)==samples.maxlen and err<.15 and np.max(np.ptp(np.stack(samples),axis=0))<.015:
            print(json.dumps(dict(arm_transition=label,steps=n,max_joint_error_rad=err)),flush=True)
            return transition
        transition=cli.step(pb.ActionBatch(actions=[pb.Action(values=cmd.tolist())]),timeout=300)
    details=f", wrist errors {position_error.tolist()} m, {angle_error.tolist()} deg" if hand_goal is not None else ""
    if expected_jaw is not None:
        details+=f", measured jaw {jaw:.3f}, reference {expected_jaw:.3f}"
    if hand_goal is not None and os.environ.get('ECM_SUPPORT_RECOVERY')=='1':
        from recovery_control import recover_lid_support
        return recover_lid_support(cli,pb,transition,hold,hand_goal)
    raise RuntimeError(f"arm clearance pose not reached before driving: {label}, joint error {err:.3f} rad"+details)
