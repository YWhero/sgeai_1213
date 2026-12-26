"""Bounded corrections using only observations from the official policy interface."""
from collections import deque
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from base_pose import load_localization
from carry import send

def physical_dock(cli,pb,tr,loc,target,hold,label):
    from base_pose import velocity_error
    coarse=label=='settle_approach_front_handle'
    side=label in ('settle_dock_left_for_lid_close','settle_dock_left_for_front_wall')
    tolerance=.030 if coarse else (.024 if side else .010)
    angle_tol=np.deg2rad(3 if coarse or side else 1.8)
    aim=target.copy()
    for attempt in range(5):
        bias=np.zeros(3)
        for _ in range(180):
            xy,yaw=loc.read(tr.observations[0])
            delta=velocity_error(xy,yaw,aim)
            if np.linalg.norm(delta[:2])<tolerance*.65 and abs(delta[2])<angle_tol*.7:break
            bias=np.clip(bias+.02*delta,-.14,.14)
            cmd=hold.copy()
            cmd[16:]=np.clip(3*delta+1.8*bias,[-.12,-.12,-.22],[.12,.12,.22])
            tr=send(cli,pb,tr,cmd)
        start,_=loc.read(tr.observations[0])
        peak=0.
        stopped=deque(maxlen=76)
        cmd=hold.copy();cmd[16:]=0
        for tick in range(250):
            tr=send(cli,pb,tr,cmd)
            xy,yaw=loc.read(tr.observations[0])
            peak=max(peak,np.linalg.norm(xy-start))
            stopped.append((xy.copy(),yaw))
            if len(stopped)<76 or max(np.linalg.norm(p-xy) for p,_ in stopped)>.003:continue
            if max(abs(np.angle(np.exp(1j*(a-yaw)))) for _,a in stopped)>np.deg2rad(.5):continue
            break
        error=velocity_error(xy,yaw,target)
        dist=np.linalg.norm(error[:2])
        ok=tick<249 and peak<=.010 and dist<=tolerance and abs(error[2])<=angle_tol
        print(json.dumps(dict(dock=label,attempt=attempt,accepted=bool(ok),base_error_mm=1000*dist,
                yaw_deg=float(np.rad2deg(error[2])),drift_mm=1000*peak,stopped_ticks=tick+1)),flush=True)
        if ok:return tr
        aim[:2]=target[:2]+np.clip(.8*(target[:2]-xy),-.022,.022)
        aim[2]=target[2]+np.clip(.8*error[2],-.04,.04)
    raise RuntimeError('physical docking failed at '+label)

def align_arm_targets(command,base_now,base_ref,active):
    """Express the donor arm targets in the robot frame at its measured dock."""
    xy,yaw=base_now
    angle=np.angle(np.exp(1j*(base_ref[2]-yaw)))
    rot=Rotation.from_euler('z',angle)
    offset=Rotation.from_euler('z',-yaw).apply([*(base_ref[:2]-xy),0])
    for side,i in [('left',0),('right',7)]:
        if active not in (side,'both'):continue
        pos=command[i:i+3].copy()
        shift=rot.apply(pos)+offset-pos
        command[i:i+3]+=shift*min(1.,.050/max(1e-8,np.linalg.norm(shift)))
        command[i+3:i+7]=(Rotation.from_euler('z',np.clip(angle,-.09,.09))*Rotation.from_quat(command[i+3:i+7])).as_quat()
    return command

def brake_loaded(cli,pb,tr,target,hold,repark=None):
    from docking import heading,wrap
    loc=load_localization(Path('/workspace/hero'))
    first,_=loc.read(tr.observations[0])
    cmd=hold.copy();cmd[16:]=0
    peak=0.;history=deque(maxlen=76)
    for t in range(250):
        tr=send(cli,pb,tr,cmd)
        o=tr.observations[0];xy,yaw=loc.read(o)
        peak=max(peak,np.linalg.norm(xy-first))
        if peak>.010:
            if repark is None:raise RuntimeError(f'loaded brake drifted {1000*peak:.1f} mm')
            break
        wrists=np.frombuffer(o.eef_pos,'<f4').reshape(2,3)
        history.append((xy.copy(),yaw,wrists[1].copy()))
        if len(history)<76:continue
        stable=max(np.linalg.norm(p-xy) for p,_,_ in history)<=.003 and max(abs(wrap(a-yaw)) for _,a,_ in history)<=np.deg2rad(.5)
        wrist_motion=max(np.linalg.norm(w-wrists[1]) for _,_,w in history)
        error=np.linalg.norm(target[1,:2]-wrists[1,:2])
        if stable and wrist_motion<.005 and error<=.020 and abs(wrap(heading(target)-heading(wrists)))<=np.deg2rad(2):
            print(json.dumps(dict(loaded_brake=True,steps=t+1,actual_base_drift_mm=1000*peak,right_wrist_error_mm=1000*error)),flush=True)
            return tr
    if repark is not None:
        print(json.dumps(dict(loaded_repark=True,first_brake_drift_mm=1000*peak)),flush=True)
        return physical_dock(cli,pb,tr,repark[0],repark[1],hold,'settle_carry_old_part_to_tray')
    raise RuntimeError('loaded brake failed verified stability or reach bounds')

def recover_lid_support(cli,pb,tr,hold,target):
    loc=load_localization(Path('/workspace/hero'))
    start,_=loc.read(tr.observations[0])
    initial=hold.copy();cmd=hold.copy();cmd[16:]=0
    position,quats=target
    history=deque(maxlen=25)
    for n in range(240):
        o=tr.observations[0];xy,yaw=loc.read(o)
        if np.linalg.norm(xy-start)>.010:raise RuntimeError('carriage shifted during lid support correction')
        wrists=np.frombuffer(o.eef_pos,'<f4').reshape(2,3)
        current=Rotation.from_quat(np.frombuffer(o.eef_quat,'<f4').reshape(2,4))
        error=position-wrists
        turn=(Rotation.from_quat(quats)*current.inv()).as_rotvec()
        history.append(wrists.copy())
        close=np.linalg.norm(error,axis=1).max()<.025 and np.rad2deg(np.linalg.norm(turn,axis=1)).max()<12
        if close and len(history)==25 and np.ptp(np.stack(history),axis=0).max()<.004:
            hold[:]=cmd
            print(json.dumps(dict(lid_support_recovered=True,ticks=n,error_mm=(1000*np.linalg.norm(error,axis=1)).tolist())),flush=True)
            return tr
        if not close:
            world_to_base=Rotation.from_euler('z',-yaw)
            for i,j in enumerate((0,7)):
                delta=world_to_base.apply(error[i])
                step=delta*min(.02,.0007/max(np.linalg.norm(delta),1e-8))
                offset=cmd[j:j+3]+step-initial[j:j+3]
                cmd[j:j+3]=initial[j:j+3]+offset*min(1.,.055/max(np.linalg.norm(offset),1e-8))
                rv=world_to_base.apply(turn[i])
                q=Rotation.from_quat(cmd[j+3:j+7]);origin=Rotation.from_quat(initial[j+3:j+7])
                trial=Rotation.from_rotvec(rv*min(.02,.004/max(np.linalg.norm(rv),1e-8)))*q
                rot=(trial*origin.inv()).as_rotvec()
                cmd[j+3:j+7]=(Rotation.from_rotvec(rot*min(1.,.12/max(np.linalg.norm(rot),1e-8)))*origin).as_quat()
        tr=send(cli,pb,tr,cmd)
    raise RuntimeError('lid support correction did not reach a steady two-hand pose')

def correct_park(cli,pb,tr,target,yaw,hold,label):
    from docking import heading,wrap
    loc=load_localization(Path('/workspace/hero'))
    history=deque(maxlen=76)
    bias=np.zeros(3)
    brake=None
    for n in range(650):
        o=tr.observations[0]
        xy,actual_yaw=loc.read(o)
        wrists=np.frombuffer(o.eef_pos,'<f4').reshape(2,3)
        error=(target-wrists).mean(axis=0)[:2]
        if label=='settle_carry_old_part_to_tray':error=(target[1]-wrists[1])[:2]
        angle=wrap(heading(target)-heading(wrists))
        body=Rotation.from_euler('z',-actual_yaw).apply([*error,0])[:2]
        residual=np.r_[body,angle]
        dist=np.linalg.norm(error)
        cmd=hold.copy();cmd[16:]=0
        if brake is None and dist<=.0095 and abs(angle)<np.deg2rad(1.5):
            brake=xy.copy();history.clear()
        if brake is not None:
            if dist>.010 or abs(angle)>np.deg2rad(2) or np.linalg.norm(xy-brake)>.010:
                brake=None;history.clear()
            else:
                history.append((xy.copy(),actual_yaw))
                if len(history)==76 and max(np.linalg.norm(p-xy) for p,_ in history)<.003 and max(abs(wrap(a-actual_yaw)) for _,a in history)<np.deg2rad(.5):
                    print(json.dumps(dict(dock=label,recovered=True,extra_steps=n,wrist_error_mm=1000*dist,yaw_error_deg=float(np.rad2deg(angle)))),flush=True)
                    return tr
        if brake is None:
            bias=np.clip(bias+.02*residual,-.08,.08)
            cmd[16:]=np.clip(residual*[4,4,3]+bias*1.5,[-.09,-.09,-.14],[.09,.09,.14])
        tr=send(cli,pb,tr,cmd)
    raise RuntimeError(f'{label} correction failed at {1000*dist:.1f} mm and {np.rad2deg(angle):.2f} deg')
