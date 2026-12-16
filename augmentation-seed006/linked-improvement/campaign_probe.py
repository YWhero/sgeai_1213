import csv
import json
import runpy
import shutil
import time
import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.distance import pdist
from config4 import WAVE,SEED,PILOT,START,GROUPS,CASES,atomic

from pathlib import Path
BASE=Path(__file__).resolve().parent.parent/'wave5'
api=runpy.run_path(str(BASE/"reset_lib.py"),init_globals=dict(env=env,raw=raw,task=task,PICK_LIBRARY_ONLY=True))
reset,step,array,body,pose=[api[k] for k in ("reset_before_dock","advance","array","current_pose","pose")]
skills={s["name"]:s for s in json.loads((SEED/"skills.json").read_text())["skills"]}
with (SEED/"segments.csv").open() as sf:
    segments=list(csv.DictReader(sf))
stage={t:r for r in segments for t in range(int(r["start"]),int(r["stop"]))}
parts={"place_old_part":"Chamber002","install_new_part":"Chamber002_01","pick_new_part":"Chamber002_01"}
walls={"wipe_front":[2],"wipe_left_back_right":[0,3,1]}

def contact_reader():
    from pxr import UsdPhysics
    paths={p.GetName():str(p.GetPath()) for p in raw.sim.stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    links=sorted(k for k in paths if k.startswith(("left_arm_link","right_arm_link","left_gripper","right_gripper")))
    left=np.array([s.startswith("left") for s in links])
    fixtures=["Chamber001_Lid001","Chamber001"]+[f"Chamber001_Prop{i:03d}" for i in range(1,5)]
    views=[raw.sim.physics_sim_view.create_rigid_contact_view(paths[k],[paths[s] for s in links]) for k in fixtures]
    def read():
        forces=np.stack([np.linalg.norm(array(v.get_contact_force_matrix(dt=raw.physics_dt)).reshape(len(links),3),axis=1) for v in views])
        return np.stack([forces[:,mask].sum(1) for mask in (left,~left)])
    return read

def check_wall(point,origin):
    x,y,z=point-origin
    height=z+task.CHAMBER_FLOOR_BELOW_PART_M
    d=[x+task.CHAMBER_INNER_HALF_X,task.CHAMBER_INNER_HALF_X-x,y+task.CHAMBER_INNER_HALF_Y,task.CHAMBER_INNER_HALF_Y-y,height]
    face=int(np.argmin(d))
    if (-task.WIPE_FACE_OUTSIDE_TOLERANCE_M<=d[face]<=task.WIPE_FACE_MAX_DISTANCE_M and height<=task.CHAMBER_INNER_HEIGHT_M
            and bool(task.check_declared_contact(raw,("spongebody","chamber"))[0])):
        return face
    return -1

def intervals(ranges):
    result=[]
    for a,b in ranges:
        if result and result[-1][1]==a: result[-1][1]=b
        else: result.append([a,b])
    return result

def generate(g,name,j,dest=None,carry=None):
    skill=skills[name]; begin=START[name]; first,end=skill["start"],skill["stop"]
    ranges=intervals(skill["ranges"])
    slots={t:(k,t-a,b-a) for k,(a,b) in enumerate(ranges) for t in range(a,b)}
    opening=name=="open_lid_handoff"; closing=name=="close_lid"; wiping=name in walls
    placing=name in ("place_old_part","set_down_sponge","install_new_part")
    asset=parts.get(name,"spongebody")
    ref=g["pre_action_states"]; obj_source=ref[f"rigid_object/{asset}/root_pose"]
    seed_base=ref["articulation/robot/root_pose"][begin:end]
    source=g["actions"][begin:end]
    support_delta = (layout['empty'] if name=='place_old_part' else
                     layout['full'] if name=='pick_new_part' else
                     [0.,0.] if name=='set_down_sponge' else layout['chamber'])
    target_delta = np.r_[support_delta, 0.]
    expected=obj_source[end-1].copy()
    expected[:3] += target_delta
    origin = np.asarray(scene_check["cavity_reference"])
    hand_ref=g["obs/eef_pos"]; quat_ref=g["obs/eef_quat"]
    def donor_grip(t):
        return np.linalg.solve(pose(np.r_[hand_ref[t,1],quat_ref[t,1]]),pose(obj_source[t]))
    grip_start=donor_grip(first);grip_end=donor_grip(end-1)
    reset.__globals__["first_dock"]=begin
    # Restore the donor's held object in its actual hand frame. Move resting
    # objects with their current support, according to the checkpoint phase.
    offsets={"Chamber001_01":layout["chamber"]}
    if name!="place_old_part": offsets["Chamber002"]=layout["chamber"] if opening else layout["empty"]
    if name!="install_new_part": offsets["Chamber002_01"]=layout["chamber"] if closing else layout["full"]
    free_sponge=name in ("place_old_part","open_lid_handoff")
    pad=layout["sponge"] if free_sponge else (0.,0.)
    if carry is None:
        reset(g,dict(dx=pad[0],dy=pad[1],yaw=layout["yaw"] if free_sponge else 0.,offsets=offsets))
    elif name!="place_old_part":
        raise ValueError("The linked prefix ends with the old part in the right hand")
    sense=contact_reader() if opening or closing else None
    stop_dock=int(stage[begin]["stop"])
    pre=np.array(CASES[j],dtype=float)*[.001,.001,np.pi/180]
    if name=="pick_new_part": pre[0]-=.025
    extra=348 if opening else 50
    obs=None;last=source[0].copy();base_anchor=None;prevslot=-1
    carry_slip=0.
    carry_angle=0.
    if carry is not None:
        last=carry["action"].copy()
    points=[];faces=[];lids=[];forces=[];rightgrip=[];end_rel=[];maxxy=maxyaw=0.;initial_grip=None
    wall_trace = [] if name == "wipe_left_back_right" and dest is not None else None
    obj0=None;maxheld=0.;buffers={};zero_run=0;minsettle=None;last_mode=None
    baseline_lid=0.;saved=0;start_obj_z=None
    official_targets=None;transition_start=None;command_jump_mm=0.
    release_start=None;release_delta=None;extra_drive_steps=0;alignment_report=None

    for t in range(begin,end+extra):
        row=stage[min(t,end-1)] if t<end else (stage[t] if opening else stage[end-1])
        mode=row["mode"];active=row["active_arm"]
        idx=t-begin;root=body("robot")
        if carry is not None and t==stop_dock and globals().get('settled_endpoint',False):
            hold=last.copy();hold[16:]=0
            initial=body('robot').copy();history=[initial.copy()];telemetry=[]
            reached=False;max_coast=0.;stable_span=1e9;stable_yaw=1e9
            for wait_step in range(250):
                obs=step(hold);current=body('robot').copy();history.append(current)
                max_coast=max(max_coast,float(np.linalg.norm(current[:2]-initial[:2])*1000))
                try:
                    term=raw.action_manager.get_term('base_velocity_action')
                    processed=array(term._processed_actions)[0].tolist()
                except Exception:processed=[]
                telemetry.append(dict(t=(wait_step+1)*.02,pose=current.tolist(),processed_base=processed))
                wrist=pose(np.r_[array(obs['eef_pos'])[0,1],array(obs['eef_quat'])[0,1]])
                error_grip=np.linalg.solve(carry['grip'],np.linalg.solve(wrist,pose(body(asset))))
                carry_slip=max(carry_slip,1000*float(np.linalg.norm(error_grip[:3,3])))
                carry_angle=max(carry_angle,float(np.rad2deg(R.from_matrix(error_grip[:3,:3]).magnitude())))
                extra_drive_steps+=1
                if len(history)>=76:
                    tail=np.asarray(history[-76:])
                    stable_span=float(np.linalg.norm(tail[:,:2]-tail[-1,:2],axis=1).max()*1000)
                    ang=R.from_quat(tail[:,3:]).as_euler('xyz')[:,2]
                    stable_yaw=float(np.rad2deg(np.abs((ang-ang[-1]+np.pi)%(2*np.pi)-np.pi)).max())
                    if max_coast<=10 and stable_span<1 and stable_yaw<.2:
                        reached=True;break
            root=body('robot')
            alignment_report=dict(policy='settled_endpoint_v1',reached=reached,steps=wait_step+1,
                settle_seconds=(wait_step+1)*.02,max_coast_mm=max_coast,stable_window_mm=stable_span,
                stable_window_deg=stable_yaw,final_pose=root.tolist(),telemetry=telemetry)
        if carry is not None and t==stop_dock and globals().get('dock_target_pose') is not None and not globals().get('settled_endpoint',False):
            target=np.asarray(dock_target_pose,dtype=float)
            target_yaw=R.from_quat(target[3:]).as_euler('xyz')[2]
            reached=False;rounds=[];total_steps=0
            hold=last.copy();hold[16:]=0
            for align_round in range(3):
                correction_count=0
                for correction_count in range(180):
                    current=body('robot');yaw=R.from_quat(current[3:]).as_euler('xyz')[2]
                    error=target[:2]-current[:2];angle=(target_yaw-yaw+np.pi)%(2*np.pi)-np.pi
                    if np.linalg.norm(error)<.0015 and abs(angle)<np.deg2rad(.3):
                        break
                    velocity=2.5*error;limit=globals().get('dock_align_speed',.08)
                    velocity*=min(1.,limit/max(float(np.linalg.norm(velocity)),1e-9))
                    correction=hold.copy();correction[16:18]=R.from_euler('z',-yaw).apply(np.r_[velocity,0])[:2]
                    correction[18]=np.clip(2*angle,-.16,.16)
                    obs=step(correction)
                    wrist=pose(np.r_[array(obs['eef_pos'])[0,1],array(obs['eef_quat'])[0,1]])
                    error_grip=np.linalg.solve(carry['grip'],np.linalg.solve(wrist,pose(body(asset))))
                    carry_slip=max(carry_slip,1000*float(np.linalg.norm(error_grip[:3,3])))
                    carry_angle=max(carry_angle,float(np.rad2deg(R.from_matrix(error_grip[:3,:3]).magnitude())))
                    total_steps+=1;extra_drive_steps+=1
                before_settle=body('robot').copy()
                for _ in range(85):
                    obs=step(hold)
                    wrist=pose(np.r_[array(obs['eef_pos'])[0,1],array(obs['eef_quat'])[0,1]])
                    error_grip=np.linalg.solve(carry['grip'],np.linalg.solve(wrist,pose(body(asset))))
                    carry_slip=max(carry_slip,1000*float(np.linalg.norm(error_grip[:3,3])))
                    carry_angle=max(carry_angle,float(np.rad2deg(R.from_matrix(error_grip[:3,:3]).magnitude())))
                    total_steps+=1;extra_drive_steps+=1
                current=body('robot');yaw=R.from_quat(current[3:]).as_euler('xyz')[2]
                error=target[:2]-current[:2];angle=(target_yaw-yaw+np.pi)%(2*np.pi)-np.pi
                position_mm=float(np.linalg.norm(error)*1000)
                angle_deg=float(abs(np.rad2deg(angle)))
                settle_mm=float(np.linalg.norm(current[:2]-before_settle[:2])*1000)
                rounds.append(dict(correction_steps=correction_count+1,post_settle_position_error_mm=position_mm,
                                   post_settle_angle_error_deg=angle_deg,settle_motion_mm=settle_mm))
                if position_mm<2 and angle_deg<.5 and settle_mm<1:
                    reached=True;break
            alignment_report=dict(reached=reached,steps=total_steps,target=target.tolist(),rounds=rounds,
                                  position_error_mm=position_mm,angle_error_deg=angle_deg)
        if t==first and alignment_report is not None and alignment_report.get('policy')=='settled_endpoint_v1':
            shift=float(np.linalg.norm(body('robot')[:2]-np.asarray(alignment_report['final_pose'])[:2])*1000)
            alignment_report['post_wait_shift_mm']=shift
            alignment_report['reached']=bool(alignment_report['reached'] and shift<1)
        if t==first:
            obj0=body(asset);start_obj_z=float(obj0[2]);baseline_lid=abs(float(np.rad2deg(array(raw.scene["Chamber001_01"].data.joint_pos)[0,0])))
            hand=pose(np.r_[array(obs["eef_pos"])[0,1],array(obs["eef_quat"])[0,1]])
            initial_grip=float(np.linalg.norm(np.linalg.solve(hand,pose(obj0))[:3,3]-grip_start[:3,3])*1000)
            transition_start=last.copy()
            if globals().get("official_pair") is not None:
                official_targets={}
                for side,src in official_pair.items():
                    reference=src.reference_object.copy();reference[:3,3]+=target_delta
                    side_index=0 if side=="left" else 1
                    observed=pose(np.r_[array(obs["eef_pos"])[0,side_index],array(obs["eef_quat"])[0,side_index]])
                    official_targets[side]=src.transform(reference,observed)
            if globals().get("official_source") is not None:
                reference=official_source.reference_object.copy()
                reference[:3,3]+=target_delta
                official_targets=official_source.transform(reference,hand)
            if carry is not None:
                actual_grip=np.linalg.solve(hand,pose(obj0))
                wrist_adjust=grip_start@np.linalg.inv(actual_grip)
                if globals().get('control_frame_compensation',False):
                    # T_world_observed = T_world_control @ C.  A correction
                    # computed in the observed frame must be conjugated by C
                    # before right-multiplying an official control-frame goal.
                    C=np.asarray(carry['control_to_observed'])
                    wrist_adjust=C@wrist_adjust@np.linalg.inv(C)
                grip_start=actual_grip
        if t>=end and not opening:
            cmd=last.copy()
        else:
            cmd=(source[idx] if t<end else g["actions"][t]).copy()
            if mode in ("BASE","SETTLE"):
                cmd[:16]=last[:16]
                if t<stop_dock:
                    frac=(t-begin+.5)/(stop_dock-begin)
                    cmd[16:]+=pre*(1-np.cos(2*np.pi*frac))/((stop_dock-begin)*.02)
            else:
                if t>=first:
                    # Preserve the original commanded world target at the measured dock.
                    donor_root=pose(seed_base[idx])
                    donor_root[:3,3] += target_delta
                    world_from_donor=np.linalg.solve(pose(root),donor_root)
                    for handnum,side in enumerate(("left","right")):
                        off=7*handnum
                        if active in ("both",side):
                            arm=pose(cmd[off:off+7])
                            retarget=world_from_donor@arm
                            if isinstance(official_targets,dict):
                                retarget=np.linalg.inv(pose(root))@official_targets[side][t-first]
                            elif official_targets is not None and side=="right":
                                retarget=np.linalg.inv(pose(root))@official_targets[t-first]
                            if carry is not None and side=="right":
                                retarget=retarget@wrist_adjust
                                retarget[2,3]+=globals().get('placement_clearance_m',0.)
                            blend=min(1.,(t-first)/50.)
                            if j==0 and not np.any(target_delta): blend=0.
                            cmd[off:off+3]+=blend*(retarget[:3,3]-arm[:3,3])
                            rot=R.from_matrix(arm[:3,:3]);delta=rot.inv()*R.from_matrix(retarget[:3,:3])
                            cmd[off+3:off+7]=(rot*R.from_rotvec(blend*delta.as_rotvec())).as_quat()
                            if globals().get("smooth_handoff",False) and carry is not None and side=="right":
                                u=min(1.,(t-first+1)/75.);u=u*u*(3-2*u)
                                a=R.from_quat(transition_start[off+3:off+7]);b=R.from_matrix(retarget[:3,:3])
                                cmd[off:off+3]=(1-u)*transition_start[off:off+3]+u*retarget[:3,3]
                                cmd[off+3:off+7]=(a*R.from_rotvec(u*(a.inv()*b).as_rotvec())).as_quat()
                        else:
                            cmd[off:off+7]=last[off:off+7];cmd[14+handnum]=last[14+handnum]
        if carry is not None and globals().get('release_body_frame',False) and mode=='MANIP' and t<end and cmd[15]>=0:
            # After release there is no held object to compensate. Smoothly join
            # the source free-hand retreat in the robot body frame.
            donor_free=pose(source[idx][7:14])
            if release_start is None:
                release_start=t;release_delta=pose(last[7:14])@np.linalg.inv(donor_free)
            u=min(1.,(t-release_start)/max(1,end-1-release_start));u=u*u*(3-2*u)
            delta=np.eye(4);delta[:3,3]=(1-u)*release_delta[:3,3]
            delta[:3,:3]=R.from_rotvec((1-u)*R.from_matrix(release_delta[:3,:3]).as_rotvec()).as_matrix()
            free=delta@donor_free
            cmd[7:10]=free[:3,3];cmd[10:14]=R.from_matrix(free[:3,:3]).as_quat()
        if mode=="MANIP" and np.any(cmd[16:]):raise ValueError("nonzero base command in manipulation")
        if t<end and mode=="MANIP" and last_mode=="SETTLE":
            minsettle=zero_run if minsettle is None else min(minsettle,zero_run)
        zero_run=zero_run+1 if mode=="SETTLE" and not cmd[16:].any() else 0
        last_mode=mode
        if t in slots:
            k,i,n=slots[t]
            if k!=prevslot: base_anchor=root.copy();prevslot=k
            if t==first: measured_dock=root.tolist()
            if dest is not None:
                group=dest.require_group(f"data/demo_{k}")
                if i==0:group.attrs["source_range"]=ranges[k]
                values={"actions":cmd,**{"obs/"+key:array(obs[key])[0] for key in g["obs"]}}
                values['qa/pre_action_robot_pose']=root.copy()
                values['qa/pre_action_object_pose']=body(asset).copy()
                for key,value in values.items():
                    if (k,key) not in buffers:
                        buffers[k,key]=group.create_dataset(key,(n,*value.shape),dtype=value.dtype,compression="lzf",chunks=(1,*value.shape))
                    buffers[k,key][i]=value
            saved+=1
        if t==first:command_jump_mm=float(1000*np.linalg.norm(cmd[7:10]-last[7:10]))
        if carry is not None and globals().get('slow_carry',False) and mode=='BASE':
            slow=cmd.copy();slow[16:]*=.5
            for _ in range(2):
                obs=step(slow)
                wrist=pose(np.r_[array(obs['eef_pos'])[0,1],array(obs['eef_quat'])[0,1]])
                rel=np.linalg.solve(wrist,pose(body(asset)))
                error=np.linalg.solve(carry['grip'],rel)
                carry_slip=max(carry_slip,1000*float(np.linalg.norm(error[:3,3])))
                carry_angle=max(carry_angle,float(np.rad2deg(R.from_matrix(error[:3,:3]).magnitude())))
                if slow[15]>=0:raise ValueError('Open gripper during carry')
            extra_drive_steps+=1
        else:
            obs=step(cmd)
        last=cmd
        if t<first:
            if carry is not None:
                wrist=pose(np.r_[array(obs["eef_pos"])[0,1],array(obs["eef_quat"])[0,1]])
                rel=np.linalg.solve(wrist,pose(body(asset)))
                error=np.linalg.solve(carry["grip"],rel)
                carry_slip=max(carry_slip,1000*float(np.linalg.norm(error[:3,3])))
                carry_angle=max(carry_angle,float(np.rad2deg(R.from_matrix(error[:3,:3]).magnitude())))
                if cmd[15]>=0:raise ValueError("Open gripper during carry")
            continue
        base=body("robot");obj=body(asset)
        if t in slots:
            maxxy=max(maxxy,float(np.linalg.norm(base[:2]-base_anchor[:2])*1000))
            yaw=(R.from_quat(base[3:]).as_euler("xyz")[2]-R.from_quat(base_anchor[3:]).as_euler("xyz")[2]+np.pi)%(2*np.pi)-np.pi
            maxyaw=max(maxyaw,float(abs(np.rad2deg(yaw))))
        points.append(obj.copy());rightgrip.append(float(cmd[15]))
        if opening or closing:
            lids.append(abs(float(np.rad2deg(array(raw.scene["Chamber001_01"].data.joint_pos)[0,0]))))
            forces.append(sense())
        elif wiping:
            faces.append(check_wall(obj[:3],origin))
        hand=pose(np.r_[array(obs["eef_pos"])[0,1],array(obs["eef_quat"])[0,1]])
        grip=np.linalg.solve(hand,pose(obj));end_rel.append(grip)
        if wall_trace is not None and t < end:
            wall_trace.append((t, faces[-1], cmd.copy(), root.copy(), base.copy(), obj.copy(),
                               grip[:3, 3].copy(), stage[t]["name"]))
        if wiping or (placing and t<end and cmd[15]<0):
            maxheld=max(maxheld,float(1000*np.linalg.norm(grip[:3,3]-grip_start[:3,3])))
    pts=np.array(points);grips=np.asarray(rightgrip);held=np.asarray(end_rel)
    checks={"settle":minsettle is not None and minsettle>=75,"frames":saved==sum(b-a for a,b in ranges)}
    report=dict(skill=name,case=j,variant=CASES[j],layout=layout,actual_dock=measured_dock,
                inherited_grasp="seed_006 checkpoint",frames=saved,ranges=ranges,drift_mm=maxxy,drift_deg=maxyaw,min_settle_steps=minsettle)
    # Compare drift against the donor in each contiguous approach, with a small noise allowance.
    bounds={"pick_new_part":(53.576,8.2965),"place_old_part":(30,5),"set_down_sponge":(15,2),
            "install_new_part":(15,3),"wipe_front":(12,2),"wipe_left_back_right":(28,5),
            "open_lid_handoff":(45,8),"close_lid":(15,5)}
    xy,yaw=bounds[name];checks["base_drift"]=maxxy<xy and maxyaw<yaw
    if carry is not None:
        checks["held_during_dock"]=carry_slip<10 and carry_angle<15
        report.update(inherited_grasp="uninterrupted extraction",dock_slip_mm=carry_slip,dock_slip_deg=carry_angle,
                      hand_to_part_at_extraction=carry["grip"].tolist(),hand_to_part_at_dock=grip_start.tolist())
    if placing:
        dpos=float(np.linalg.norm(pts[-1,:3]-expected[:3])*1000)
        drot=float(np.rad2deg((R.from_quat(pts[-1,3:]).inv()*R.from_quat(expected[3:])).magnitude()))
        stable=float(np.linalg.norm(pts[-50:,:3]-pts[-1,:3],axis=1).max()*1000)
        opened=np.flatnonzero(grips>=0)
        checks.update(initially_held=initial_grip<35 and grips[0]<0,held_until_release=maxheld<45,
                      stable_release=bool(len(opened) and np.all(grips[opened[0]:]>=0) and stable<4),
                      pose=dpos<({"place_old_part":45,"install_new_part":12,"set_down_sponge":40}[name]))
        if name=="install_new_part":checks["orientation"]=drot<12
        if name=="place_old_part":
            x,y,half,rim=scene_check["tray_geometry"]
            checks["in_tray"]=bool((np.abs(pts[-1,:2]-[x,y])<half).all() and pts[-1,2]<rim)
        report.update(position_error_mm=dpos,orientation_error_deg=drot,settled_motion_mm=stable)
    elif name=="pick_new_part":
        delta=np.linalg.inv(grip_end)@held[-50:];rise=float((pts[-50:,2].min()-start_obj_z)*1000)
        checks["held"]=bool(rise>25 and np.all(grips[-50:]<0) and np.linalg.norm(delta[:,:3,3],axis=1).max()<.03 and
            np.rad2deg(R.from_matrix(delta[:,:3,:3]).magnitude()).max()<25 and np.linalg.norm(held[-50:,:3,3]-held[-50,:3,3],axis=1).max()<.01)
        report["hold_lift_mm"]=rise
    elif wiping:
        checks["grasp"]=initial_grip<30 and maxheld<35 and np.all(grips==grips[0]) and grips[0]<0
        for face in walls[name]:
            label="wipe_wall_"+["x_neg","x_pos","y_neg","y_pos"][face]
            allowed=np.array([t in slots and stage[t]["name"]==label for t in range(first,end+extra)])
            # Evaluator order is xmin, xmax, ymin, ymax.
            mask=(np.array(faces)==face)&allowed
            transitions=np.diff(np.r_[False,mask,False].astype(int));runs=list(zip(np.where(transitions==1)[0],np.where(transitions==-1)[0]))
            span=max([float(pdist(pts[a:b,:3][:,[1,2] if face<2 else [0,2]]).max()*1000) for a,b in runs if b-a>=125],default=0.)
            checks["surface_"+str(face)]=span>=20
            report["span_mm_"+str(face)]=span
    elif opening:
        force=np.asarray(forces);before=end-first;both=(force[:,:,0]>2).all(1)
        checks.update(right_lift=max(lids[:638-first])>5,left_support=bool(np.any(force[638-first:987-first,0,0]>2)),
                      release=bool((grips[1203-first:before]>=0).all()),support=bool(both[before-48:before].mean()>=.9 and both[before:].mean()>=.8),
                      angle=lids[before-1]>35 and lids[-1]>70)
        report['support_metrics']={'both_end_fraction':float(both[before-48:before].mean()),
            'both_push_fraction':float(both[before:].mean()),
            'left_end_mean_N':float(force[before-48:before,0,0].mean()),
            'right_end_mean_N':float(force[before-48:before,1,0].mean()),
            'lid_end_deg':float(lids[before-1]),'lid_push_deg':float(lids[-1])}
    else:
        right_force=float(np.asarray(forces)[:,1,:].max())
        checks.update(start_open=baseline_lid>55,stable_closed=max(lids[-50:])<4,right_clear=right_force<2)
        report["right_chamber_peak_N"]=right_force
    report["first_command_jump_mm"]=command_jump_mm
    report["generator"]="official Isaac Lab Mimic" if official_targets is not None else "original custom transform"
    report["smooth_handoff"]=globals().get("smooth_handoff",False)
    report["placement_clearance_m"]=globals().get('placement_clearance_m',0.)
    report['release_body_frame']=globals().get('release_body_frame',False)
    report['extra_drive_steps']=extra_drive_steps
    report['control_frame_compensation']=globals().get('control_frame_compensation',False)
    if alignment_report is not None:
        report['dock_alignment']=alignment_report
        checks['dock_alignment']=alignment_report['reached']
    report["checks"]={k:bool(v) for k,v in checks.items()}
    report["passed"]=all(report["checks"].values())
    if wall_trace is not None:
        trace = dest.create_group("wall_trace")
        for key, values in zip(("frame", "face", "action", "base_before", "base_after",
                                "sponge_after", "grasp_offset", "segment"), zip(*wall_trace)):
            trace[key] = np.asarray(values, dtype="S" if key == "segment" else None)
    return report

def audit_file(path):
    with h5py.File(path) as h:
        return audit_groups(h)

def audit_groups(h):
    for d in h["data"].values():
        a=d["actions"][:];obs=d["obs"]
        if not (a.shape[1]==19 and np.isfinite(a).all() and not a[:,16:].any() and len(obs)==9 and
                np.abs(obs["actions"][1:]-a[:-1]).max()<1e-4):
            return False
        for key,v in obs.items():
            for i in range(0,len(a),16):
                x=v[i:i+16]
                if key.endswith("_rgb"):
                    if x.dtype!=np.uint8 or not np.all(np.ptp(x,axis=(1,2,3))>0):return False
                elif not np.isfinite(x).all():return False
    return True

def campaign(group):
    with h5py.File(SEED/"demo.h5") as h:
        g=h["data/demo_0"]
        for j in range(len(CASES)):
            for name in GROUPS[group]:
                folder=WAVE/name;folder.mkdir(exist_ok=True)
                case=f"case_{j:02d}";summary=folder/(case+".json");path=folder/(case+".h5")
                if summary.exists() or len(list(folder.glob("*.h5")))>=4:continue
                atomic(folder/"progress.json",dict(case=j,phase="screen"))
                try:
                    screened=generate(g,name,j)
                except RuntimeError as exc:
                    if "Episode ended during the local pick probe" not in str(exc):raise
                    screened={"passed":False,"checks":{"uninterrupted":False}}
                row=dict(case=j,screen=screened,accepted=False)
                if screened["passed"]:
                    while shutil.disk_usage(WAVE).free<12*2**30:
                        atomic(folder/"progress.json",dict(case=j,phase="waiting_for_disk"))
                        time.sleep(60)
                    atomic(folder/"progress.json",dict(case=j,phase="camera"))
                    tmp=path.with_suffix(".partial")
                    try:
                        with h5py.File(tmp,"w") as clip:
                            second=generate(g,name,j,clip)
                            clip.attrs["validation"]=json.dumps(second)
                    except RuntimeError as exc:
                        if "Episode ended during the local pick probe" not in str(exc):raise
                        second={"passed":False,"checks":{"uninterrupted":False}}
                    row["camera"]=second
                    if second["passed"] and audit_file(tmp):
                        tmp.replace(path);row["accepted"]=True
                    else:tmp.unlink()
                atomic(summary,row)
                atomic(folder/"clip_audit.json",[
                    {"file":s.stem+".h5","passed":True}
                    for s in sorted(folder.glob("case_*.json")) if json.loads(s.read_text())["accepted"]])
                print("RESULT",name,j,row["accepted"],screened["checks"],flush=True)
    atomic(WAVE/(group+"_done.json"),{"finished":True})
