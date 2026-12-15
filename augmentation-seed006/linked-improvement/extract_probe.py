"""Screen physically executed docks and local grasp paths. Store traces for successful repeats."""
from pathlib import Path
import runpy
import json
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

pilot=Path("/workspace/hero/augmentation/seed006_pilot")
work=pilot/"wave2"/study
work.mkdir(exist_ok=True,parents=True)
lib=runpy.run_path(str(pilot/"sponge_pilot.py"),init_globals=dict(env=env,raw=raw,task=task,PICK_LIBRARY_ONLY=True))
reset=lib["reset_before_dock"]
step=lib["advance"]
pose=lib["pose"]
now=lib["current_pose"]
arr=lib["array"]
if study=="part":
    dock,settle,pick,end=12930,13010,13086,14123
    skill,object_name="pick_new_part","Chamber002_01"
    variations=[("control",0.,0.,False),("track",0.,0.,True),("forward12",.012,0.,True),
                ("forward25",.025,0.,True),("left12",0.,.012,True),("right12",0.,-.012,True),
                ("back12",-.012,0.,True),("back25",-.025,0.,True)]
else:
    dock,settle,pick,end=3545,3604,3680,5057
    skill,object_name="extract_old_part","Chamber002"
    variations=[("control",0.,0.,False),("track",0.,0.,True),("forward10",.010,0.,True),("right10",0.,-.010,True)]
reset.__globals__["first_dock"]=dock


def evaluate(g, original, targets, spec):
    name,forward,left,track=spec
    reset(g,dict(dx=0,dy=0,yaw=0))
    for t in range(dock,pick):
        cmd=original[t-dock].copy()
        if t<settle and (forward or left):
            # Integrated raised cosine adds the requested displacement in body coordinates.
            multiplier=(1-np.cos(2*np.pi*(t-dock+.5)/(settle-dock)))/((settle-dock)*.02)
            cmd[16:18]+=multiplier*np.array([forward,left])
        if t>=settle:
            assert not cmd[16:].any()
        obs=step(cmd)
    root=now("robot")
    obj=now(object_name)
    anchor=pose(obj)
    if globals().get("official_source") is not None:
        wrist=pose(np.r_[arr(obs["eef_pos"])[0,1],arr(obs["eef_quat"])[0,1]])
        targets=np.linalg.inv(anchor)@official_source.transform(anchor,wrist)
    datasets={}
    base_trace=[];object_trace=[];held=[];controls=[];lid=[]
    for i in range(end-pick+50):
        if i<end-pick:
            cmd=original[pick-dock+i].copy()
            if track:
                target=np.linalg.inv(pose(now("robot")))@anchor@targets[i]
                f=min(1.,i/50.);f=f*f*(3-2*f)
                donor=Rotation.from_quat(cmd[10:14])
                delta=(donor.inv()*Rotation.from_matrix(target[:3,:3])).as_rotvec()
                cmd[10:14]=(donor*Rotation.from_rotvec(f*delta)).as_quat()
                cmd[7:10]+=f*(target[:3,3]-cmd[7:10])
        if globals().get("phase") is not None and i<end-pick:
            before_adjust=cmd[7:10].copy()
            phase["adjust"](cmd,i,focus,name)
            cmd[7:10]=before_adjust+globals().get('phase_scale',1.)*(cmd[7:10]-before_adjust)
        assert not cmd[16:].any() and np.allclose(cmd[:7],original[pick-dock,:7],atol=1e-6)
        if i<end-pick and globals().get("capture_file") is not None:
            group=capture_file.require_group("data/demo_0")
            values={"actions":cmd,**{"obs/"+key:arr(obs[key])[0] for key in g["obs"]}}
            values['qa/pre_action_robot_pose']=now('robot').copy()
            values['qa/pre_action_object_pose']=now(object_name).copy()
            for key,value in values.items():
                if key not in datasets:
                    datasets[key]=group.create_dataset(key,(end-pick,*value.shape),dtype=value.dtype,compression="lzf",chunks=(1,*value.shape))
                datasets[key][i]=value
        obs=step(cmd)
        part=now(object_name)
        wrist=pose(np.r_[arr(obs["eef_pos"])[0,1],arr(obs["eef_quat"])[0,1]])
        held.append(np.linalg.inv(wrist)@pose(part))
        object_trace.append(part);base_trace.append(now("robot"));controls.append(cmd.copy())
        lid.append(float(arr(raw.scene["Chamber001_01"].data.joint_pos)[0,0]))
    bases=np.array(base_trace);objects=np.array(object_trace);held=np.array(held)
    yaw=Rotation.from_quat(bases[:,3:]).as_euler("xyz")[:,2]-Rotation.from_quat(root[3:]).as_euler("xyz")[2]
    yaw=float(np.rad2deg(abs((yaw+np.pi)%(2*np.pi)-np.pi)).max())
    drift=float(1000*np.linalg.norm(bases[:,:2]-root[:2],axis=1).max())
    rise=float(1000*(objects[-50:,2].min()-obj[2]))
    grip_local=np.linalg.inv(pose(np.r_[g["obs/eef_pos"][end-1,1],g["obs/eef_quat"][end-1,1]]))@pose(
        g["pre_action_states/rigid_object/"+object_name+"/root_pose"][end-1])
    diff=np.linalg.inv(grip_local)@held[-50:]
    offset=float(1000*np.linalg.norm(diff[:,:3,3],axis=1).max())
    angle=float(np.rad2deg(Rotation.from_matrix(diff[:,:3,:3]).magnitude()).max())
    slip=float(1000*np.linalg.norm(held[-50:,:3,3]-held[-50,:3,3],axis=1).max())
    closed=bool(np.all(np.asarray(controls)[-50:,15]<0))
    physical=bool(rise>25 and slip<10 and offset<30 and angle<25 and closed)
    result=dict(name=name,skill=skill,physically_held=physical,forward_mm=forward*1000,left_mm=left*1000,
                min_hold_lift_mm=rise,hold_slip_mm=slip,grasp_offset_mm=offset,grasp_angle_deg=angle,
                drift_mm=drift,drift_deg=yaw,actual_dock=root.tolist(),hold_s=1.,full_episode=False,
                better_base_than_seed=bool(physical and drift<(53.576 if study=="part" else 16.561) and yaw<(8.2965 if study=="part" else 2.906)))
    np.savez_compressed(work/(name+".npz"),actions=controls,root_pose=base_trace,object_pose=object_trace,lid_joint=lid)
    result["generator"]="official Isaac Lab Mimic" if globals().get("official_source") is not None else "original custom transform"
    result["phase_adjustment_applied"]=globals().get("phase") is not None and name!="reference"
    result['phase_scale']=globals().get('phase_scale',1.)
    return result


journal=work/"results.jsonl"
previous={json.loads(s)["name"] for s in journal.read_text().splitlines()} if journal.exists() else set()
with h5py.File(lib["seed"]/"demo.h5") as h,h5py.File(lib["seed"]/"augmentation.h5") as aug:
    g=h["data/demo_0"]; a=g["actions"][dock:end]
    group=aug["skills/"+skill]
    assert np.array_equal(group["source_index"][:],np.arange(pick,end))
    targets=group["reference_relative_target"][:,1].astype("f8")
    for spec in ([] if globals().get("STUDY_LIBRARY_ONLY") else variations):
        if spec[0] in previous:
            continue
        report=evaluate(g,a,targets,spec)
        with journal.open("a") as output:
            output.write(json.dumps(report)+"\n")
        print("PART_STUDY",report,flush=True)
