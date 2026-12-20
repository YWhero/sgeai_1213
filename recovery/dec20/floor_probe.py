"""Measure short floor strokes with official free-base physics; no training labels until QA."""
import runpy
from pathlib import Path
import json
import os
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import pdist

folder = Path("/workspace/hero/augmentation/seed006_pilot")
api = runpy.run_path(str(folder / "sponge_pilot.py"), init_globals=dict(env=env, raw=raw, task=task, PICK_LIBRARY_ONLY=True))
seed_folder = api["seed"]
advance_floor = api["advance"]
get_pose = api["current_pose"]
as_numpy = api["array"]


def floor_contact(point, anchor):
    rel = point-anchor
    height = rel[2] + task.CHAMBER_FLOOR_BELOW_PART_M
    ds = [rel[0]+task.CHAMBER_INNER_HALF_X, task.CHAMBER_INNER_HALF_X-rel[0],
          rel[1]+task.CHAMBER_INNER_HALF_Y, task.CHAMBER_INNER_HALF_Y-rel[1], height]
    return (bool(task.check_declared_contact(raw, ("spongebody","chamber"))[0]) and np.argmin(ds)==4
            and -task.WIPE_FACE_OUTSIDE_TOLERANCE_M <= height <= min(task.WIPE_FACE_MAX_DISTANCE_M,task.CHAMBER_INNER_HEIGHT_M))


def floor_case(g, actions, key, depth, direction):
    offsets = {"floor_1220_00": .00025, "floor_1220_01": -.00025,
               "floor_1220_02": .00050, "floor_1220_03": -.00050}
    dx = offsets.get(key, 0.)
    dy=yaw=0.
    if key.startswith(('floor_a','floor_b')):
        lane, k = key.split('_')[1:]
        sample=int(lane[1])*4+int(k)
        sign=1 if sample%2==0 else -1
        delta=sign*(.00075+.00035*(sample//2))
        if lane[0]=='a':
            dx=delta
        else:
            dy=delta
            if sample>=4:
                yaw=sign*(.15+.08*(sample//2))
    day={}
    if os.environ.get('HERO_DAY_PLAN'):
        plan=json.loads(Path(os.environ['HERO_DAY_PLAN']).read_text())
        day=next(r for r in plan['cases'] if r['name']==key)
        dx,dy,yaw=day['sponge']
    api["reset_before_dock"](g, dict(dx=dx,dy=dy,yaw=yaw))
    anchor = g["pre_action_states/rigid_object/Chamber002/root_pose"][100,:3]
    for action in actions[5769:6441]:
        obs = advance_floor(action)
    def held_error(observation):
        part = get_pose("spongebody")[:3]
        off = Rotation.from_quat(as_numpy(observation["eef_quat"])[0,1]).inv().apply(part-as_numpy(observation["eef_pos"])[0,1])
        return float(np.linalg.norm(off-original_offset))
    if held_error(obs)>.04:
        return dict(name=key, valid_start=False, sponge_dx_m=dx,sponge_dy_m=dy,sponge_yaw_deg=yaw, reason="grasp lost or different on arrival")
    data, flags, applied = [], [], []
    start = get_pose("robot")
    worst_drift = 0.
    def step_floor(cmd):
        nonlocal obs,worst_drift
        assert cmd[15]<0 and not cmd[16:].any()
        obs = advance_floor(cmd)
        xyz = get_pose("spongebody")[:3]
        data.append(xyz);flags.append(floor_contact(xyz,anchor));applied.append(cmd.copy())
        worst_drift=max(worst_drift,float(np.linalg.norm(get_pose("robot")[:2]-start[:2])))
    inserted = False
    insert_start = None
    for action in actions[6441:6973]:
        step_floor(action)
        if direction and flags[-1] and not inserted:
            inserted=True
            insert_start=len(applied)
            seed_base=get_pose("robot")
            orientation=Rotation.from_quat(seed_base[3:])
            initial_target=seed_base[:3]+orientation.apply(action[7:10])
            origin=data[-1].copy()
            for j in range(165):
                fraction=min(1.,j/142.)
                fraction=fraction*fraction*(3.-2.*fraction)
                target_offset=np.array([direction*.045*fraction,0.,-depth*min(1.,j/30.)])
                tracking=np.clip(.5*(origin+target_offset-data[-1]),-.012,.012)
                b=get_pose("robot")
                command=action.copy()
                command[7:10]=Rotation.from_quat(b[3:]).inv().apply(initial_target+target_offset+tracking-b[:3])
                step_floor(command)
            # Reconnect gradually to the next original waypoint.
            last=applied[-1].copy()
            for j in range(1,46):
                t=j/45.;t=t*t*(3.-2.*t)
                cmd=action.copy();cmd[7:10]=(1-t)*last[7:10]+t*action[7:10]
                step_floor(cmd)
    xyz=np.asarray(data); mask=np.asarray(flags)
    transitions=np.diff(np.r_[False,mask,False].astype(int))
    runs=[(int(b-a),float(pdist(xyz[a:b,:2]).max()*1000) if b-a>1 else 0.) for a,b in zip(np.where(transitions==1)[0],np.where(transitions==-1)[0])]
    best=max([span for n,span in runs if n>=125],default=0.)
    last_error=held_error(obs)
    np.savez_compressed(folder/(key+".npz"),actions=applied,sponge_xyz=xyz,floor_contact=mask)
    return dict(name=key,split=day.get('split','train'),valid_start=True,inserted=inserted,source_range=[6441,6973],
                synthetic_range=[insert_start,insert_start+210] if inserted else None,
                sponge_dx_m=dx,sponge_dy_m=dy,sponge_yaw_deg=yaw,depth_mm=depth*1000,stroke_direction=direction,
                max_contact_s=max([n for n,_ in runs],default=0)*.02,span_at_2_5s_mm=best,
                final_grasp_error_mm=last_error*1000,drift_mm=worst_drift*1000,
                qualifies_for_camera_collection=bool(best>=20. and last_error<.025 and worst_drift<.025))


with h5py.File(seed_folder/"demo.h5") as handle:
    g=handle["data/demo_0"]
    original_offset=Rotation.from_quat(g["obs/eef_quat"][6441,1]).inv().apply(
        g["pre_action_states/rigid_object/spongebody/root_pose"][6441,:3]-g["obs/eef_pos"][6441,1])
    source_actions=g["actions"][:6973]
    for key,depth,sign in ([] if globals().get("FLOOR_LIBRARY_ONLY") else [("floor_control",0.,0),("floor_press2",.002,1),("floor_press4",.004,1),("floor_reverse",.003,-1)]):
        result=floor_case(g,source_actions,key,depth,sign)
        with (folder/"floor_results.jsonl").open("a") as file:
            file.write(json.dumps(result)+"\n")
        print("FLOOR",result,flush=True)
