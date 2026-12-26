"""Diagnostic-only observer. Record simulator state separately from the gRPC policy."""
import json
import os
from pathlib import Path
import runpy
import time
from robofinals.distributed.grpc_policy import GrpcPolicyServer

trace=Path(os.environ["ECM_PART_TRACE"])
handle=GrpcPolicyServer._handle
ticks=0
debug_face_time={}
debug_face_peak={}
held_face_time={}
held_face_peak={}
debug_center=None

def restore_post_tray(scene,raw):
    """Local suffix diagnosis only. Preserve the new episode's sampled sponge pose."""
    import h5py
    import torch
    global debug_center
    start=int(os.environ.get('ECM_DEBUG_START','5769'))
    if start not in (5769,12930,15316):raise ValueError('unsupported isolated diagnostic start')
    with h5py.File('/workspace/hero/training/seed/demo.h5') as f:
        d=f['data/demo_0']
        debug_center=d['pre_action_states/rigid_object/Chamber002/root_pose'][50,:3]
        state={kind:{name:{k:torch.as_tensor(a[start:start+1],device=raw.device) for k,a in fields.items()}
                     for name,fields in group.items()} for kind,group in d['pre_action_states'].items()}
        sponge=scene.get_state(is_relative=True)['rigid_object']['spongebody']['root_pose']
        if start==5769:state['rigid_object']['spongebody']['root_pose']=sponge.clone()
        scene.reset_to(state,is_relative=True)
        for name,asset in scene.articulations.items():
            names=asset.data.joint_names
            pos=[i for i,n in enumerate(names) if name!='robot' or ('arm_joint' not in n and n not in ('right_gripper_joint','left_gripper_joint'))]
            vel=[i for i,n in enumerate(names) if name!='robot' or not n.startswith('wheel')]
            for ix,k,fn in [(pos,'joint_position',asset.set_joint_position_target_index),(vel,'joint_velocity',asset.set_joint_velocity_target_index)]:
                if ix:fn(target=torch.as_tensor(d['initial_state/articulation/'+name+'/'+k][:,ix],device=raw.device),joint_ids=ix)
        scene.write_data_to_sim()
        raw.sim.forward()
        for _ in range(3):raw.sim.render()

def record(self,item):
    global ticks
    if item.method=='Step' and ticks==0 and os.environ.get('ECM_DEBUG_POST')=='1':
        if not trace.parent.name.startswith('dock-debug-post-'):raise ValueError('debug trace must be isolated')
        restore_post_tray(self._env.unwrapped.scene,self._env.unwrapped)
    handle(self,item)
    if item.method!="Step" or item.result is None:return
    ticks+=1
    if debug_center is not None and os.environ.get('ECM_DEBUG_FACES')=='1':
        import numpy as np
        raw=self._env.unwrapped
        task=raw.cfg.isaaclab_arena_env.task
        xyz=(raw.scene['spongebody'].data.root_pos_w-raw.scene.env_origins)[0].cpu().numpy()
        dx,dy,dz=xyz-debug_center
        height=dz+task.CHAMBER_FLOOR_BELOW_PART_M
        dist=[task.CHAMBER_INNER_HALF_X+dx,task.CHAMBER_INNER_HALF_X-dx,
              task.CHAMBER_INNER_HALF_Y+dy,task.CHAMBER_INNER_HALF_Y-dy,height]
        face=task.WIPE_FACE_NAMES[int(np.argmin(dist))]
        contact=bool(task.check_declared_contact(raw,('spongebody','chamber'))[0])
        touched=contact and -task.WIPE_FACE_OUTSIDE_TOLERANCE_M<=min(dist)<=task.WIPE_FACE_MAX_DISTANCE_M and height<=task.CHAMBER_INNER_HEIGHT_M
        o=item.result.observations[0]
        wrist=np.frombuffer(o.eef_pos,'<f4').reshape(2,3)[1]
        jaw=np.frombuffer(o.gripper_pos,'<f4')[1]
        held=.18<np.linalg.norm(xyz-wrist)<.36 and .65<jaw<1.56
        for name in task.WIPE_FACE_NAMES:
            debug_face_time[name]=debug_face_time.get(name,0.)+raw.step_dt if touched and name==face else 0.
            debug_face_peak[name]=max(debug_face_peak.get(name,0.),debug_face_time[name])
            held_face_time[name]=held_face_time.get(name,0.)+raw.step_dt if touched and held and name==face else 0.
            held_face_peak[name]=max(held_face_peak.get(name,0.),held_face_time[name])
    if ticks%10:return
    scene=self._env.unwrapped.scene
    def xyz(name):
        return scene[name].data.root_pos_w[0].detach().cpu().tolist()
    import numpy as np
    wrist=np.frombuffer(item.result.observations[0].eef_pos,"<f4").reshape(2,3)[1]
    origin=scene.env_origins[0].detach().cpu().numpy()
    part=np.array(xyz("Chamber002"))-origin
    raw=self._env.unwrapped
    task=raw.cfg.isaaclab_arena_env.task
    lid_norm,lid_angle=task._lid_state(raw)
    with trace.open("a") as f:
        f.write(json.dumps(dict(tick=ticks,clock=time.monotonic(),debug_face_peak_s=debug_face_peak,
            held_face_peak_s=held_face_peak,part=part.tolist(),sponge=(np.array(xyz("spongebody"))-origin).tolist(),
            replacement=(np.array(xyz('Chamber002_01'))-origin).tolist(),lid_norm=float(lid_norm[0]),lid_angle=float(lid_angle[0]),
            base=(np.array(xyz("robot"))-origin).tolist(),right=wrist.tolist()))+"\n")
GrpcPolicyServer._handle=record
runpy.run_module("robofinals.applications.eval.entrypoints.env_server",run_name="__main__")
