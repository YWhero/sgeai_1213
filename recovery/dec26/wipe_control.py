"""A bounded wiping stroke at a previously demonstrated contact waypoint."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from carry import send
from base_pose import pose


def wrist_pose(xyz,quat,loc):
    return pose(xyz,np.roll(quat,-1) if loc.scalar_first else quat)


class HeldSponge:
    """Infer the grasp from RGB before closure and the observed wrist at closure."""
    def __init__(self,target,base,donor_base_yaw,source):
        self.center=source[:3].copy()
        xy,yaw=base
        self.center[:2]=xy+Rotation.from_euler('z',yaw).apply([*target.center_local,0])[:2]
        spin=Rotation.from_euler('z',target.turn+yaw-donor_base_yaw)
        self.rotation=(spin*Rotation.from_quat(source[3:])).as_quat()

    def close(self,o,loc,donor_sponge,donor_hand):
        xyz=np.frombuffer(o.eef_pos,'<f4').reshape(2,3)[1]
        quat=np.frombuffer(o.eef_quat,'<f4').reshape(2,4)[1]
        observed=np.linalg.inv(pose(self.center,self.rotation))@wrist_pose(xyz,quat,loc)
        donor=np.linalg.inv(pose(donor_sponge[:3],donor_sponge[3:]))@donor_hand
        self.grasp_delta=observed@np.linalg.inv(donor)
        print(json.dumps(dict(estimated_grasp_length_mm=1000*np.linalg.norm(observed[:3,3]),
              grasp_offset_at_close_mm=1000*np.linalg.norm(observed[:3,3]-donor[:3,3]))),flush=True)

    def apply(self,cmd,source,donor_hand,base_yaw,weight):
        # Transfer only the initial grasp difference. The seed's in-hand pose
        # itself evolves across contact; a fixed object-to-hand pose loses it.
        object_pose=pose(source[:3],source[3:])
        wanted=object_pose@self.grasp_delta@np.linalg.inv(object_pose)@donor_hand
        inv=Rotation.from_euler('z',-base_yaw)
        shift=inv.apply(wanted[:3,3]-donor_hand[:3,3])
        cmd[7:10]+=weight*shift*min(1.,.085/max(1e-8,np.linalg.norm(shift)))
        world=Rotation.from_matrix(wanted[:3,:3]@donor_hand[:3,:3].T)
        rot=(inv*world*inv.inv()).as_rotvec()
        rot*=weight*min(1.,np.deg2rad(25)/max(1e-8,np.linalg.norm(rot)))
        cmd[10:14]=(Rotation.from_rotvec(rot)*Rotation.from_quat(cmd[10:14])).as_quat()
        return cmd

FACES={
    'wipe_wall_x_neg':(0,[-1,0,0],[0,0,1]),
    'wipe_wall_x_pos':(1,[1,0,0],[0,0,1]),
    'wipe_wall_y_neg':(2,[0,-1,0],[0,0,1]),
    'wipe_wall_y_pos':(3,[0,1,0],[0,0,1]),
    'wipe_floor':(4,[0,0,-1],[1,0,0]),
}


class WallApproach:
    def __init__(self):
        self.release=0.
        self.lost=0
        self.lag=0.

    def correct(self,cmd,donor_cmd,reference_hand,reference_base,loc,o,name,frame,near):
        from docking import commanded_wrist_goal
        if not near:
            self.release=max(0.,self.release-.00045)
        normal=np.asarray(FACES[name][1],dtype=float)
        body=loc.read(o)
        goal,_=commanded_wrist_goal(reference_hand,donor_cmd,cmd,reference_base,body,loc.scalar_first)
        actual=np.frombuffer(o.eef_pos,'<f4').reshape(2,3)[1]
        jaw=np.frombuffer(o.gripper_pos,'<f4')[1]
        self.lost=self.lost+1 if jaw>1.58 else 0
        if self.lost>=12:raise RuntimeError(f'sponge lost approaching {name} at reference frame {frame}')
        residual=np.dot(goal[1]-actual,normal)
        self.lag=.87*self.lag+.13*residual
        if near:
            # Back off before the original deepest contact waypoint. A lagging
            # wrist plus a narrowing jaw is a precursor to the sponge ejecting.
            target=np.clip(self.lag-.003,0.,.045)
            if jaw>1.36:target=max(.018,target)
            self.release+=np.clip(target-self.release,-.00016,.00048)
        cmd[7:10]-=Rotation.from_euler('z',-body[1]).apply(normal)*self.release
        if frame%80==0:
            print(json.dumps(dict(wall=name,frame=frame,normal_lag_mm=1000*self.lag,
                      retreat_mm=1000*self.release,jaw=float(jaw))),flush=True)
        return cmd


def anchors(segments,contact_times):
    selected={}
    for s in segments:
        name=s['name']
        if name not in FACES:continue
        lo,hi=int(s['start']),int(s['stop'])
        durations=contact_times[lo:hi,FACES[name][0]]
        end=int(np.argmax(durations))
        count=int(round(durations[end]/.02))
        if count>0:selected[lo+max(0,end-count//2)]=name
    return selected


def stroke(cli,pb,tr,hold,loc,name):
    if hold[15]>=0:raise ValueError('wipe requires the closed-gripper command')
    _,n,t=FACES[name]
    normal=np.array(n,dtype=float)
    inv=Rotation.from_euler('z',-loc.read(tr.observations[0])[1])
    normal_body,tangent=inv.apply([n,t])
    cmd=hold.copy()
    cmd[16:]=0
    for _ in range(18):tr=send(cli,pb,tr,cmd)
    def measurements():
        o=tr.observations[0]
        return np.frombuffer(o.eef_pos,'<f4').reshape(2,3)[1],float(np.frombuffer(o.gripper_pos,'<f4')[1])
    start,jaw=measurements()
    if jaw>1.56:raise RuntimeError(f'sponge lost before {name}: jaw={jaw:.3f}')
    depth=0.
    for i in range(165):
        wrist,jaw=measurements()
        if jaw>1.56:raise RuntimeError(f'sponge lost during {name}: jaw={jaw:.3f}')
        # Measured normal motion lag is an observable proxy for surface resistance.
        # Contact time is independently checked from the simulator; the policy
        # neither reads the sensor nor counts this proxy as a scoring event.
        lag=depth-float(np.dot(wrist-start,normal))
        if i<95:
            depth=float(np.clip(depth+np.clip(.12*(.0035-lag),-.00030,.00034),0.,.024))
        progress=np.clip((i-42)/95.,0.,1.)
        arc=.028*(1.-np.cos(2*np.pi*progress))*.5
        taper=np.clip((164-i)/26.,0.,1.)
        cmd[7:10]=hold[7:10]+normal_body*depth*taper+tangent*arc
        tr=send(cli,pb,tr,cmd)
    print(json.dumps(dict(wipe_stroke=name,normal_excursion_mm=depth*1000,
                          tangent_excursion_mm=28,final_grip=measurements()[1])),flush=True)
    return tr


if __name__=='__main__':
    # An identical grasp must reproduce every original wiping command, even
    # when the sponge shifts inside the gripper later in the donor episode.
    import h5py
    from types import SimpleNamespace
    from pathlib import Path
    from base_pose import load_localization
    root=Path('/workspace/hero')
    loc=load_localization(root)
    with h5py.File(root/'training/seed/demo.h5') as f:
        d=f['data/demo_0']
        t=5935+190
        sponge=d['pre_action_states/rigid_object/spongebody/root_pose'][:]
        xyz=d['obs/eef_pos'][:]
        quat=d['obs/eef_quat'][:]
        held=object.__new__(HeldSponge)
        held.center,held.rotation=sponge[t,:3],sponge[t,3:]
        o=SimpleNamespace(eef_pos=xyz[t].tobytes(),eef_quat=quat[t].tobytes())
        held.close(o,loc,sponge[t],wrist_pose(xyz[t,1],quat[t,1],loc))
        worst=0.
        for i in range(6441,11950,10):
            cmd=d['actions'][i]
            updated=held.apply(cmd.copy(),sponge[i],wrist_pose(xyz[i,1],quat[i,1],loc),.3,1.)
            worst=max(worst,np.linalg.norm(cmd[7:10]-updated[7:10]))
            assert abs(np.dot(updated[10:14],cmd[10:14]))>.99999
        assert worst<1e-5
        print(json.dumps(dict(identity_max_position_error_mm=1000*worst)),flush=True)
