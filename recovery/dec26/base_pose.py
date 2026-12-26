"""Recover base pose from observed joints/wrist poses and the official Galbot joint frames."""
import json
import re
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def transform(p,r):
    m=np.eye(4);m[:3,:3]=r.as_matrix();m[:3,3]=p
    return m

def pose(p,q):
    return transform(p,Rotation.from_quat(q))

def vector(body,key,n):
    match=re.search(r"physics:"+key+r" = \(([^)]+)\)",body)
    if not match:raise ValueError(key)
    v=np.fromstring(match.group(1),sep=",")
    if len(v)!=n:raise ValueError(key)
    return v

def chains(asset,names):
    definitions=Path(asset).read_text()
    links={}
    for name,block in re.findall(r'def PhysicsRevoluteJoint "([^"]+)" [^{]*\{([^}]+)\}',definitions):
        if not re.fullmatch(r'(leg|left_arm|right_arm)_joint\d+',name):continue
        parent,child=[re.search(r'physics:body'+str(i)+r' = <[^>]+/([^/>]+)>',block).group(1) for i in (0,1)]
        anchors=[pose(vector(block,"localPos"+str(i),3),np.roll(vector(block,"localRot"+str(i),4),-1)) for i in (0,1)]
        axis="XYZ".index(re.search(r'physics:axis = "(.)"',block).group(1))
        links[child]=(parent,(anchors[0],np.linalg.inv(anchors[1]),np.eye(3)[axis],names.index(name)))
    result=[]
    for side in ('left','right'):
        link=side+'_arm_link7'; chain=[]
        while link!='base_link':
            link,params=links[link];chain.append(params)
        result.append(chain[::-1])
    return result

def fk(chain,q):
    out=np.eye(4)
    for a,b,axis,j in chain:
        out=out@a@transform([0,0,0],Rotation.from_rotvec(q[j]*axis))@b
    return out

class Localization:
    def __init__(self,frames,offsets,scalar_first,default_joints):
        self.frames=frames;self.offsets=offsets;self.scalar_first=scalar_first
        self.default=np.asarray(default_joints)

    def estimates(self,joints,positions,quats):
        out=[]
        for i in range(2):
            q=np.roll(quats[i],-1) if self.scalar_first else quats[i]
            out.append(pose(positions[i],q)@np.linalg.inv(fk(self.frames[i],joints+self.default)@self.offsets[i]))
        return np.stack(out)

    def read(self,o):
        arr=lambda v:np.frombuffer(v,"<f4")
        estimates=self.estimates(arr(o.joint_pos),arr(o.eef_pos).reshape(2,3),arr(o.eef_quat).reshape(2,4))
        diff=np.linalg.norm(estimates[0,:2,3]-estimates[1,:2,3])
        angles=np.arctan2(estimates[:,1,0],estimates[:,0,0])
        if diff>.025 or np.cos(angles[0]-angles[1])<np.cos(np.deg2rad(3)):
            raise ValueError("two-arm base localization disagreement")
        return estimates[:,:2,3].mean(axis=0),float(np.angle(np.exp(1j*angles).mean()))

def calibrate():
    import h5py
    root=Path("/workspace/hero");seed=root/"training/seed"
    asset=root/"repo/robofinals/data/assets/galbot_one_golf_description/usd/payloads/Physics/physics.usda"
    frames=chains(asset,json.loads((seed/"scene.json").read_text())["robot_joint_names"])
    with h5py.File(seed/"demo.h5") as h:
        d=h["data/demo_0"];joints=d["obs/joint_pos"][:];pos=d["obs/eef_pos"][:];quats=d["obs/eef_quat"][:];base=d["diagnostics/base_pose"][:]
        default=d["pre_action_states/articulation/robot/joint_position"][0].reshape(-1)-joints[0]
    candidates=[]
    for first in (False,True):
        offsets=[np.linalg.inv(pose(base[0,:3],base[0,3:])@fk(chain,joints[0]+default))@pose(pos[0,i],np.roll(quats[0,i],-1) if first else quats[0,i]) for i,chain in enumerate(frames)]
        loc=Localization(frames,offsets,first,default)
        errors=[]
        for t in range(7,len(base),47):
            b=loc.estimates(joints[t],pos[t],quats[t])
            xy=np.linalg.norm(b[:,:2,3]-base[t,:2],axis=1)*1000
            angle=(Rotation.from_matrix(b[:,:3,:3]).inv()*Rotation.from_quat(base[t,3:])).magnitude()
            errors.extend(zip(xy,np.rad2deg(angle)))
        p95=np.percentile(errors,95,axis=0);mx=np.max(errors,axis=0)
        candidates.append((p95[0],dict(samples=len(errors),scalar_first=first,p95_mm_deg=p95.tolist(),max_mm_deg=mx.tolist(),offsets=[v.tolist() for v in offsets],default=default.tolist())))
    record=min(candidates,key=lambda x:x[0])[1]
    print(json.dumps({k:v for k,v in record.items() if k not in ("offsets","default")}),flush=True)
    if record["p95_mm_deg"][0]>.01*1000 or record["p95_mm_deg"][1]>1:raise ValueError("base reconstruction validation failed")
    (seed/"fk-calibration.json").write_text(json.dumps(record,indent=2))
    return Localization(frames,record["offsets"],record["scalar_first"],record["default"])

def load_localization(root):
    seed=root/"training/seed"
    record=json.loads((seed/"fk-calibration.json").read_text())
    asset=root/"repo/robofinals/data/assets/galbot_one_golf_description/usd/payloads/Physics/physics.usda"
    frames=chains(asset,json.loads((seed/"scene.json").read_text())["robot_joint_names"])
    return Localization(frames,record["offsets"],record["scalar_first"],record["default"])

def velocity_error(xy,yaw,target):
    delta=target[:2]-xy
    local=Rotation.from_euler('z',-yaw).apply([*delta,0])[:2]
    angle=np.arctan2(np.sin(target[2]-yaw),np.cos(target[2]-yaw))
    return np.r_[local,angle]

def drive_step(o,loc,target,donor_velocity,last):
    xy,yaw=loc.read(o)
    error=velocity_error(xy,yaw,target)
    vel=donor_velocity+np.clip(error*[1.2,1.2,2.0],[-.10,-.10,-.15],[.10,.10,.15])
    return last+np.clip(vel-last,[-.09,-.09,-.06],[.09,.09,.06])

def stage_approach(cli,pb,tr,loc,target,hold):
    """Brake at the staging waypoint; the precise handle dock follows separately."""
    from collections import deque
    from carry import obs,send
    parked=deque(maxlen=76)
    brake_xy=None
    zero_steps=0
    for n in range(650):
        xy,yaw=loc.read(obs(tr))
        error=velocity_error(xy,yaw,target)
        dist=float(np.linalg.norm(error[:2]))
        cmd=hold.copy();cmd[16:]=0
        if brake_xy is None and dist<=.020 and abs(error[2])<=np.deg2rad(3):
            brake_xy=xy.copy();zero_steps=0;parked.clear();peak_excursion=0.
        if brake_xy is not None:
            excursion=float(np.linalg.norm(xy-brake_xy))
            peak_excursion=max(peak_excursion,excursion)
            if excursion>.010 or dist>.025 or abs(error[2])>np.deg2rad(4) or zero_steps>=250:
                brake_xy=None;parked.clear()
            else:
                parked.append((xy,yaw))
                if len(parked)==76:
                    travel=max(np.linalg.norm(p-xy) for p,_ in parked)
                    turn=max(abs(np.angle(np.exp(1j*(a-yaw)))) for _,a in parked)
                    if travel<=.003 and turn<=np.deg2rad(.5):
                        print(json.dumps(dict(dock='settle_approach_front_handle',steps=n,settled=True,
                            physical_xy_error_mm=1000*dist,brake_drift_mm=1000*peak_excursion,
                            zero_steps=zero_steps,physical_yaw_error_deg=float(np.rad2deg(error[2])))),flush=True)
                        return tr
                zero_steps+=1
        if brake_xy is None:
            cmd[16:]=np.clip(error*[2.5,2.5,3],[-.1,-.1,-.18],[.1,.1,.18])
        tr=send(cli,pb,tr,cmd)
    raise RuntimeError(f"coarse approach did not physically settle: {dist:.4f} m, {np.rad2deg(error[2]):.2f} deg")

def park(cli,pb,tr,loc,target,hold,label):
    from collections import deque
    from carry import obs,send
    positions=deque(maxlen=25);angles=deque(maxlen=25)
    dwell=0;braking=False;integral=np.zeros(3)
    for n in range(650):
        xy,yaw=loc.read(obs(tr));error=velocity_error(xy,yaw,target)
        positions.append(xy);angles.append(yaw);dist=np.linalg.norm(error[:2])
        braking=bool(dist<(.010 if braking else .008) and abs(error[2])<np.deg2rad(1.8 if braking else 1.25))
        cmd=hold.copy();cmd[16:]=0
        if braking:
            delta_angles=np.asarray(angles)-yaw
            stable=(len(positions)==25 and np.max(np.linalg.norm(np.stack(positions)-xy,axis=1))<.003
                    and np.max(np.abs(np.arctan2(np.sin(delta_angles),np.cos(delta_angles))))<.008)
            dwell=dwell+1 if stable else 0;integral[:]=0
        else:
            dwell=0;integral=np.clip(integral+error*.02,-.03,.03)
            cmd[16:]=np.clip(error*[2.5,2.5,3]+.7*integral,[-.10,-.10,-.18],[.10,.10,.18])
        if dwell>=75:
            print(json.dumps(dict(dock=label,settled=True,steps=n,base_xy_error_mm=float(1000*dist),base_yaw_error_deg=float(np.rad2deg(error[2])))),flush=True)
            return tr
        tr=send(cli,pb,tr,cmd)
    raise RuntimeError(f"{label}: measured base did not park, XY {dist:.4f} m yaw {np.rad2deg(error[2]):.2f} deg")

if __name__=="__main__":calibrate()
