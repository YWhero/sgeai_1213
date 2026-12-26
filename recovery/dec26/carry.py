"""Checks and commands for transporting the old disk, using official observations."""
from collections import deque
import json
import cv2
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def obs(transition):
    if any(transition.terminated) or any(transition.truncated):
        raise RuntimeError("episode ended during old-disk handoff")
    return transition.observations[0]

def hands(o):
    return np.frombuffer(o.eef_pos,"<f4").reshape(2,3)

def jaw(o):
    return float(np.frombuffer(o.gripper_pos,"<f4")[1])

@lru_cache(maxsize=1)
def templates():
    path=Path('/workspace/hero/training/extract-adapter/handoff_templates.npz')
    with np.load(path) as d:return d['rgb']

def image_distance(o):
    rgb=np.frombuffer(o.right_hand_camera_rgb,np.uint8).reshape(8,28,8,28,3)
    coarse=rgb.mean(axis=(1,3)).ravel()/255.
    return float(np.sqrt(np.square(templates()-coarse).mean(axis=1)).min())

def rim(o):
    rgb=np.frombuffer(o.right_hand_camera_rgb,np.uint8).reshape(224,224,3)
    gray=cv2.medianBlur(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),5)
    for lo,hi,p1,p2 in ((62,98,70,25),(55,108,65,20)):
        circles=cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,1,25,param1=p1,param2=p2,minRadius=lo,maxRadius=hi)
        if circles is not None:
            for x,y,r in circles[0]:
                if 75<x<178 and 54<y<151:return np.array([x,y,r])
    return None

def send(cli,pb,tr,command):
    obs(tr)
    return cli.step(pb.ActionBatch(actions=[pb.Action(values=command.tolist())]),timeout=300)

def handoff(cli,pb,tr,hold,ref_pos,ref_grip):
    command=hold.copy()
    command[16:]=0
    if command[15]>=0:raise ValueError("old disk needs a closed right gripper")
    samples=deque(maxlen=8)
    visual=deque(maxlen=8)
    calibrated=os.environ.get('ECM_GRASP_EVIDENCE')=='1'
    for tick in range(120):
        o=obs(tr)
        if tick%3==0:
            samples.append((hands(o).copy(),jaw(o),rim(o)))
            if calibrated:visual.append(image_distance(o))
            residual=np.linalg.norm(hands(o)-ref_pos,axis=1)
            seen=[r for _,_,r in samples if r is not None]
            if len(samples)==8 and len(seen)>=(4 if calibrated else 6):
                steady=np.max(np.ptp(np.stack([x for x,_,_ in samples]),axis=0))<.008
                closed=max(abs(v-ref_grip) for _,v,_ in samples)<.22
                stable_rim=np.max(np.ptp(np.stack(seen)[:,:2],axis=0))<12
                if calibrated:
                    closed=all(1.57<=v<=1.64 for _,v,_ in samples)
                    stable_rim=sum(d<.16 for d in visual)>=7
                if steady and closed and stable_rim and max(residual)<.095:
                    print(json.dumps(dict(handoff="old_disk",frame=tick,hand_errors_mm=(residual*1000).tolist(),jaw=jaw(o),rim=np.median(seen,axis=0).tolist())),flush=True)
                    return tr,hands(o).copy(),np.median(seen,axis=0)
        tr=send(cli,pb,tr,command)
    raise RuntimeError(f"old-disk handoff failed: wrist errors={residual.tolist()}, jaw={jaw(o)}, rim sightings={len(seen)}")

class Transport:
    def __init__(self,hold,actual_hands,ref_hands,rim_center,grip):
        self.hold=hold.copy()
        self.offset=(actual_hands-ref_hands).mean(axis=0)[:2]
        self.rim=rim_center
        self.grip=grip
        self.last_velocity=np.zeros(3)
        self.misses=0

    def move(self,cli,pb,tr,action,target,yaw,tick,localizer=None,waypoint=None):
        # Preserve the demonstrated route and halve its feed-forward speed.
        # Integrate two 20 ms commands per donor frame; correct XY tracking in body axes.
        for substep in range(2):
            o=obs(tr)
            if tick%8==0 and substep==0:
                seen=rim(o)
                plausible=seen is not None and np.linalg.norm(seen[:2]-self.rim[:2])<36
                if os.environ.get('ECM_GRASP_EVIDENCE')=='1':
                    plausible=1.56<=jaw(o)<=1.65 and (plausible or image_distance(o)<.19)
                self.misses=0 if plausible else self.misses+1
                if self.misses>=5 or abs(jaw(o)-self.grip)>.30:
                    brake=self.hold.copy();brake[16:]=0
                    for _ in range(75):tr=send(cli,pb,tr,brake)
                    raise RuntimeError("old disk visually lost or jaw opened during transport")
            velocity=.5*action[16:].copy()
            if localizer is None:
                error=target.mean(axis=0)[:2]+self.offset-hands(o).mean(axis=0)[:2]
                body_error=Rotation.from_euler("z",-yaw).apply([*error,0])[:2]
                velocity[:2]+=np.clip(body_error,-.07,.07)*.8
            else:
                from base_pose import velocity_error
                xy,angle=localizer.read(o)
                velocity+=np.clip(velocity_error(xy,angle,waypoint)*[1.2,1.2,2],-.09,.09)
            self.last_velocity+=np.clip(velocity-self.last_velocity,-.035,.035)
            cmd=self.hold.copy();cmd[16:]=self.last_velocity
            tr=send(cli,pb,tr,cmd)
        return tr

def blend_place(previous,command,n):
    # Ease into the donor target over 1.5 s without mixing a gripper release.
    u=np.clip((n+1)/75,0,1)
    weight=1-(u*u*(3-2*u))
    out=command.copy()
    out[7:10]+=weight*(previous[7:10]-out[7:10])
    q=out[10:14].copy()
    start=previous[10:14]*(-1 if np.dot(q,previous[10:14])<0 else 1)
    out[10:14]=q*(1-weight)+start*weight
    out[10:14]/=np.linalg.norm(out[10:14])
    out[:7]=previous[:7];out[14]=previous[14];out[16:]=0
    return out

class Placement:
    """Small Cartesian corrections to the donor path, with a separate release check."""
    def __init__(self):
        self.filtered=np.zeros(3)
        self.released=False

    def correct(self,tr,cmd,yaw,previous_goal):
        # Compare the *current* hand with its previous-frame expected pose.
        error=previous_goal-hands(obs(tr))[1]
        local=Rotation.from_euler("z",-yaw).apply(error)
        self.filtered=.87*self.filtered+.13*np.clip(.70*local,-.025,.025)
        out=cmd.copy()
        if not self.released:out[7:10]+=self.filtered
        return out

    def release(self,cli,pb,tr,cmd,goal,yaw):
        closed=cmd.copy();closed[15]=-1;closed[16:]=0
        samples=deque(maxlen=15)
        for n in range(180):
            o=obs(tr)
            wrist=hands(o)[1]
            error=goal-wrist
            samples.append(wrist.copy())
            if len(samples)==15 and np.max(np.ptp(np.stack(samples),axis=0))<.004:
                if np.linalg.norm(error[:2])<.025 and abs(error[2])<.015 and jaw(o)>1.39:
                    print(json.dumps(dict(release_ready=True,wait_steps=n,error_mm=(1000*error).tolist())),flush=True)
                    self.released=True
                    return tr
            tr=send(cli,pb,tr,self.correct(tr,closed,yaw,goal))
        raise RuntimeError("release target not reached with a steady wrist and closed gripper")
