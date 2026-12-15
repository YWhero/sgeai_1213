import numpy as np
from scipy.spatial.transform import Rotation


def find_window(path,n):
    with np.load(path) as src:
        base=src["root_pose"][:n]
    yaw=np.unwrap(Rotation.from_quat(base[:,3:]).as_euler("xyz")[:,2])
    span=50
    xy=1000*np.linalg.norm(base[span:,:2]-base[:-span,:2],axis=1)
    angle=np.abs(np.rad2deg(yaw[span:]-yaw[:-span]))
    # Rank one-second windows by translation plus rotation at a 0.3 m radius.
    first=int(np.argmax(xy+300*np.deg2rad(angle)))
    return dict(center=first+span//2,first=first,last=first+span,n=n,
                window_xy_mm=float(xy[first]),window_yaw_deg=float(angle[first]))


def adjust(action,i,window,name):
    if name=="reference":
        return
    center=window["center"]
    spread=110
    distance=(i-center)/max(1,min(spread,center if i<=center else window["n"]-1-center))
    if abs(distance)>=1:
        return
    weight=(1+np.cos(np.pi*distance))/2
    if name in ("lift3","lift_retract"):
        action[9]+=.003*weight
    if name in ("retract4","lift_retract"):
        direction=action[7:9].copy()
        action[7:9]-=.004*weight*direction/max(1e-8,np.linalg.norm(direction))
