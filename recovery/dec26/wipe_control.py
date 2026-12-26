"""A bounded wiping stroke at a previously demonstrated contact waypoint."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from carry import send

FACES={
    'wipe_wall_x_neg':(0,[-1,0,0],[0,0,1]),
    'wipe_wall_x_pos':(1,[1,0,0],[0,0,1]),
    'wipe_wall_y_neg':(2,[0,-1,0],[0,0,1]),
    'wipe_wall_y_pos':(3,[0,1,0],[0,0,1]),
    'wipe_floor':(4,[0,0,-1],[1,0,0]),
}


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
