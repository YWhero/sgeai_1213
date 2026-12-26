"""Check the handoff gates on the original good grasp and on its pre-grasp observation."""
from types import SimpleNamespace
import h5py
import numpy as np
from carry import handoff, Transport, blend_place

def observation(data,i):
    values={k:data["obs"][k][i].tobytes() for k in ("eef_pos","gripper_pos","right_hand_camera_rgb")}
    return SimpleNamespace(observations=[SimpleNamespace(**values)],terminated=[False],truncated=[False])

class Replay:
    def __init__(self,item):
        self.item=item
        self.sent=[]
    def step(self,batch,timeout):
        self.sent.append(batch[0])
        return self.item

with h5py.File("/workspace/hero/training/seed/demo.h5") as h:
    data=h["data/demo_0"]
    pb=SimpleNamespace(Action=lambda values:values,ActionBatch=lambda actions:actions)
    t=5056
    hold=data["actions"][t]
    target=data["obs/eef_pos"][t]
    grip=data["obs/gripper_pos"][t,1]
    replay=Replay(observation(data,t))
    tr,measured,disk=handoff(replay,pb,replay.item,hold,target,grip)
    assert np.all(np.asarray(replay.sent)[:,16:]==0)
    transport=Transport(hold,measured,target,disk,grip)
    replay.sent.clear()
    transport.move(replay,pb,tr,data["actions"][5057],target,1.57,0)
    assert len(replay.sent)==2 and np.allclose(np.asarray(replay.sent)[:,:16],hold[:16])
    for n in (0,25,74,100,300):
        action=data["actions"][5318+n]
        c=blend_place(hold,action,n)
        assert c[15]==action[15] and np.isclose(np.linalg.norm(c[10:14]),1) and np.all(c[16:]==0)
    early=Replay(observation(data,4700))
    try:handoff(early,pb,early.item,hold,target,grip)
    except RuntimeError:pass
    else:raise AssertionError("accepted pre-grasp")
    print("reference grasp accepted, pre-grasp rejected, carry and place command checks passed")
