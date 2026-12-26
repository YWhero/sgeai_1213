"""Diagnostic-only observer. Record simulator state separately from the gRPC policy."""
import json
import os
from pathlib import Path
import runpy
from robofinals.distributed.grpc_policy import GrpcPolicyServer

trace=Path(os.environ["ECM_PART_TRACE"])
handle=GrpcPolicyServer._handle
ticks=0
def record(self,item):
    global ticks
    handle(self,item)
    if item.method!="Step" or item.result is None:return
    ticks+=1
    if ticks%10:return
    scene=self._env.unwrapped.scene
    def xyz(name):
        return scene[name].data.root_pos_w[0].detach().cpu().tolist()
    import numpy as np
    wrist=np.frombuffer(item.result.observations[0].eef_pos,"<f4").reshape(2,3)[1]
    origin=scene.env_origins[0].detach().cpu().numpy()
    part=np.array(xyz("Chamber002"))-origin
    with trace.open("a") as f:
        f.write(json.dumps(dict(tick=ticks,part=part.tolist(),base=(np.array(xyz("robot"))-origin).tolist(),right=wrist.tolist()))+"\n")
GrpcPolicyServer._handle=record
runpy.run_module("robofinals.applications.eval.entrypoints.env_server",run_name="__main__")
