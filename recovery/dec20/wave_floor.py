import json
from pathlib import Path
import runpy
import h5py
import numpy as np

pilot=Path("/workspace/hero/augmentation/seed006_pilot")
work=pilot/"wave2"/"floor"
work.mkdir(exist_ok=True,parents=True)
lib=runpy.run_path(str(work.parent/"floor_probe.py"),init_globals=dict(env=env,raw=raw,task=task,FLOOR_LIBRARY_ONLY=True))
run=lib["floor_case"]
ctx=run.__globals__
ctx["folder"]=work
advance=lib["advance_floor"]
to_array=lib["as_numpy"]

def collect(g,actions,name,depth,sign):
    prefix=6441-5769
    frame=0
    prev_obs=None
    tmp=work/(name+".partial")
    with h5py.File(tmp,"w") as file:
        d=file.create_group("data/demo_0")
        fields={}
        def record(cmd):
            nonlocal frame,prev_obs
            if frame>=prefix:
                idx=frame-prefix
                values={"actions":cmd}
                values.update({"obs/"+k:to_array(v)[0] for k,v in prev_obs.items()})
                for key,val in values.items():
                    if key not in fields:
                        fields[key]=d.create_dataset(key,(742,*val.shape),dtype=val.dtype,chunks=(1,*val.shape),compression="lzf")
                    fields[key][idx]=val
            prev_obs=advance(cmd)
            frame+=1
            return prev_obs
        ctx["advance_floor"]=record
        result=run(g,actions,name,depth,sign)
        n=max(0,frame-prefix)
        result["recorded_frames"]=n
        if n:
            cmd=d["actions"][:n]
            cameras=[k for k in d["obs"] if k.endswith("_rgb")]
            camera_ok=len(cameras)==3 and all(d["obs/"+k][n//2].std()>2 and np.any(d["obs/"+k][0]!=d["obs/"+k][n//2]) for k in cameras)
            alignment=float(np.abs(d["obs/actions"][1:n]-cmd[:-1]).max())
            result.update(action_alignment_max=alignment,camera_ok=bool(camera_ok),base_zero=bool((cmd[:,16:]==0).all()),
                          inactive_arm_fixed=bool(np.allclose(cmd[:,:7],cmd[0,:7],atol=1e-6)),gripper_closed=bool((cmd[:,15]==cmd[0,15]).all() and cmd[0,15]<0))
        result["accepted"]=bool(n==742 and result.get("qualifies_for_camera_collection") and result["camera_ok"]
                                and result["action_alignment_max"]<1e-4 and result["base_zero"] and result["inactive_arm_fixed"] and result["gripper_closed"])
        if result["accepted"]:
            with np.load(work/(name+".npz")) as qa:
                for k in ("sponge_xyz","floor_contact"):
                    d.create_dataset("qa/"+k,data=qa[k])
            d.attrs["validation"]=json.dumps(result)
    if result["accepted"]:
        tmp.replace(work/(name+".h5"))
    else:
        tmp.unlink()
    return result

journal=work/"results.jsonl"
previous={json.loads(s)["name"] for s in journal.read_text().splitlines()} if journal.exists() else set()
with h5py.File(lib["seed_folder"]/"demo.h5") as f:
    g=f["data/demo_0"]
    actions=g["actions"][:6973]
    for name,depth,sign in [("forward2",.002,1),("reverse3",.003,-1),("forward1p5",.0015,1),("reverse2p5",.0025,-1)]:
        if name not in previous:
            result=collect(g,actions,name,depth,sign)
            with journal.open("a") as log:
                log.write(json.dumps(result)+"\n")
            print("FLOOR_CAPTURE",result,flush=True)
