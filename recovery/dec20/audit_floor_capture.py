"""Independently reopen final floor clips and recompute contact and observation alignment."""
import json
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.distance import pdist

folder=Path("/workspace/hero/augmentation/seed006_pilot/wave2/floor")
summary=[]
with h5py.File("/workspace/hero/seed_full/validated/seed_006/demo.h5") as donor:
    schema={k:(v.shape[1:],v.dtype) for k,v in donor["data/demo_0/obs"].items()}
for path in sorted(folder.glob("*.h5")):
    with h5py.File(path) as clip:
        d=clip["data/demo_0"]
        report=json.loads(d.attrs["validation"])
        labels=d["actions"][:]
        n=len(labels)
        assert n==report["recorded_frames"] and labels.shape==(n,19)
        assert set(schema)==set(d["obs"])
        for k,(shape,dtype) in schema.items():
            v=d["obs/"+k]
            assert v.shape==(n,*shape) and v.dtype==dtype
            for start in range(0,n,16):
                frames=v[start:start+16]
                if k.endswith("_rgb"):
                    assert np.all(np.ptp(frames,axis=(1,2,3))>0)
                else:
                    assert np.isfinite(frames).all()
        assert np.isfinite(labels).all() and not labels[:,16:].any()
        assert np.allclose(labels[:,:7],labels[0,:7]) and (labels[:,14:16]==labels[0,14:16]).all()
        assert np.abs(d["obs/actions"][1:]-labels[:-1]).max()<1e-4
        contact=d["qa/floor_contact"][:]
        points=d["qa/sponge_xyz"][:]
        assert contact.shape==(n,) and points.shape==(n,3)
        change=np.diff(np.r_[False,contact,False].astype(int))
        intervals=[(a,b) for a,b in zip(np.where(change==1)[0],np.where(change==-1)[0]) if b-a>=125]
        span=max((float(pdist(points[a:b,:2]).max()*1000) for a,b in intervals),default=0.)
        assert span>=20 and abs(span-report["span_at_2_5s_mm"])<.01
        summary.append(dict(file=path.name,frames=n,span_mm=span,contact_s=.02*max(b-a for a,b in intervals),all_rgb_frames_decoded=True))
target=folder/"reopened_clips.json"
tmp=target.with_suffix(".pending")
tmp.write_text(json.dumps(summary,indent=2))
tmp.replace(target)
print("FLOOR_FILES_VERIFIED",summary,flush=True)
