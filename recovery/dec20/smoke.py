"""Record and independently reopen eight pre-action observations in the official scene."""
import json
from pathlib import Path
import h5py
import numpy as np
import torch

c=Path('/workspace/hero/campaign1220')
with h5py.File('/workspace/hero/seed_full/validated/seed_006/demo.h5') as seed:
    obs_schema={k:(v.shape[1:],v.dtype) for k,v in seed['data/demo_0/obs'].items()}
    cmd=seed['data/demo_0/actions'][0].copy()
assert cmd.shape==(19,)
cmd[16:]=0
obs,_=env.reset()
path=c/'smoke.h5'
partial=path.with_suffix('.partial')
with h5py.File(partial,'w') as file:
    group=file.create_group('data/demo_0')
    group['actions']=np.repeat(cmd[None],8,axis=0)
    for i in range(8):
        policy=obs['policy']
        assert set(policy)==set(obs_schema)
        for k,(shape,dtype) in obs_schema.items():
            val=policy[k]
            if hasattr(val,'torch'):
                val=val.torch
            value=val.detach().cpu().numpy()[0]
            assert value.shape==shape and value.dtype==dtype
            data=group.require_dataset('obs/'+k,(8,*shape),dtype=dtype,compression='lzf')
            data[i]=value
        obs,_,ended,truncated,_=env.step(torch.as_tensor(cmd[None],device=raw.device))
        assert not ended[0] and not truncated[0]
partial.replace(path)
with h5py.File(path) as f:
    g=f['data/demo_0']
    rgb={k:float(g['obs/'+k][3].std()) for k in obs_schema if k.endswith('_rgb')}
    error=float(np.abs(g['obs/actions'][1:]-g['actions'][:-1]).max())
    assert len(rgb)==3 and min(rgb.values())>2 and error<1e-4
    (c/'smoke.json').write_text(json.dumps(dict(steps=8,dt=.02,fields=sorted(obs_schema),actions=19,
                                                rgb_std=rgb,alignment_max=error,reopened=True),indent=2))
