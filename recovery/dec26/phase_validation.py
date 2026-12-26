"""Compare the baseline and trained checkpoint on the same unseen extraction windows."""
import gc
import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation
from gr00t.policy.gr00t_policy import Gr00tPolicy
from phase_finetune import T,ROOT,TASKS

def main():
    import av
    ck=ROOT/'pilot450/checkpoint-450'
    if not (ck/'model.safetensors.index.json').exists():raise RuntimeError('pilot checkpoint not complete')
    results={}
    for name,source in [('baseline99k',ROOT/'source/latest'),('phase450',ck)]:
        torch.manual_seed(42)
        model=Gr00tPolicy('new_embodiment',str(source),device='cuda')
        summary={}
        for stage,text in enumerate(TASKS):
            folder=ROOT/'validation'/str(stage); rows=json.loads((folder/'manifest.json').read_text())
            errors=[]
            for row in rows:
                key='episode_%06d'%row['episode_index'];df=pd.read_parquet(folder/'data/chunk-000'/(key+'.parquet'))
                y=np.stack(df.action);ids=np.unique(np.linspace(0,len(df)-24,7).astype(int))
                frames={}
                for camera in ('head','left_wrist','right_wrist'):
                    with av.open(str(folder/'videos/chunk-000'/('observation.images.'+camera)/(key+'.mp4'))) as v:
                        frames[camera]={i:f.to_ndarray(format='rgb24') for i,f in enumerate(v.decode(video=0)) if i in ids}
                for t in ids:
                    state=np.array(df['observation.state'].iloc[t],dtype='f4')
                    obs=dict(video={c:a[t][None,None] for c,a in frames.items()},state={k:state[a:b][None,None] for k,a,b in [
                        ('left_arm',0,7),('right_arm',7,14),('left_gripper',14,15),('right_gripper',15,16)]},
                        language={'annotation.human.task_description':[[text if name=='phase450' else 'Remove the part from the chamber.']]})
                    with torch.inference_mode():out,_=model.get_action(obs)
                    a=out['right_arm'][0];truth=y[t:t+24]
                    errors.append([1000*np.linalg.norm(a[:,:3]-truth[:,6:9],axis=1).mean(),
                        np.rad2deg((Rotation.from_rotvec(a[:,3:]).inv()*Rotation.from_rotvec(truth[:,9:12])).magnitude()).mean(),
                        ((out['right_gripper'][0,:,0]<0)!=(truth[:,13]<0)).mean()])
            summary[str(stage)]=dict(zip(('mm','degrees','gripper_mismatch'),np.mean(errors,axis=0).tolist()))
        results[name]=summary
        del model;gc.collect();torch.cuda.empty_cache()
    (ROOT/'comparison.json').write_text(json.dumps(results,indent=2))
    (ck/'inputs.json').write_text(json.dumps({k:dict(task=v) for k,v in zip(('extract_approach','extract_capture','extract_lift'),TASKS)}))
    paths=sorted(list(ck.glob('*.safetensors'))+list(ck.glob('*.json')))
    with (ROOT/'phase-checksums.txt').open('w') as f:
        for p in paths:
            with p.open('rb') as h:f.write(hashlib.file_digest(h,'sha256').hexdigest()+'  '+p.name+'\n')
    (ROOT/'ready-for-sim.json').write_text(json.dumps(dict(steps=450,offline=results)))
    print(json.dumps(results),flush=True)

if __name__=='__main__':main()
