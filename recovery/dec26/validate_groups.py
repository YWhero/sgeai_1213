"""Evaluate each frozen Galbot skill snapshot on action windows from held-out sources."""
import os,time,json,hashlib
from pathlib import Path
import av,numpy as np,pandas as pd
from scipy.spatial.transform import Rotation
import torch
from gr00t.policy.gr00t_policy import Gr00tPolicy
R=Path('/workspace/hero/training')
groups={'sponge':['pick_sponge','set_down_sponge'],'wipe':['wipe_floor','wipe_left_back_right','wipe_front']}
def video_frames(path,indices):
    with av.open(str(path)) as reader:
        return {i:frame.to_ndarray(format='rgb24') for i,frame in enumerate(reader.decode(video=0)) if i in indices}
def score(policy,task):
    root=R/'snapshots'/task
    train=json.loads((root/'train.json').read_text());val=json.loads((root/'validation.json').read_text())
    assert not ({r['sha256'] for r in train}&{r['sha256'] for r in val})
    text=json.loads((root/'validation/meta/tasks.jsonl').read_text())['task']
    samples={}
    for row in val:
        n=row['episode_index'];name=f'episode_{n:06d}'
        path=root/'validation';df=pd.read_parquet(path/'data/chunk-000'/(name+'.parquet'))
        indices=np.unique(np.linspace(0,len(df)-24,5).astype(int));assert indices[0]>=0
        cams={k:video_frames(path/'videos/chunk-000'/('observation.images.'+k)/(name+'.mp4'),set(indices)) for k in ('head','left_wrist','right_wrist')}
        target=np.stack(df.action)
        for t in indices:
            s=np.asarray(df['observation.state'].iloc[t],np.float32)
            obs={'video':{k:arr[t][None,None] for k,arr in cams.items()},'state':{k:s[a:b][None,None] for k,a,b in [('left_arm',0,7),('right_arm',7,14),('left_gripper',14,15),('right_gripper',15,16)]},'language':{'annotation.human.task_description':[[text]]}}
            with torch.inference_mode():pred,_=policy.get_action(obs)
            y=target[t:t+24];errors=[]
            for arm,off in [('left_arm',0),('right_arm',6)]:
                x=pred[arm][0];assert len(x)==24
                errors.extend([np.linalg.norm(x[:,:3]-y[:,off:off+3],axis=1).mean()*1000,
                 np.rad2deg((Rotation.from_rotvec(x[:,3:]).inv()*Rotation.from_rotvec(y[:,off+3:off+6])).magnitude()).mean()])
            errors.extend([((pred[k][0,:,0]<0)!=(y[:,i]<0)).mean() for k,i in [('left_gripper',12),('right_gripper',13)]])
            samples.setdefault(row['sha256'],[]).append(errors)
    assert len(samples)==5
    avg=np.mean([np.mean(x,axis=0) for x in samples.values()],axis=0)
    return dict(sources=len(samples),windows=sum(map(len,samples.values())),**dict(zip(('left_mm','left_deg','right_mm','right_deg','left_grip_mismatch','right_grip_mismatch'),avg.tolist())))
while not all((R/'runs'/(g+'-full')/'done.json').exists() for g in groups):time.sleep(30)
torch.manual_seed(42)
for g,tasks in groups.items():
    work=R/'runs'/(g+'-full'); ck=work/'checkpoint-2000'
    policy=Gr00tPolicy('new_embodiment',str(ck),device='cuda')
    results={k:score(policy,k) for k in tasks}
    (work/'heldout.json').write_text(json.dumps(results,indent=2))
    print(g,results,flush=True)
    del policy
    torch.cuda.empty_cache()
