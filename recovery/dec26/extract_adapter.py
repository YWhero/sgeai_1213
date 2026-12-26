"""Learn right-arm commands around an extraction phase prior from accepted demonstrations."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

STRIDE=4

def features(rgb, joints, grip):
    # Average fixed camera cells, in RGB. Inputs are identical online and offline.
    image=np.asarray(rgb).reshape(224,224,3).astype('f4')/255
    cells=image.reshape(8,28,8,28,3).mean(axis=(1,3))
    return np.r_[cells.ravel(),np.asarray(joints).ravel(),float(grip)].astype('f4')

class ExtractionAdapter:
    def __init__(self,path):
        with np.load(path) as data:self.p={k:data[k] for k in data.files}

    def action(self,t,x):
        p=self.p
        k=min(t//STRIDE,len(p['feature_mean'])-1)
        norm=np.clip((x-p['feature_mean'][k])/p['scale'],-3.,3.)
        delta=np.clip(norm@p['weights'], -p['limit'],p['limit'])
        q=(Rotation.from_rotvec(delta[3:])*Rotation.from_quat(p['quat'][t])).as_quat()
        return np.r_[p['pos'][t]+delta[:3],q,p['grip'][t]]

def fit(episodes):
    actions=np.stack([e['act'] for e in episodes])
    x=np.stack([e['x'] for e in episodes])
    x_mean=x.mean(axis=0)
    dx=x-x_mean
    scale=np.maximum(dx.std(axis=(0,1)),.01)
    dx=np.clip(dx/scale,-3,3).reshape(-1,dx.shape[-1]).astype('f8')
    pos=actions[:,:,:3].mean(axis=0)
    q=actions[:,:,3:7]
    q=q*np.where(np.sum(q*q[:1],axis=-1,keepdims=True)<0,-1.,1.)
    average=q.mean(axis=0);average/=np.linalg.norm(average,axis=-1,keepdims=True)
    dy=[]
    for a in actions:
        rot=(Rotation.from_quat(a[::STRIDE,3:7])*Rotation.from_quat(average[::STRIDE]).inv()).as_rotvec()
        dy.append(np.column_stack((a[::STRIDE,:3]-pos[::STRIDE],rot)))
    dy=np.concatenate(dy)
    weights=np.linalg.solve(dx.T@dx+len(dx)*.25*np.eye(dx.shape[1]),dx.T@dy)
    return dict(feature_mean=x_mean,scale=scale,weights=weights,pos=pos,quat=average,
                grip=np.where(np.mean(actions[:,:,7]<0,axis=0)>.5,-1.,1.),
                limit=np.minimum(np.max(abs(dy),axis=0),[.04,.04,.04,.18,.18,.18]))

def main():
    import hashlib
    import tempfile
    import h5py
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import HfApi
    root=Path('/workspace/hero/training/extract-adapter');root.mkdir(exist_ok=True)
    repo='HYHero/ecm2027-seed13'
    rev='936e9f0908d7304b2e64fd1d8951ef76183d213a'
    catalog=[]
    for split in ('train','validation'):
        directory=f'augmentation/seed006/{split}/early_campaign/raw'
        groups={}
        for item in HfApi(token=False).list_repo_tree(repo,path_in_repo=directory,recursive=True,revision=rev,repo_type='dataset'):
            if not item.path.endswith('.h5'):continue
            layout=item.path.split('/')[-2].split('_r')[0]
            groups.setdefault(layout,[]).append(item)
        for layout,items in sorted(groups.items()):
            for item in sorted(items,key=lambda i:i.path)[:(2 if split=='train' else 3)]:
                catalog.append(dict(split=split,layout=layout,path=item.path,sha=item.lfs.sha256))
    assert not set(r['layout'] for r in catalog if r['split']=='train') & set(r['layout'] for r in catalog if r['split']=='validation')
    def stage(r):
        dest=root/(r['sha']+'.npz')
        if dest.exists():return
        for attempt in range(3):
            try:
                with tempfile.TemporaryFile(dir=root) as f:
                    import requests
                    url=f"https://huggingface.co/datasets/{repo}/resolve/{rev}/"+r['path']
                    with requests.get(url,stream=True,timeout=(20,90)) as resp:
                        resp.raise_for_status()
                        for block in resp.iter_content(2**20):f.write(block)
                    f.seek(0);assert hashlib.file_digest(f,'sha256').hexdigest()==r['sha'];f.seek(0)
                    with h5py.File(f) as h:
                        assert h.attrs['skill']=='extract_old_part'
                        d=h['data/demo_0'];o=d['obs'];a=d['actions'][:]
                        assert len(a)==1377 and np.all(a[:,16:]==0)
                        ids=[json.loads(h.attrs['joint_names']).index('right_arm_joint'+str(i)) for i in range(1,8)]
                        joints=o['joint_pos'][:][:,ids];jaw=o['gripper_pos'][:].reshape(len(a),2)[:,1]
                        x=np.stack([features(o['right_hand_camera_rgb'][i],joints[i],jaw[i]) for i in range(0,len(a),STRIDE)])
                        act=a[:,[*range(7,14),15]];assert np.all(np.isfinite(act)) and np.isfinite(x).all()
                        tmp=dest.with_suffix('.part.npz');np.savez_compressed(tmp,act=act,x=x);tmp.replace(dest)
                print('staged',r['split'],r['layout'],flush=True);return
            except Exception as exc:
                print('stage retry',r['path'],repr(exc),flush=True)
                if attempt==2:raise
    with ThreadPoolExecutor(3) as pool:list(pool.map(stage,catalog))
    episodes={}
    for split in ('train','validation'):
        episodes[split]=[]
        for r in catalog:
            if r['split']==split:
                with np.load(root/(r['sha']+'.npz')) as data:episodes[split].append(dict(act=data['act'],x=data['x']))
    weights=root/'phase_visual.npz'
    np.savez_compressed(root/'handoff_templates.npz',rgb=np.concatenate([e['x'][-6:,:192] for e in episodes['train']]))
    np.savez_compressed(weights,**fit(episodes['train']))
    model=ExtractionAdapter(weights);rows=[]
    for e in episodes['validation']:
        indices=np.arange(0,len(e['act']),STRIDE)
        y=np.stack([model.action(t,x) for t,x in zip(indices,e['x'])]);truth=e['act'][indices]
        rows.append(dict(xyz_mm=float(1000*np.mean(np.linalg.norm(y[:,:3]-truth[:,:3],axis=1))),
             prior_xyz_mm=float(1000*np.mean(np.linalg.norm(model.p['pos'][indices]-truth[:,:3],axis=1))),
             orientation_deg=float(np.rad2deg((Rotation.from_quat(y[:,3:7]).inv()*Rotation.from_quat(truth[:,3:7])).magnitude()).mean()),
             grip_mismatch=float(np.mean((y[:,7]<0)!=(truth[:,7]<0)))))
    report=dict(revision=rev,sources=catalog,validation=rows,training=len(episodes['train']),holdout=len(rows))
    (root/'audit.json').write_text(json.dumps(report,indent=2));print('HELDOUT',rows,flush=True)

if __name__=='__main__':main()
