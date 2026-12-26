"""Extraction-only GR00T pilot with separate approach, capture and lift examples."""
import ast
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
import h5py
import numpy as np
import pandas as pd
import requests
from scipy.spatial.transform import Rotation
from huggingface_hub import snapshot_download

T=Path('/workspace/hero/training')
ROOT=T/'parts-phase'
TASKS=('Approach the old part handle with the right gripper.',
       'Align with the old part handle and close the right gripper.',
       'Lift the old part while keeping the right gripper closed.')

class Slice:
    def __init__(self,source,start,end):
        self.source=source;self.start=start;self.end=end
        self.shape=(end-start,*source.shape[1:])
    def __iter__(self):
        for t in range(self.start,self.end):yield self.source[t]

def prepare():
    script=Path('/workspace/hero/team/augmentation-seed006/diverse_campaign/prepare_groot.py')
    tree=ast.parse(script.read_text());tree.body=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef))]
    cameras=dict(head='first_person_camera_rgb',left_wrist='left_hand_camera_rgb',right_wrist='right_hand_camera_rgb')
    util={'CAMERAS':cameras};exec(compile(tree,str(script),'exec'),util)
    audit=json.loads((T/'extract-adapter/audit.json').read_text())
    # A small intervention pilot uses one independent train source per available layout.
    seen=set();samples=[]
    for r in audit['sources']:
        if r['split']=='train' and r['layout'] in seen:continue
        seen.add(r['layout']);samples.append(r)
    assert set(r['sha'] for r in samples if r['split']=='train').isdisjoint(r['sha'] for r in samples if r['split']=='validation')
    for r in samples:
        done=ROOT/(r['sha']+'.json')
        if done.exists():continue
        url='https://huggingface.co/datasets/HYHero/ecm2027-seed13/resolve/'+audit['revision']+'/'+r['path']
        with tempfile.TemporaryFile(dir=ROOT) as tmp:
            for attempt in range(3):
                try:
                    tmp.seek(0);tmp.truncate()
                    with requests.get(url,stream=True,timeout=(20,90)) as resp:
                        resp.raise_for_status()
                        for b in resp.iter_content(2**20):tmp.write(b)
                    tmp.seek(0);assert hashlib.file_digest(tmp,'sha256').hexdigest()==r['sha'];break
                except Exception:
                    if attempt==2:raise
            tmp.seek(0)
            with h5py.File(tmp) as h:
                g=h['data/demo_0'];o=g['obs'];a=g['actions'][:]
                close=np.flatnonzero(np.diff((a[:,15]<0).astype(int))==1)+1
                assert len(close)==1 and (a[close[0]:,15]<0).all()
                lo,hi=int(close[0])-140,int(close[0])+60
                names=json.loads(h.attrs['joint_names']);state_names=[f'{s}_arm_joint{i}' for s in ('left','right') for i in range(1,8)]
                state=np.c_[o['joint_pos'][:][:,[names.index(n) for n in state_names]],o['gripper_pos'][:].reshape(len(a),2)]
                y=np.c_[a[:,:3],Rotation.from_quat(a[:,3:7]).as_rotvec(),a[:,7:10],Rotation.from_quat(a[:,10:14]).as_rotvec(),a[:,14:16]].astype('f4')
                group=[s for s in samples if s['split']==r['split']]
                idx=group.index(r);records=[]
                for phase,(start,end) in enumerate(((0,lo),(lo,hi),(hi,len(a)))):
                    dest=ROOT/r['split']/str(phase);key=f'episode_{idx:06d}';length=end-start
                    shapes={k:util['encode'](Slice(o[field],start,end),dest/'videos/chunk-000'/('observation.images.'+k)/(key+'.mp4')) for k,field in cameras.items()}
                    file=dest/'data/chunk-000'/(key+'.parquet');file.parent.mkdir(parents=True,exist_ok=True)
                    frame=np.arange(length,dtype='i8')
                    pd.DataFrame({'observation.state':list(state[start:end].astype('f4')),'action':list(y[start:end]),'timestamp':frame.astype('f4')/50,
                        'frame_index':frame,'episode_index':np.int64(idx),'index':frame,'task_index':np.int64(0),'annotation.human.task_description':np.int64(0)}).to_parquet(file,index=False)
                    records.append(dict(episode_index=idx,frames=length,sha256=r['sha'],layout=r['layout'],start=start,stop=end,camera_shapes=shapes,state_names=state_names+['left_gripper','right_gripper']))
        done.write_text(json.dumps(records));print('converted',r['split'],r['layout'],flush=True)
    for split in ('train','validation'):
        for phase,task in enumerate(TASKS):
            dest=ROOT/split/str(phase);rows=[json.loads((ROOT/(r['sha']+'.json')).read_text())[phase] for r in samples if r['split']==split]
            cursor=0
            for row in rows:
                path=dest/'data/chunk-000'/('episode_%06d.parquet'%row['episode_index'])
                df=pd.read_parquet(path);df['index']=np.arange(cursor,cursor+len(df),dtype='i8');df.to_parquet(path,index=False);cursor+=len(df)
            util['TASK']=task;util['metadata'](dest,rows)
            (dest/'manifest.json').write_text(json.dumps(rows))
    (ROOT/'ready.json').write_text(json.dumps(dict(revision=audit['revision'],sources=samples,tasks=TASKS)))

def train():
    from gr00t.experiment.trainer import Gr00tTrainer
    out=ROOT/'pilot450'
    if (out/'checkpoint-450/model.safetensors.index.json').exists():return
    source=ROOT/'source'
    repo='HYHero/sgeai-1213-gr00t-n17-parts-v4'
    rev='fb71752460979bfba9f2938b67ea2e5b65c5ecef'
    snapshot_download(repo,revision=rev,local_dir=source,allow_patterns=['latest/*.json','latest/*.safetensors'],token=False,max_workers=3)
    base=source/'latest'
    step=json.loads((base/'validation.json').read_text())['step']
    (ROOT/'source_revision.json').write_text(json.dumps(dict(repo=repo,revision=rev,step=step)))
    if step!=99000:raise RuntimeError(f'Expected Parts 99k, got {step}')
    for name in ('processor_config.json','config.json'):
        p=base/name
        original=requests.get(f'https://huggingface.co/{repo}/resolve/{rev}/latest/{name}',timeout=30)
        original.raise_for_status()
        p.write_text(original.text.replace('nvidia/Cosmos-Reason2-2B',str(T/'models/nvidia/Cosmos-Reason2-2B')))
    if shutil.disk_usage(ROOT).free<12*2**30:raise RuntimeError('Insufficient space for the pilot checkpoint')
    original=Gr00tTrainer.save_model
    def save(self,output_dir=None,*args,**kw):
        if output_dir is None and (out/'checkpoint-450/model.safetensors.index.json').exists():return
        return original(self,output_dir,*args,**kw)
    Gr00tTrainer.save_model=save
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    sys.argv=[str(T/'launch24.py'),'--base-model-path',str(base),'--dataset-path',os.pathsep.join(str(ROOT/'train'/str(i)) for i in range(3)),
        '--embodiment-tag','new_embodiment','--modality-config-path',str(T/'galbot24.py'),'--output-dir',str(out),'--num-gpus','1',
        '--global-batch-size','2','--gradient-accumulation-steps','2','--max-steps','450','--save-steps','450','--save-total-limit','1',
        '--save-only-model','--learning-rate','0.00001','--warmup-ratio','0.03','--dataloader-num-workers','2','--shard-size','256',
        '--num-shards-per-epoch','100','--episode-sampling-rate','1.0','--no-use-wandb']
    os.chdir(T/'Isaac-GR00T');runpy.run_path(str(T/'launch24.py'),run_name='__main__')

if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    if not (ROOT/'ready.json').exists():prepare()
    train()
