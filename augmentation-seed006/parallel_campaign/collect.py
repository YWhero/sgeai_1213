"""Bounded production sponge generation with the pinned official Mimic core."""
import json,os,runpy,sys,time,shutil,hashlib
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

BASE=Path(__file__).resolve().parent
PILOT=BASE.parent;WAVE=PILOT/'wave5'
sys.path.insert(0,str(PILOT/'wave4'))
from config4 import SEED,atomic
name=os.environ['HERO_LAYOUT'];validation=name=='holdout_g'
scene_name=name.split('_r2')[0]
target=8 if validation else (45 if name.endswith('_r2') else 30);maximum=20 if validation else (90 if name.endswith('_r2') else 60)
folder=BASE/'raw'/name;folder.mkdir(parents=True,exist_ok=True)
scene=json.loads((WAVE/scene_name/'scene_check.json').read_text());layout=scene['layout']
api=runpy.run_path(str(BASE/'sponge_rollout.py'),init_globals=dict(env=env,raw=raw,task=task,PICK_LIBRARY_ONLY=True))
pick=api['run_pick'];pick.__globals__['out']=folder
sys.path.insert(0,str(PILOT/'official-mimic'))
from adapter import GalbotMimicSource,matrices
samples=qmc.LatinHypercube(d=5,seed={'train_c':811,'train_d':812,'train_e':813,'train_f':814,'holdout_g':815,'train_c_r2':911,'train_d_r2':912,'train_e_r2':913,'train_f_r2':914}[name]).random(maximum)*2-1

def audit(path,expected):
    with h5py.File(path) as h:
        d=h['data/demo_0'];a=d['actions'][:];obs=d['obs']
        if a.shape!=(264,19) or len(obs)!=9 or not np.isfinite(a).all() or a[:,16:].any():return False
        if not np.allclose(a[:,:7],a[0,:7],atol=1e-6,rtol=0) or not np.all(a[:,14]==a[0,14]):return False
        if np.max(np.abs(obs['actions'][1:]-a[:-1]))>1e-4:return False
        wrist=obs['eef_pos'][-1,1];rot=Rotation.from_quat(obs['eef_quat'][-1,1])
        grip=rot.inv().apply(d['qa/sponge_xyz_after_step'][len(a)-2]-wrist)
        if np.linalg.norm(grip-expected)>.025:return False
        for key,data in obs.items():
            for i in range(0,len(a),32):
                x=data[i:i+32]
                if key.endswith('_rgb'):
                    if x.dtype!=np.uint8 or not np.all(np.ptp(x,axis=(1,2,3))>0):return False
                elif not np.isfinite(x).all():return False
        return True

def ingap(result):
    c=np.array(result['actual_sponge'])[:3,3];left,right=np.array(scene['tray_centers']);half=scene['tray_geometry'][2]
    return left[0]+half+.08<c[0]<right[0]-half-.08 and abs(c[1]-(left[1]+right[1])/2)+.08<half

with h5py.File(SEED/'demo.h5') as h,h5py.File(SEED/'augmentation.h5') as aug:
    g=h['data/demo_0'];source=GalbotMimicSource(g)
    def builder(g,reference,obs):
        v=api['array'];hand=matrices(np.r_[v(obs['eef_pos'])[0,1],v(obs['eef_quat'])[0,1]])
        return source.transform(reference,hand)
    pick.__globals__['official_builder']=builder
    targets=aug['skills/pick_sponge/reference_relative_target'][:,1].astype('f8')
    expected=Rotation.from_quat(g['obs/eef_quat'][6198,1]).inv().apply(g['pre_action_states/rigid_object/spongebody/root_pose'][6198,:3]-g['obs/eef_pos'][6198,1])
    for k,s in enumerate(samples):
        done=[json.loads(f.read_text()) for f in sorted(folder.glob('case_*.json'))]
        accepted=sum(d['accepted'] for d in done)
        if accepted>=target:break
        if not validation and len(done)>=20 and sum(d['accepted'] for d in done[-20:])<10:
            atomic(folder/'done.json',dict(reason='low yield; requires review',accepted=accepted,attempted=len(done),target=target));break
        path=folder/f'case_{k:03d}.json'
        if path.exists():continue
        while shutil.disk_usage(folder).free<18*2**30:
            atomic(folder/'progress.json',dict(phase='waiting for disk',accepted=accepted,target=target));time.sleep(30)
        item=dict(name=path.stem,dx=layout['sponge'][0]+.004*s[0],dy=layout['sponge'][1]+.004*s[1],yaw=layout['yaw']+3*s[2],dock_mm=(4*s[3:]).tolist(),
            offsets={'Chamber001_01':layout['chamber'],'Chamber002':layout['empty'],'Chamber002_01':layout['full']})
        row=dict(accepted=False,layout=name,split='validation' if validation else 'train',condition=item,seed_source='seed_006',
            validation_method='one physics run with synchronized capture and file audit',generator='official Isaac Lab Mimic core',
            isaaclab_commit='28a37cecdd433c22d9eabd6a5954add9f13a8951',source_range=[5935,6199],fps=50)
        atomic(folder/'progress.json',dict(case=k,phase='physics and capture',accepted=accepted,target=target))
        start=time.perf_counter();report=pick(g,targets,item,capture=True);clip=path.with_suffix('.h5')
        row['screen']=report;row['rollout_seconds']=time.perf_counter()-start
        row['accepted']=bool(report['passed'] and ingap(report) and audit(clip,expected))
        if row['accepted']:
            with h5py.File(clip,'r+') as dest:
                for key in ['layout','split','generator','isaaclab_commit','fps']:dest.attrs[key]=row[key]
                dest.attrs['skill']='pick_sponge';dest.attrs['joint_names']=json.dumps(list(raw.scene['robot'].data.joint_names))
                dest.attrs['source_range']=row['source_range'];dest.attrs['condition']=json.dumps(item)
            sha=hashlib.sha256()
            with clip.open('rb') as src:
                for block in iter(lambda:src.read(2**20),b''):sha.update(block)
            row['sha256']=sha.hexdigest();row['bytes']=clip.stat().st_size
        else:clip.unlink(missing_ok=True)
        atomic(path,row);print('PRODUCTION_SPONGE',name,k,row['accepted'],flush=True)
    if not (folder/'done.json').exists():
        rows=[json.loads(f.read_text()) for f in folder.glob('case_*.json')]
        n=sum(d['accepted'] for d in rows)
        atomic(folder/'done.json',dict(reason='target reached' if n>=target else 'attempt budget exhausted',accepted=n,attempted=len(rows),target=target))
