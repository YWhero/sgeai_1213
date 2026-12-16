"""Independent extraction production; official Mimic targets and physical capture."""
import hashlib,json,os,runpy,sys,time,shutil
from pathlib import Path
import h5py,numpy as np
from scipy.stats import qmc

B=Path(__file__).resolve().parent;P=B.parent;L=P/'linked-improvement'
sys.path[:0]=[str(P/'wave4'),str(L)]
from config4 import SEED,atomic
from mimic_source import MimicSkillSource
name=os.environ['HERO_LAYOUT'];tag=os.environ.get('HERO_OUT_TAG','')
assert not tag or tag.replace('_','').isalnum()
folder=B/'raw'/(name+tag);folder.mkdir(parents=True,exist_ok=True)
scene=json.loads((P/'wave5'/name/'scene_check.json').read_text());layout=scene['layout']
ctx=dict(env=env,raw=raw,task=task)
api=runpy.run_path(str(L/'placement_probe.py'),init_globals={**ctx,'layout':layout,'scene_check':scene})
lib=runpy.run_path(str(L/'extract_probe.py'),init_globals={**ctx,'study':'extract','STUDY_LIBRARY_ONLY':True})
evaluate=lib['evaluate'];scope=evaluate.__globals__;reset=api['reset']
phase=runpy.run_path(str(L/'phase_adjustment.py'))
focus=json.loads((P/'wave3/extract/window.json').read_text())
def reset_scene(g,_):
    reset.__globals__['first_dock']=lib['dock']
    reset(g,dict(dx=layout['sponge'][0],dy=layout['sponge'][1],yaw=layout['yaw'],offsets={
        'Chamber001_01':layout['chamber'],'Chamber002':layout['chamber'],'Chamber002_01':layout['full']}))
scope.update(reset=reset_scene,step=api['step'],phase=phase,focus=focus,phase_scale=1.)
plan=json.loads(Path(os.environ['HERO_CASE_PLAN']).read_text()) if os.environ.get('HERO_CASE_PLAN') else None
samples=([r['variant'][:2] for r in plan] if plan else qmc.LatinHypercube(2,seed={'train_c':1201,'train_d':1202,'train_e':1203,'train_f':1204,'holdout_g':1205,'train_h':1206}[name]).random(20)*.006-.003)
split='validation' if name.startswith('holdout') else 'train'
target=int(os.environ.get('HERO_TARGET',8 if split=='validation' else 10))
with h5py.File(SEED/'demo.h5') as h,h5py.File(SEED/'augmentation.h5') as aug:
    g=h['data/demo_0'];actions=g['actions'][lib['dock']:lib['end']]
    targets=aug['skills/extract_old_part/reference_relative_target'][:,1].astype('f8')
    scope['official_source']=MimicSkillSource(g,3680,5057,'rigid_object/Chamber002')
    for k,(forward,left) in enumerate(samples):
        if plan:k=int(plan[k]['case'])
        rows=[json.loads(p.read_text()) for p in sorted(folder.glob('case_*.json'))]
        if sum(r['accepted'] for r in rows)>=target:break
        if len(rows)>=8 and sum(r['accepted'] for r in rows[-8:])<4:break
        out=folder/f'case_{k:03d}.json'
        if out.exists():continue
        while shutil.disk_usage(B).free<18*2**30:time.sleep(30)
        trial=folder/f'trace_{k:03d}';trial.mkdir(exist_ok=True);scope['work']=trial
        tmp=out.with_suffix('.partial');started=time.monotonic()
        row=dict(accepted=False,skill='extract_old_part',split=split,layout=name,seed_source='seed_006',
                 fps=50,source_range=[3680,5057],generator='official Isaac Lab Mimic',
                 condition=dict(scene=layout,forward_m=float(forward),left_m=float(left)))
        try:
            with h5py.File(tmp,'w') as cap:
                scope['capture_file']=cap
                report=evaluate(g,actions,targets,('lift3',float(forward),float(left),True))
                row['screen']=report
                for key in ('skill','split','layout','fps','generator','source_range'):cap.attrs[key]=row[key]
                cap.attrs['condition']=json.dumps(row['condition']);cap.attrs['validation']=json.dumps(report)
                cap.attrs['joint_names']=json.dumps(list(raw.scene['robot'].data.joint_names))
            row['accepted']=bool(report['better_base_than_seed'] and api['audit_file'](tmp))
            if row['accepted']:
                dest=out.with_suffix('.h5');tmp.replace(dest)
                with dest.open('rb') as f:row['sha256']=hashlib.file_digest(f,'sha256').hexdigest()
                row['bytes']=dest.stat().st_size
        finally:
            scope['capture_file']=None;tmp.unlink(missing_ok=True)
        row['seconds']=time.monotonic()-started;atomic(out,row)
        print('EXTRACTION',name,k,row['accepted'],flush=True)
rows=[json.loads(p.read_text()) for p in folder.glob('case_*.json')]
atomic(folder/'done.json',dict(accepted=sum(r['accepted'] for r in rows),attempted=len(rows),target=target))
