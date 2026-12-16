"""Paired uninterrupted extraction/carry/place trials with unchanged quality gates."""
import json
import os
import runpy
import shutil
import sys
import time
from pathlib import Path
import h5py
import numpy as np
import torch

base=Path(__file__).resolve().parent
sys.path.insert(0,str(base));sys.path.insert(0,str(base.parent/'wave4'))
from config4 import SEED,atomic
from mimic_source import MimicSkillSource

layout_name=os.environ['HERO_LAYOUT']
scene=json.loads((base.parent/'wave5'/layout_name/'scene_check.json').read_text())
layout=scene['layout'];group=os.environ.get('HERO_REPAIR_GROUP','trials')
assert group in ('trials','validation','diagnostics','framefix','carryprobe')
out=base/group/layout_name;out.mkdir(parents=True,exist_ok=True)
context=dict(env=env,raw=raw,task=task)
api=runpy.run_path(str(base/'placement_probe.py'),init_globals={**context,'layout':layout,'scene_check':scene})
canonical_step=api['step']
lib=runpy.run_path(str(base/'extract_probe.py'),init_globals={**context,'study':'extract','STUDY_LIBRARY_ONLY':True})
evaluate=lib['evaluate'];scope=evaluate.__globals__;reset=api['reset']
phase=runpy.run_path(str(base/'phase_adjustment.py'))
focus=json.loads((base.parent/'wave3/extract/window.json').read_text())

def reset_extraction(g,_):
    reset.__globals__['first_dock']=lib['dock']
    reset(g,dict(dx=layout['sponge'][0],dy=layout['sponge'][1],yaw=layout['yaw'],
        offsets={'Chamber001_01':layout['chamber'],'Chamber002':layout['chamber'],'Chamber002_01':layout['full']}))

scope['reset']=reset_extraction
with h5py.File(SEED/'demo.h5') as h,h5py.File(SEED/'augmentation.h5') as aug:
    g=h['data/demo_0'];actions=g['actions'][lib['dock']:lib['end']]
    targets=aug['skills/extract_old_part/reference_relative_target'][:,1].astype('f8')
    extractor=MimicSkillSource(g,3680,5057,'rigid_object/Chamber002')
    tray_anchor=api['pose'](g['pre_action_states/rigid_object/Chamber002/root_pose'][5768])
    placer=MimicSkillSource(g,5318,5769,reference_pose=tray_anchor)
    variants=[('baseline','reference',False),('mimic_lift_retract','lift_retract',True),
              ('mimic_lift45_clearance3','lift_retract',True),('mimic_lift3_clearance3','lift3',True),
              ('mimic_transport_safe','lift3',True)]
    recipe={}
    if os.environ.get('HERO_REPAIR_RECIPE'):
        items=json.loads(Path(os.environ['HERO_REPAIR_RECIPE']).read_text())
        recipe={r['name']:r for r in items}
        variants=[(r['name'],r.get('variant','lift3'),True) for r in items]
    for method,variant,official in variants:
        options=recipe.get(method,{})
        report_path=out/(method+'.json')
        if report_path.exists():continue
        while shutil.disk_usage(out).free<14*2**30:time.sleep(30)
        rng_seed=options.get('rng_seed',17)
        np.random.seed(rng_seed);torch.manual_seed(rng_seed)
        trial=out/method;trial.mkdir(exist_ok=True)
        extract_file=trial/'extract.partial';place_file=trial/'place.partial'
        row=dict(layout=layout_name,method=method,accepted=False,extraction_accepted=False,
                 source='seed_006',split='validation' if layout_name.startswith('holdout') else 'development',reset_between_skills=False,
                 recipe=options,rng_seed=rng_seed,
                 validation_method='one physical execution with capture and full file audit',quality_thresholds_changed=False)
        started=time.perf_counter();state=None
        def keep(action):
            global state
            state=canonical_step(action)
            return state
        scope.update(step=keep,work=trial,phase=phase if official else None,focus=focus,
                     official_source=extractor if official else None,phase_scale=options.get('phase_scale',1.5 if method=='mimic_lift45_clearance3' else 1.))
        generate=api['generate']
        generate.__globals__.update(official_source=placer if official else None,smooth_handoff=official,
            placement_clearance_m=options.get('placement_clearance_m',.003 if method.endswith('clearance3') or method=='mimic_transport_safe' else 0.),
            slow_carry=options.get('slow_carry',method=='mimic_transport_safe'),release_body_frame=options.get('release_body_frame',method=='mimic_transport_safe'),
            carry_speed=options.get('carry_speed'),
            control_frame_compensation=options.get('control_frame_compensation',False),
            dock_target_pose=options.get('dock_target_pose'),dock_align_speed=options.get('dock_align_speed',.08),settled_endpoint=options.get('settled_endpoint',False))
        try:
            atomic(out/'progress.json',dict(method=method,phase='extraction'))
            with h5py.File(extract_file,'w') as cap:
                scope['capture_file']=cap
                row['extraction']=evaluate(g,actions,targets,(variant,options.get('forward_m',0.),options.get('left_m',0.),True))
                cap.attrs['validation']=json.dumps(row['extraction'])
                cap.attrs['skill']='extract_old_part';cap.attrs['group']=layout_name+'/'+method
            scope['capture_file']=None
            row['extraction_seconds']=time.perf_counter()-started
            if row['extraction']['better_base_than_seed']:
                row['extraction_accepted']=bool(api['audit_file'](extract_file))
                if row['extraction_accepted']:extract_file.replace(trial/'extract.h5')
                with np.load(trial/(variant+'.npz')) as trace:action=trace['actions'][-1].copy()
                if options.get('stow_retract_m'):
                    origin=action.copy();start_root=api['body']('robot').copy()
                    arr=api['array'];w0=api['pose'](np.r_[arr(state['eef_pos'])[0,1],arr(state['eef_quat'])[0,1]])
                    relative0=np.linalg.solve(w0,api['pose'](api['body']('Chamber002')))
                    slips=[]
                    for i in range(100):
                        u=(i+1)/100.;u=u*u*(3-2*u)
                        command=origin.copy();command[7]=origin[7]-float(options['stow_retract_m'])*u
                        command[8]=origin[8]+float(options.get('stow_inward_m',0.))*u
                        command[9]=origin[9]+float(options.get('stow_lift_m',0.))*u
                        command[16:]=0
                        state=keep(command)
                        w=api['pose'](np.r_[arr(state['eef_pos'])[0,1],arr(state['eef_quat'])[0,1]])
                        relative=np.linalg.solve(w,api['pose'](api['body']('Chamber002')))
                        slips.append(1000*float(np.linalg.norm(np.linalg.solve(relative0,relative)[:3,3])))
                    action=command.copy()
                    row['stow']=dict(retract_m=options['stow_retract_m'],max_slip_mm=max(slips),
                                     base_drift_mm=1000*float(np.linalg.norm(api['body']('robot')[:2]-start_root[:2])))
                    if row['stow']['max_slip_mm']>10 or row['stow']['base_drift_mm']>30:
                        raise RuntimeError('stow did not preserve grasp and stationary base')
                arr=api['array'];wrist=api['pose'](np.r_[arr(state['eef_pos'])[0,1],arr(state['eef_quat'])[0,1]])
                grip=np.linalg.solve(wrist,api['pose'](api['body']('Chamber002')))
                robot=raw.scene['robot'];body_index=list(robot.data.body_names).index('right_arm_link7')
                from robofinals.utils.isaac_data_compat import sim_quat_raw_to_xyzw_np
                link=api['pose'](np.r_[arr(robot.data.body_pos_w)[0,body_index],sim_quat_raw_to_xyzw_np(arr(robot.data.body_quat_w)[0,body_index])])
                control_to_observed=np.linalg.solve(link,wrist)
                expected_frame=np.diag([1.,-1.,-1.,1.])
                np.testing.assert_allclose(control_to_observed,expected_frame,atol=1e-4)
                row['control_to_observed']=control_to_observed.tolist()
                if options.get('stationary_carry_steps'):
                    atomic(out/'progress.json',dict(method=method,phase='stationary grasp diagnostic'))
                    hold_action=action.copy();hold_action[16:]=0
                    samples=[];max_slip=0.;max_angle=0.
                    for i in range(int(options['stationary_carry_steps'])):
                        held_state=canonical_step(hold_action)
                        held_wrist=api['pose'](np.r_[arr(held_state['eef_pos'])[0,1],arr(held_state['eef_quat'])[0,1]])
                        rel=np.linalg.solve(held_wrist,api['pose'](api['body']('Chamber002')))
                        delta=np.linalg.solve(grip,rel)
                        slip=float(np.linalg.norm(delta[:3,3])*1000)
                        angle=float(np.rad2deg(api['R'].from_matrix(delta[:3,:3]).magnitude()))
                        max_slip=max(max_slip,slip);max_angle=max(max_angle,angle)
                        samples.append(np.r_[i*.02,slip,angle,api['body']('robot'),api['body']('Chamber002')])
                    np.savez_compressed(trial/'stationary_trace.npz',trace=np.asarray(samples),columns='time,slip_mm,twist_deg,robot7,part7')
                    row['trial_type']='stationary diagnostic; not a training demonstration'
                    row['stationary']=dict(seconds=options['stationary_carry_steps']*.02,max_slip_mm=max_slip,max_angle_deg=max_angle,
                        final_slip_mm=slip,final_angle_deg=angle,held=max_slip<10 and max_angle<15)
                    row['seconds']=time.perf_counter()-started
                    atomic(report_path,row)
                    continue
                atomic(out/'progress.json',dict(method=method,phase='carry and placement'))
                started_place=time.perf_counter()
                carry_trace=[]; detailed_trace=[]
                def trace_step(action):
                    before_root=api['body']('robot').copy()
                    result=canonical_step(action)
                    carry_trace.append(np.r_[action,api['body']('robot'),api['body']('Chamber002')])
                    detailed_trace.append(np.r_[action,before_root,api['body']('robot'),api['body']('Chamber002'),
                        arr(result['eef_pos'])[0,1],arr(result['eef_quat'])[0,1],
                        arr(result['joint_pos'])[0].reshape(-1),arr(result['joint_vel'])[0].reshape(-1)])
                    return result
                generate.__globals__['step']=trace_step
                with h5py.File(place_file,'w') as cap:
                    row['placement']=generate(g,'place_old_part',options.get('placement_case',2),cap,carry=dict(action=action,grip=grip,control_to_observed=control_to_observed))
                    cap.attrs['validation']=json.dumps(row['placement'])
                    cap.attrs['skill']='place_old_part';cap.attrs['group']=layout_name+'/'+method
                np.savez_compressed(trial/'placement_trace.npz',trace=np.asarray(carry_trace),columns='action19,robot_pose7,part_pose7')
                np.savez_compressed(trial/'detailed_trace.npz',trace=np.asarray(detailed_trace),columns='action19,pre_root7,post_root7,part7,right_eef7,joint_pos77,joint_vel77')
                row['placement_seconds']=time.perf_counter()-started_place
                row['accepted']=bool(row['extraction_accepted'] and row['placement']['passed'] and api['audit_file'](place_file))
                if row['accepted']:place_file.replace(trial/'place.h5')
            row['seconds']=time.perf_counter()-started
        finally:
            scope['capture_file']=None
            extract_file.unlink(missing_ok=True);place_file.unlink(missing_ok=True)
        atomic(report_path,row)
        print('LINKED_REPAIR',layout_name,method,json.dumps(row),flush=True)
    atomic(out/'done.json',dict(complete=True))
