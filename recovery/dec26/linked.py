"""Diagnostic closed-loop skill tests. Replay provides the prefix and non-policy transitions."""
import ast,csv,hashlib,json,os,re,sys,time
from pathlib import Path
import h5py, numpy as np, torch
from scipy.spatial.transform import Rotation
from gr00t.policy.gr00t_policy import Gr00tPolicy
ROOT=Path('/workspace/hero')
SEED=ROOT/'training/seed'
MODE=sys.argv[1]
if 'ECM_POLICY_SEED' in os.environ:
    torch.manual_seed(int(os.environ['ECM_POLICY_SEED']))
MODEL=sys.argv[2] if len(sys.argv)>2 else 'lid146k'
slot='best_validation' if MODEL in ('lid146k','linked') else 'latest'
source=ROOT/'training/models'/('lid146k' if MODEL=='linked' else MODEL)/slot
skills=json.loads((SEED/'skills.json').read_text())['skills']
segments=list(csv.DictReader((SEED/'segments.csv').open()))
names=json.loads((SEED/'scene.json').read_text())['robot_joint_names']
assert len(names)==77
joint_ids={side:[names.index(f'{side}_arm_joint{i}') for i in range(1,8)] for side in ['left','right']}
cam={'head':'first_person_camera_rgb','left_wrist':'left_hand_camera_rgb','right_wrist':'right_hand_camera_rgb'}
inputs=json.loads((source/'inputs.json').read_text())
model_sources={k:source for k in inputs}
if MODEL=='linked':
    parts=ROOT/'training/models/parts99k/latest'
    d=json.loads((parts/'inputs.json').read_text());inputs.update(d);model_sources.update({k:parts for k in d})
current=None
model=None
def view(source):
    dest=ROOT/'training/views'/source.parent.name
    dest.mkdir(exist_ok=True,parents=True)
    for p in source.iterdir():
        q=dest/p.name
        if p.name in ('config.json','processor_config.json'):
            s=p.read_text().replace('nvidia/Cosmos-Reason2-2B',str(ROOT/'training/models/nvidia/Cosmos-Reason2-2B'))
            q.write_text(s)
        elif not q.exists():q.symlink_to(p)
    return dest
def pred(obs,skill):
    global model,current
    s=model_sources[skill]
    if current!=s:
        if model is not None:
            import gc
            model=None;gc.collect();torch.cuda.empty_cache()
        model=Gr00tPolicy('new_embodiment',str(view(s)),device='cuda');current=s
    state={}
    for side,j in joint_ids.items():
        state[side+'_arm']=np.asarray(obs['joint_pos'],np.float32).reshape(-1)[j][None,None]
    for i,k in enumerate(('left_gripper','right_gripper')):
        state[k]=np.asarray(obs['gripper_pos'],np.float32).reshape(-1)[i:i+1][None,None]
    with torch.inference_mode():
        a,_=model.get_action({'video':{k:np.ascontiguousarray(obs[v]).reshape((1,1)+np.asarray(obs[v]).shape[-3:]) for k,v in cam.items()},
          'state':state,'language':{'annotation.human.task_description':[[inputs[skill].get('task') or inputs[skill]['instruction']]]}})
    arms=[]
    for side in ('left','right'):
        x=a[side+'_arm'][0];arms.extend((x[:,:3],Rotation.from_rotvec(x[:,3:]).as_quat()))
    a19=np.concatenate(arms+[a[k][0] for k in ('left_gripper','right_gripper')]+[np.zeros((24,3))],axis=1).astype('f4')
    assert a19.shape==(24,19) and np.isfinite(a19).all()
    return a19
def which(t):
    for sk in skills:
        if sk['name'] in inputs and any(a<=t<b for a,b in sk['ranges']):return sk['name']
    return None
with h5py.File(SEED/'demo.h5') as h:
    d=h['data/demo_0']
    if MODE=='probe':
        for sk in skills:
            if sk['name'] not in inputs:continue
            idx=sk['start']; obs={k:d['obs'][k][idx] for k in [*cam.values(),'joint_pos','gripper_pos']}
            a=pred(obs,sk['name'])
            print(json.dumps(dict(model=MODEL,skill=sk['name'],shape=list(a.shape),base_max=float(abs(a[:,16:]).max()),gpu=torch.cuda.get_device_name())),flush=True)
        sys.exit(0)
    replay=d['actions'][:]
    if MODE=='dock-control':
        from carry import Transport, handoff, blend_place, Placement
        placement=Placement() if os.environ.get('ECM_PLACE_SERVO')=='1' else None
        old_lift=next(int(s['stop'])-1 for s in segments if s['name']=='old_part_extract')
        hand_reference=d['obs/eef_pos'][:]
        quat_reference=d['obs/eef_quat'][:]
        yaw_reference=Rotation.from_quat(d['diagnostics/base_pose'][:,3:]).as_euler('xyz')[:,2]
        localization=None
        staging_localizer=None
        aligned=os.environ.get('ECM_ALIGNED_DOCK')=='1'
        loaded_brake=os.environ.get('ECM_LOAD_BRAKE')=='1'
        downstream=os.environ.get('ECM_POST_TRAY')=='1'
        sponge_start=next(int(s['start']) for s in segments if s['name']=='sponge_pick')
        tray_end=next(int(s['stop'])-1 for s in segments if s['name']=='old_part_place_in_tray')
        pick_end=next(int(s['stop'])-1 for s in segments if s['name']=='sponge_pick')
        floor_start=next(int(s['start']) for s in segments if s['name']=='wipe_floor')
        floor_stop=next(int(s['stop']) for s in segments if s['name']=='wipe_floor')
        setdown=next(int(s['start']) for s in segments if s['name']=='set_sponge_down')
        grasp_retarget=downstream and os.environ.get('ECM_GRASP_RETARGET')=='1'
        if grasp_retarget:
            if os.environ.get('ECM_SPONGE_RGB')!='1':raise ValueError('grasp retarget requires the camera pickup')
            from wipe_control import HeldSponge,wrist_pose
            sponge_reference=d['pre_action_states/rigid_object/spongebody/root_pose'][:]
        compliant_walls=downstream and os.environ.get('ECM_WALL_APPROACH')=='1'
        if compliant_walls:
            from wipe_control import WallApproach,FACES
            wall_center=d['pre_action_states/rigid_object/Chamber002/root_pose'][50,:3]
            sponge_reference=d['pre_action_states/rigid_object/spongebody/root_pose'][:]
        reference_jaw=float(d['obs/gripper_pos'][pick_end,1])
        replacement_end=next(int(s['stop'])-1 for s in segments if s['name']=='replacement_pick')
        replacement_jaw=float(d['obs/gripper_pos'][replacement_end,1])
        wipe_anchors={}
        if downstream and os.environ.get('ECM_WIPE_STROKE')=='1':
            from wipe_control import anchors,stroke
            wipe_anchors=anchors(segments,d['diagnostics/face_contact_time_s'])
        if downstream and os.environ.get('ECM_SPONGE_RGB')=='1':
            from sponge_target import SpongeViews,wrist_center,wrist_align
            sponge_views=SpongeViews(json.loads((SEED/'sponge-camera.json').read_text()))
            wrist_goal=wrist_center(d['obs/right_hand_camera_rgb'][sponge_start+80])
            wrist_shift=np.zeros(2)
        if aligned or loaded_brake or downstream:
            from recovery_control import physical_dock, align_arm_targets
            from base_pose import load_localization
            align_loc=load_localization(ROOT)
            base_ref=np.column_stack((d['diagnostics/base_pose'][:,:2],yaw_reference))
        if os.environ.get('ECM_STAGE_PHYSICAL')=='1':
            from base_pose import load_localization,stage_approach
            staging_localizer=load_localization(ROOT)
            staging_goals=np.column_stack((d['diagnostics/base_pose'][:,:2],yaw_reference))
        if os.environ.get('ECM_BASE_FK')=='1':
            from base_pose import load_localization,drive_step,park
            localization=load_localization(ROOT)
            waypoints=np.column_stack((d['diagnostics/base_pose'][:,:2],yaw_reference))
            last_drive=np.zeros(3)
        closed_reference=float(d['obs/gripper_pos'][old_lift,1])
        from docking import dock, finish_arm_transition
        targets={}
        arm_gates={}
        for index,seg in enumerate(segments):
            if seg['mode']=='MANIP' and index+1<len(segments) and segments[index+1]['mode']=='BASE':
                end=int(seg['stop'])-1
                ids=joint_ids['left']+joint_ids['right']
                arm_gates[end]=(ids,d['obs/joint_pos'][end][ids])
            if seg['mode']=='SETTLE':
                end=int(seg['stop'])-1
                targets[end]=(d['obs/eef_pos'][end],Rotation.from_quat(d['diagnostics/base_pose'][end,3:]).as_euler('xyz')[2])
sys.path[:0]=[str(ROOT/'repo'),str(ROOT/'repo/examples/policy_docker')]
from example_policy import decode
from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.grpc_policy import PolicyClient
import grpc
ch=grpc.insecure_channel(os.environ.get('ECM_ENDPOINT','127.0.0.1:50000'),options=[('grpc.max_receive_message_length',64<<20)])
grpc.channel_ready_future(ch).result(timeout=300)
cli=PolicyClient(ch);trans=cli.get_observation(pb.Empty(),timeout=600)
last=None; queue=[]; prev=None
drift_count=0
intervened=False
for t,row in enumerate(replay):
    if os.environ.get('ECM_DEBUG_POST')=='1':
        if not os.environ['ECM_RUN_TAG'].startswith('dock-debug-post-'):raise ValueError('isolated debug run required')
        first=int(os.environ.get('ECM_DEBUG_START',str(tray_end+1)))
        if t<first:continue
        if t==first:prev=replay[first-1].copy()
        if t==int(os.environ.get('ECM_DEBUG_END','6973')):break
    if any(trans.terminated) or any(trans.truncated):break
    skill=which(t) if MODE not in ('control','dock-control') else None
    seg=next(s for s in segments if int(s['start'])<=t<int(s['stop']))
    if MODE=='dock-control' and os.environ.get('ECM_PARTS_PHASE')=='1' and seg['name']=='old_part_extract':
        step=t-int(seg['start'])
        phase='approach' if step<895 else ('capture' if step<1095 else 'lift')
        skill='extract_'+phase
    parts_phases=('old_part_extract',) if os.environ.get('ECM_ISOLATE_EXTRACT')=='1' else ('old_part_extract','old_part_place_in_tray')
    if MODE=='dock-control' and os.environ.get('ECM_LEARNED_PARTS')=='1' and seg['name'] in parts_phases:
        skill=which(t)
        if skill is None:raise ValueError('missing learned manipulation skill for '+seg['name'])
    active=seg['active_arm']
    key=(skill,seg['id'])
    if key!=last:
        queue=[]
        controller=skill or 'reference'
        if MODE=='dock-control' and seg['name']=='old_part_extract' and os.environ.get('ECM_EXTRACT_ADAPTER')=='1':
            controller='phase_visual'
        print(json.dumps(dict(step=t,phase=seg['name'],source=controller)),flush=True)
        if MODE=='dock-control' and downstream:
            with (Path(os.environ['ECM_EXPERIMENT_DIR'])/'phase-events.jsonl').open('a') as marks:
                marks.write(json.dumps(dict(frame=t,phase=seg['name'],clock=time.monotonic()))+'\n')
    if skill:
        if not queue:queue=list(pred(decode(trans.observations[0]),skill)[:8])
        cmd=queue.pop(0).copy()
        for side,p,g in [('left',0,14),('right',7,15)]:
            if active not in (side,'both') and prev is not None:cmd[p:p+7]=prev[p:p+7];cmd[g]=prev[g]
    else:cmd=row.copy()
    if MODE=='dock-control' and aligned and t<old_lift+1:
        if seg['mode']=='MANIP' and skill is None and seg['name']!='preposition_arms':
            cmd=align_arm_targets(cmd,align_loc.read(trans.observations[0]),base_ref[t],active)
        if prev is not None:
            for side,i,g in [('left',0,14),('right',7,15)]:
                if seg['mode']!='MANIP' or active not in (side,'both'):
                    cmd[i:i+7]=prev[i:i+7];cmd[g]=prev[g]
    if MODE=='dock-control' and os.environ.get('ECM_EXTRACT_ADAPTER')=='1' and seg['name']=='old_part_extract':
        from extract_adapter import ExtractionAdapter,features
        if key!=last:adapter=ExtractionAdapter(ROOT/'training/extract-adapter/phase_visual.npz')
        observed=decode(trans.observations[0])
        x=features(observed[cam['right_wrist']],np.asarray(observed['joint_pos']).ravel()[joint_ids['right']],np.asarray(observed['gripper_pos']).ravel()[1])
        learned=adapter.action(t-int(seg['start']),x)
        cmd[7:14]=learned[:7];cmd[15]=learned[7]
    if MODE=='dock-control' and seg['name']=='carry_old_part_to_tray':
        trans=transport.move(cli,pb,trans,cmd,hand_reference[t],yaw_reference[t],t,localization,waypoints[t] if localization is not None else None)
        last=key;prev=transport.hold.copy()
        continue
    if MODE=='dock-control' and localization is not None and seg['mode']=='BASE':
        if key!=last:last_drive=np.zeros(3)
        last_drive=drive_step(trans.observations[0],localization,waypoints[t],cmd[16:],last_drive)
        if prev is not None:cmd[:16]=prev[:16]
        cmd[16:]=last_drive
    if MODE=='dock-control' and seg['name']=='old_part_place_in_tray':
        if loaded_brake:
            cmd=align_arm_targets(cmd,align_loc.read(trans.observations[0]),base_ref[t],active)
        cmd=blend_place(transport.hold,cmd,t-int(seg['start']))
        if placement is not None:
            if cmd[15]>0 and not placement.released:
                trans=placement.release(cli,pb,trans,cmd,hand_reference[t,1],yaw_reference[t])
            cmd=placement.correct(trans,cmd,yaw_reference[t],hand_reference[t-1,1])
    proposal=cmd.copy();teacher=0
    if MODE=='dock-control' and downstream and os.environ.get('ECM_SPONGE_RGB')=='1' and tray_end-170<t<sponge_start and t%6==0:
        sponge_views.add(decode(trans.observations[0])[cam['head']],align_loc.read(trans.observations[0]))
    if MODE=='dock-control' and downstream and t>tray_end:
        if seg['name']=='carry_replacement_to_chamber':
            actual_jaw=float(np.frombuffer(trans.observations[0].gripper_pos,'<f4')[1])
            if abs(actual_jaw-replacement_jaw)>.065:
                raise RuntimeError(f'replacement grasp lost during transport: jaw={actual_jaw:.3f}')
        if seg['mode']!='MANIP':
            cmd[:16]=prev[:16]
        elif seg['name']=='sponge_pick' and os.environ.get('ECM_SPONGE_RGB')=='1':
            if t==sponge_start:
                sponge_target=sponge_views.target(decode(trans.observations[0])[cam['head']],align_loc.read(trans.observations[0]))
                if grasp_retarget:
                    held=HeldSponge(sponge_target,align_loc.read(trans.observations[0]),base_ref[t,2],sponge_reference[t])
            if grasp_retarget and t==sponge_start+190:
                held.close(trans.observations[0],align_loc,sponge_reference[t],wrist_pose(hand_reference[t,1],quat_reference[t,1],align_loc))
            cmd=sponge_target.action(cmd,t-sponge_start,pick_end-sponge_start+1)
            if os.environ.get('ECM_SPONGE_WRIST')=='1':
                if t==sponge_start+80 and wrist_goal is not None:
                    trans,wrist_shift=wrist_align(cli,pb,trans,cmd,wrist_goal)
                cmd[7:9]+=wrist_shift*np.clip((pick_end-t)/48.,0.,1.)
        elif seg['mode']=='MANIP':
            cmd=align_arm_targets(cmd,align_loc.read(trans.observations[0]),base_ref[t],active)
            if grasp_retarget and floor_start<=t<setdown+75 and active=='right':
                donor_hand=wrist_pose(hand_reference[t,1],quat_reference[t,1],align_loc)
                weight=np.clip(min((t-floor_start)/75.,(setdown+75-t)/75.),0.,1.)
                if compliant_walls and t>=floor_stop:
                    weight*=max(0.,1.-(t-floor_stop)/75.)
                cmd=held.apply(cmd,sponge_reference[t],donor_hand,align_loc.read(trans.observations[0])[1],weight)
            if compliant_walls and seg['name'].startswith('wipe_wall_'):
                if key!=last:wall_control=WallApproach()
                normal=np.array(FACES[seg['name']][1])
                near=np.dot(sponge_reference[t,:3]-wall_center,normal)>.225
                cmd=wall_control.correct(cmd,row,(hand_reference[t],quat_reference[t]),base_ref[t],align_loc,trans.observations[0],seg['name'],t,near)
        if seg['mode']=='MANIP':
            for side,i,g in [('left',0,14),('right',7,15)]:
                if active not in (side,'both'):
                    cmd[i:i+7]=prev[i:i+7];cmd[g]=prev[g]
    if MODE=='dock-control' and skill and seg['name']=='old_part_extract':
        experiment=os.environ.get('ECM_EXTRACT_TEST','policy')
        if t%12==0:
            wrist=np.frombuffer(trans.observations[0].eef_pos,'<f4').reshape(2,3)[1]
            print(json.dumps(dict(extract_frame=t,variant=experiment,policy_grip=float(cmd[15]),expert_grip=float(row[15]),
                cmd_error_mm=float(1000*np.linalg.norm(cmd[7:10]-row[7:10])),wrist_error_mm=float(1000*np.linalg.norm(wrist-hand_reference[t,1])))),flush=True)
        if experiment=='expert_arm':
            cmd[7:14]=row[7:14]
        elif experiment=='expert_grip':
            cmd[15]=row[15]
        elif experiment!='policy':
            raise ValueError('unknown extraction experiment '+experiment)
        if os.environ.get('ECM_INTERVENE')=='1':
            actual=np.frombuffer(trans.observations[0].eef_pos,'<f4').reshape(2,3)[1]
            wrong=np.linalg.norm(cmd[7:10]-row[7:10])>.040 and np.linalg.norm(actual-hand_reference[t,1])>.025
            drift_count=drift_count+1 if wrong else 0
            if drift_count>=8 and not intervened:
                print(json.dumps(dict(intervention_frame=t,reason='persistent predicted and actual wrist deviation')),flush=True)
                intervened=True
            if intervened:
                delta=row[7:10]-prev[7:10]
                a=Rotation.from_quat(prev[10:14])
                turn=(a.inv()*Rotation.from_quat(row[10:14])).as_rotvec()
                pos_step=min(1.,.004/max(1e-9,np.linalg.norm(delta)))
                rot_step=min(1.,np.deg2rad(3)/max(1e-9,np.linalg.norm(turn)))
                cmd[7:10]=prev[7:10]+delta*pos_step
                cmd[10:14]=(a*Rotation.from_rotvec(turn*rot_step)).as_quat()
                cmd[15]=row[15]
                teacher=2 if min(pos_step,rot_step)==1. else 1
    if MODE=='dock-control' and seg['mode']=='MANIP':
        cmd[16:]=0
    if MODE=='dock-control' and os.environ.get('ECM_CAPTURE_EXTRACT')=='1' and seg['name']=='old_part_extract':
        from capture_extract import Capture
        event_capture=os.environ.get('ECM_EVENT_CAPTURE')=='1'
        frame=t-int(seg['start'])
        if t==int(seg['start']):
            method='phase_visual' if os.environ.get('ECM_EXTRACT_ADAPTER')=='1' else (skill or 'reference')
            cap=Capture(ROOT/'results'/os.environ['ECM_RUN_TAG'],int(seg['stop'])-t,method,extra=150 if event_capture else 0)
        if event_capture and row[15]<0<=replay[t-1,15]:
            from carry import send,obs,hands
            # Delay the first close until the wrist really arrives and stays still.
            # These additional actions are also recorded at the original 50 Hz.
            travel=[]
            preclose=replay[t-1].copy();preclose[16:]=0
            if aligned:preclose=align_arm_targets(preclose,align_loc.read(trans.observations[0]),base_ref[t-1],'right')
            preclose[:7]=prev[:7];preclose[14]=prev[14]
            for wait in range(150):
                measured=hands(obs(trans))[1]
                travel.append(measured.copy());travel=travel[-8:]
                if len(travel)==8 and np.linalg.norm(measured-hand_reference[t,1])<.015 and np.ptp(np.stack(travel),axis=0).max()<.003:break
                cap.add(decode(trans.observations[0]),preclose,replay[t-1],proposal,2,frame-1)
                trans=send(cli,pb,trans,preclose)
            else:raise RuntimeError('did not reach the grasp with an open and stationary hand')
            intervened=True
            cmd=preclose.copy();cmd[15]=row[15];teacher=2
            print(json.dumps(dict(closure_wait=wait,reference_frame=frame)),flush=True)
        cap.add(decode(trans.observations[0]),cmd,row,proposal,teacher,frame)
    last=key;prev=cmd
    trans=cli.step(pb.ActionBatch(actions=[pb.Action(values=cmd.tolist())]),timeout=300)
    if MODE=='dock-control' and t in wipe_anchors:
        trans=stroke(cli,pb,trans,cmd,align_loc,wipe_anchors[t])
    if MODE=='dock-control' and t in targets:
        if downstream and t>tray_end:
            trans=physical_dock(cli,pb,trans,align_loc,base_ref[t],cmd,seg['name'])
        elif aligned and t<old_lift:
            trans=physical_dock(cli,pb,trans,align_loc,base_ref[t],cmd,seg['name'])
        elif staging_localizer is not None and seg['name']=='settle_approach_front_handle':
            trans=stage_approach(cli,pb,trans,staging_localizer,staging_goals[t],cmd)
        elif localization is None:
            if downstream and loaded_brake and seg['name']=='settle_carry_old_part_to_tray':
                trans=dock(cli,pb,trans,*targets[t],cmd,seg['name'],repark=(align_loc,base_ref[t]))
            else:
                trans=dock(cli,pb,trans,*targets[t],cmd,seg['name'])
        else:
            trans=park(cli,pb,trans,localization,waypoints[t],cmd,seg['name'])
    if MODE=='dock-control' and t==old_lift:
        trans,measured,rim=handoff(cli,pb,trans,cmd,hand_reference[t],closed_reference)
        transport=Transport(cmd,measured,hand_reference[t],rim,closed_reference)
    elif MODE=='dock-control' and os.environ.get('ECM_CARRY_ONLY')=='1' and seg['name']=='old_part_place_in_tray' and t+1==int(seg['stop']):
        print(json.dumps(dict(diagnostic="through old disk release",last_reference_frame=t)),flush=True)
        break
    elif MODE=='dock-control' and t in arm_gates:
        support=(hand_reference[t],quat_reference[t]) if seg['name']=='both_hold_for_advance' and os.environ.get('ECM_WRIST_SUPPORT')=='1' else None
        post=downstream and t>=tray_end
        if post:
            support=(hand_reference[t],quat_reference[t])
            if t>tray_end:
                from docking import commanded_wrist_goal
                support=commanded_wrist_goal(support,row,cmd,base_ref[t],align_loc.read(trans.observations[0]),align_loc.scalar_first)
        expect=reference_jaw if post and pick_end<=t<setdown else None
        if post and t==replacement_end:expect=replacement_jaw
        trans=finish_arm_transition(cli,pb,trans,cmd,*arm_gates[t],seg['name'],support,post,expect,align_loc if post else None)
print(json.dumps(dict(steps=t+1,terminal=list(trans.terminated),truncated=list(trans.truncated),diagnostic=True)),flush=True)
