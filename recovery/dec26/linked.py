"""Diagnostic closed-loop skill tests. Replay provides the prefix and non-policy transitions."""
import ast,csv,hashlib,json,os,re,sys,time
from pathlib import Path
import h5py, numpy as np, torch
from scipy.spatial.transform import Rotation
from gr00t.policy.gr00t_policy import Gr00tPolicy
ROOT=Path('/workspace/hero')
SEED=ROOT/'training/seed'
MODE=sys.argv[1]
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
for t,row in enumerate(replay):
    if any(trans.terminated) or any(trans.truncated):break
    skill=which(t) if MODE not in ('control','dock-control') else None
    seg=next(s for s in segments if int(s['start'])<=t<int(s['stop']))
    active=seg['active_arm']
    key=(skill,seg['id'])
    if key!=last:
        queue=[]
        print(json.dumps(dict(step=t,phase=seg['name'],source=skill or 'reference')),flush=True)
    if skill:
        if not queue:queue=list(pred(decode(trans.observations[0]),skill)[:8])
        cmd=queue.pop(0).copy()
        for side,p,g in [('left',0,14),('right',7,15)]:
            if active not in (side,'both') and prev is not None:cmd[p:p+7]=prev[p:p+7];cmd[g]=prev[g]
    else:cmd=row.copy()
    last=key;prev=cmd
    trans=cli.step(pb.ActionBatch(actions=[pb.Action(values=cmd.tolist())]),timeout=300)
    if MODE=='dock-control' and t in targets:
        trans=dock(cli,pb,trans,*targets[t],cmd,seg['name'])
    if MODE=='dock-control' and t in arm_gates:
        trans=finish_arm_transition(cli,pb,trans,cmd,*arm_gates[t],seg['name'])
print(json.dumps(dict(steps=t+1,terminal=list(trans.terminated),truncated=list(trans.truncated),diagnostic=True)),flush=True)
