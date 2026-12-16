"""Stream accepted clips into disjoint GR00T LeRobot-v2 datasets; no model training."""
import fcntl,hashlib,json,os,subprocess,time
from pathlib import Path
import h5py,numpy as np,pandas as pd
from scipy.spatial.transform import Rotation as R

BASE=Path(__file__).resolve().parent;SKILL=os.environ['HERO_SKILL'];OUT=Path('/workspace/hero/training/datasets')/(SKILL+'_round1')
OUT.mkdir(parents=True,exist_ok=True)
lock=(OUT/'prepare.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
TASK=SKILL.replace('_',' ')+'. Keep the base still during manipulation.'
CAMERAS={'head':'first_person_camera_rgb','left_wrist':'left_hand_camera_rgb','right_wrist':'right_hand_camera_rgb'}

def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.next');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

def encode(dataset,path):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.mp4');n,h,w,c=dataset.shape
    assert c==3
    cmd=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{w}x{h}','-framerate','50','-i','-','-an','-c:v','libx264','-preset','fast','-crf','18','-threads','2','-pix_fmt','yuv420p',str(tmp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for frame in dataset:proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        proc.stdin.close();assert proc.wait()==0
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height,avg_frame_rate','-of','json',str(tmp)],text=True))['streams'][0]
    assert int(info['nb_read_frames'])==n and info['width']==w and info['height']==h and info['avg_frame_rate']=='50/1'
    tmp.replace(path)
    return [h,w,3]

def modality():
    return dict(state={'left_arm':dict(start=0,end=7),'right_arm':dict(start=7,end=14),'left_gripper':dict(start=14,end=15),'right_gripper':dict(start=15,end=16)},
        action={'left_arm':dict(start=0,end=6),'right_arm':dict(start=6,end=12),'left_gripper':dict(start=12,end=13),'right_gripper':dict(start=13,end=14)},
        video={k:dict(original_key='observation.images.'+k) for k in CAMERAS},annotation={'human.task_description':dict(original_key='task_index')})

def metadata(folder,rows):
    meta=folder/'meta';meta.mkdir(parents=True,exist_ok=True)
    features={'observation.state':dict(dtype='float32',shape=[16],names=rows[0]['state_names']),
              'action':dict(dtype='float32',shape=[14],names=[f'{side}_{v}' for side in ['left','right'] for v in ['x','y','z','rx','ry','rz']]+['left_gripper','right_gripper'])}
    for key in ['timestamp','frame_index','episode_index','index','task_index','annotation.human.task_description']:
        features[key]=dict(dtype='float32' if key=='timestamp' else 'int64',shape=[1],names=None)
    for key,shape in rows[0]['camera_shapes'].items():
        features['observation.images.'+key]=dict(dtype='video',shape=shape,names=['height','width','channels'],info={'video.height':shape[0],'video.width':shape[1],'video.codec':'h264','video.pix_fmt':'yuv420p','video.fps':50,'video.channels':3,'video.is_depth_map':False,'has_audio':False})
    atomic(meta/'info.json',dict(codebase_version='v2.1',robot_type='galbot_mobile',fps=50,total_episodes=len(rows),total_frames=sum(r['frames'] for r in rows),total_tasks=1,total_videos=3*len(rows),total_chunks=1,chunks_size=1000,
        splits={'train':f'0:{len(rows)}'},data_path='data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',video_path='videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4',features=features))
    atomic(meta/'modality.json',modality())
    (meta/'tasks.jsonl').write_text(json.dumps(dict(task_index=0,task=TASK))+'\n')
    (meta/'episodes.jsonl').write_text(''.join(json.dumps(dict(episode_index=r['episode_index'],tasks=[TASK],length=r['frames']))+'\n' for r in rows))
    states=[];actions=[]
    for row in rows:
        d=pd.read_parquet(folder/f"data/chunk-000/episode_{row['episode_index']:06d}.parquet")
        states.append(np.stack(d['observation.state']));actions.append(np.stack(d['action']))
    result={}
    for key,values in [('observation.state',states),('action',actions)]:
        a=np.concatenate(values);result[key]={k:fn(a,axis=0).tolist() for k,fn in [('mean',np.mean),('std',np.std),('min',np.min),('max',np.max)]}
    atomic(meta/'preparation_stats.json',result)

def export(path,row,records,group_name):
    split=row['split'];folder=OUT/split;previous=[r for r in records if r['split']==split];episode=len(previous);first=sum(r['frames'] for r in previous)
    with h5py.File(path) as h:
        d=h[group_name];a=d['actions'][:];obs=d['obs'];names=json.loads(h.attrs['joint_names'])
        expected=[f'{side}_arm_joint{i}' for side in ['left','right'] for i in range(1,8)]
        ids=[names.index(n) for n in expected];joints=obs['joint_pos'][:][:,ids];gripper=obs['gripper_pos'][:].reshape(len(a),2)
        state=np.concatenate([joints,gripper],axis=1).astype('f4')
        action=np.concatenate([a[:,:3],R.from_quat(a[:,3:7]).as_rotvec(),a[:,7:10],R.from_quat(a[:,10:14]).as_rotvec(),a[:,14:16]],axis=1).astype('f4')
        assert not a[:,16:].any() and np.isfinite(state).all() and np.isfinite(action).all()
        for off,col in [(0,3),(6,10)]:
            assert np.max((R.from_rotvec(action[:,off+3:off+6]).inv()*R.from_quat(a[:,col:col+4])).magnitude())<1e-5
        assert np.array_equal(action[:,[0,1,2,6,7,8,12,13]],a[:,[0,1,2,7,8,9,14,15]])
        camera_shapes={key:encode(obs[source],folder/f'videos/chunk-000/observation.images.{key}/episode_{episode:06d}.mp4') for key,source in CAMERAS.items()}
        n=len(a);table=pd.DataFrame({'observation.state':list(state),'action':list(action),'timestamp':np.arange(n,dtype='f4')/50,'frame_index':np.arange(n,dtype='i8'),'episode_index':np.full(n,episode,dtype='i8'),'index':np.arange(first,first+n,dtype='i8'),'task_index':np.zeros(n,dtype='i8'),'annotation.human.task_description':np.zeros(n,dtype='i8')})
        dest=folder/f'data/chunk-000/episode_{episode:06d}.parquet';dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.partial');table.to_parquet(tmp,index=False);tmp.replace(dest)
        reloaded=pd.read_parquet(dest);assert len(reloaded)==n and np.array_equal(np.stack(reloaded['action']),action)
    return dict(source=str(path.relative_to(BASE)),group=group_name,sha256=row['sha256'],split=split,episode_index=episode,frames=n,layout=row['layout'],condition=row['condition'],camera_shapes=camera_shapes,state_names=expected+['left_gripper','right_gripper'])


journal=OUT/'conversion_manifest.json';records=json.loads(journal.read_text()) if journal.exists() else []
while True:
    done={(r['source'],r['group']) for r in records}
    for report in sorted((BASE/'raw').glob('*/case_*.json')):
        row=json.loads(report.read_text())
        if row['skill']!=SKILL or not row['accepted'] or row['split']=='development':continue
        path=report.with_suffix('.h5');key=str(path.relative_to(BASE))
        expected_groups=['data/demo_'+str(i) for i in range(len(row['report']['ranges']))]
        if all((key,g) in done for g in expected_groups):continue
        if not path.exists():raise FileNotFoundError(path)
        with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==row['sha256']
        for group in expected_groups:
            if (key,group) in done:continue
            item=export(path,row,records,group);records.append(item);done.add((key,group));atomic(journal,records)
            metadata(OUT/row['split'],[r for r in records if r['split']==row['split']])
            print('PREPARED',key,group,flush=True)
    status=json.loads((BASE/'status.json').read_text()) if (BASE/'status.json').exists() else {}
    complete=bool(status) and not status.get('active') and not status.get('pending')
    atomic(OUT/'status.json',dict(phase='finished' if complete else 'waiting for accepted clips',
        train_clips=sum(r['split']=='train' for r in records),validation_clips=sum(r['split']=='validation' for r in records),
        train_demonstrations=len({r['source'] for r in records if r['split']=='train'}),
        validation_demonstrations=len({r['source'] for r in records if r['split']=='validation'})))
    if complete:break
    time.sleep(20)
