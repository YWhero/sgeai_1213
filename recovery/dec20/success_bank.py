import concurrent.futures,json,subprocess,hashlib
from pathlib import Path
import numpy as np
from huggingface_hub import HfApi
from scipy.spatial.transform import Rotation
p=Path('/workspace/hero/campaign1220/reference')
root='augmentation/seed006/';rev='936e9f0908d7304b2e64fd1d8951ef76183d213a'
repo='HYHero/ecm2027-seed13'
api=HfApi(token=False)
paths=api.list_repo_files(repo,repo_type='dataset',revision=rev)
raw=[x for x in paths if x.startswith(root+'train/diverse_campaign/raw/') and 'wipe_left_back_right' in x and x.endswith('.h5')]
folder=p/'walls';folder.mkdir(exist_ok=True)
def fetch(name):
 part=name.split('/raw/')[1][:-3];meta=root+'metadata/diverse_campaign/raw/'+part+'.json'
 f=folder/(Path(part).name+'.json')
 if not f.exists():
  subprocess.run(['curl','-fsSL','--retry','3','-o',str(f)+'.tmp','https://huggingface.co/datasets/HYHero/ecm2027-seed13/resolve/'+rev+'/'+meta],check=True);Path(str(f)+'.tmp').replace(f)
 r=json.loads(f.read_text());report=r['report'];fc=r.get('face_clips',{})
 trace=root+'metadata/diverse_campaign/wall_connections/'+part+'.npz'
 if trace in paths:
  t=f.with_suffix('.npz')
  if not t.exists():
   subprocess.run(['curl','-fsSL','--retry','3','-o',str(t)+'.tmp','https://huggingface.co/datasets/HYHero/ecm2027-seed13/resolve/'+rev+'/'+trace],check=True);Path(str(t)+'.tmp').replace(t)
 return dict(case=report['case'],variant=report['variant'],dock=report['actual_dock'],physical_pass=r['accepted'],raw=name,sha256=r['sha256'],report_path=meta,faces=fc.get('faces'),links=fc.get('links'),strict_record=fc.get('connected_training_pass'),drift_mm=report['drift_mm'],yaw_deg=report['drift_deg'],span=[report['span_mm_'+str(i)] for i in [0,3,1]],trace=trace if trace in paths else None,settings={k:v for k,v in report.items() if 'retreat' in k or 'clearance' in k})
with concurrent.futures.ThreadPoolExecutor(4) as ex: rows=list(ex.map(fetch,raw))
assert len({r['sha256'] for r in rows})==6
entries={f.path:f for f in api.get_paths_info(repo,[key for r in rows for key in (r['raw'],r['trace'],r['report_path'])],repo_type='dataset',revision=rev)}
for r in rows:
 stem='case_'+str(r['case'])
 assert entries[r['raw']].lfs.sha256==r['sha256']
 for name,key in [(stem+'.json','report_path'),(stem+'.npz','trace')]:
  data=(folder/name).read_bytes();obj=entries[r[key]]
  assert len(data)==obj.size
  if obj.lfs:assert hashlib.sha256(data).hexdigest()==obj.lfs.sha256
  else:assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==obj.blob_id
 with np.load(folder/(stem+'.npz'),allow_pickle=False) as z:
  frame=z['frame'];stage=z['segment'].astype('U');action=z['action'];before=z['base_before'];after=z['base_after'];grasp=z['grasp_offset']
  assert np.all(np.diff(frame)==1) and action.shape==(len(frame),19)
  links={}
  for left,right in [('x_neg','y_pos'),('y_pos','x_pos')]:
   a=int(np.flatnonzero(stage=='wipe_wall_'+left)[-1]);b=int(np.flatnonzero(stage=='wipe_wall_'+right)[0])
   gap=float(np.linalg.norm(after[a:b,:3]-before[a+1:b+1,:3],axis=1).max()*1000)
   slip=float(np.linalg.norm(grasp[a:b+1]-grasp[a],axis=1).max()*1000)
   grip=action[a:b+1,15]
   links[left+'_'+right]=dict(max_gap_mm=gap,slip_mm=slip,passed=bool(gap<.1 and slip<35 and (grip==grip[0]).all() and grip[0]<0))
  settle=stage=='settle_dock_front_for_right_wall'
  r['audited_links']=links
  r['audited_donor']=bool(r['physical_pass'] and all(x['accepted'] for x in r['faces'].values()) and
                          all(x['passed'] for x in links.values()) and settle.sum()>=75 and not action[settle,16:].any())
  i=int(np.flatnonzero(frame==7373)[0])
  yaw=Rotation.from_quat(before[[0,i],3:]).as_euler('xyz',degrees=True)[:,2]
  r['left_at_7373']=dict(yaw_change_deg=float(yaw[1]-yaw[0]),travel_mm=float(np.linalg.norm(before[i,:2]-before[0,:2])*1000))
tmp=p/'wall-success-bank.partial';tmp.write_text(json.dumps(rows,indent=2));tmp.replace(p/'wall-success-bank.json')
for r in rows:
 print(r['case'],r['variant'],np.round(r['dock'][:2],5),np.round(r['span'],1),'drift/yaw',round(r['drift_mm'],1),round(r['yaw_deg'],2),'strict',r['strict_record'],'trace',bool(r['trace']),'settings',r['settings'])
