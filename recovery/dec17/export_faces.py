from pathlib import Path
import sys,os,json,hashlib,h5py
R=Path('/workspace/hero');face=sys.argv[1]
os.environ['HERO_SKILL']='wipe_'+face+'_face'
p=R/'.restore-tools/augmentation-seed006/diverse_campaign/prepare_groot.py'
ns={'__file__':str(R/'prepare_faces.py')};exec(compile(p.read_text().split('journal=OUT/')[0],str(p),'exec'),ns)
out=ns['OUT'];journal=out/'conversion_manifest.json'
records=json.loads(journal.read_text()) if journal.exists() else []
src=R/'resume17/seed_faces'/(face+'.h5')
scene=R/'seed_full/validated/seed_006/scene.json'
if not scene.exists():
 scene=R/'resume17/scene.json'
items=[]
if src.is_file() and scene.is_file():
 with h5py.File(src,'r+') as f:
  if 'joint_names' not in f.attrs:f.attrs['joint_names']=json.dumps(json.loads(scene.read_text())['robot_joint_names'])
 items.append((src,'data/demo_0','seed_006',{'source':'seed_006','face':face,'scope':'contact stroke' if face=='left' else 'full face'}))
for src in sorted((R/'augmentation/seed006_pilot/diverse_campaign/wall_faces').glob('*_resume17*/case_*.h5')):
 with h5py.File(src) as f:
  meta=json.loads(f.attrs['metadata']); group='faces/'+face+'/data/demo_0'
  if group in f:items.append((src,group,meta['layout'],dict(rollout_id=meta['rollout_id'],case=meta['condition']['case'],face=face,frames=meta['faces'][face]['frames'])))
for src,group,layout,condition in items:
 if any(r['source']==str(src.relative_to(R)) and r['group']==group for r in records):continue
 with src.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
 item=ns['export'](src,dict(split='train',layout=layout,condition=condition,sha256=digest),records,group)
 records.append(item);ns['metadata'](out/'train',records);ns['atomic'](journal,records);print(face,item['frames'],flush=True)
