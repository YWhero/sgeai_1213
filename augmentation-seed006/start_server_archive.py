"""Ephemeral-memory authentication for direct HF upload; no laptop data staging."""
import fcntl,json,os,sys,time,hashlib
from pathlib import Path
root=Path('/workspace/hero/augmentation/seed006_pilot');sys.path.insert(0,str(root))
request=json.loads(sys.stdin.readline());token=request.pop('token');request.clear()
pid=os.fork()
if pid:
 print(json.dumps({'archive_pid':pid}),flush=True);raise SystemExit(0)
os.setsid()
with open('/dev/null','rb') as f:os.dup2(f.fileno(),0)
with (root/'.archive_state/direct_upload.log').open('ab',buffering=0) as f:
 os.dup2(f.fileno(),1);os.dup2(f.fileno(),2)
lock=(root/'.archive_state/direct_upload.lock').open('a+')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:raise SystemExit(0)
os.environ['HF_HOME']='/workspace/hero/training/hf-public'
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
from huggingface_hub import HfApi,CommitOperationAdd
import storage_cycle as storage
api=HfApi(token=token);token=None
index_path=root/'.archive_state/direct_published.json'
index=json.loads(index_path.read_text()) if index_path.exists() else {}
deadline=time.monotonic()+6*3600
while time.monotonic()<deadline:
 try:
  with (root/'.archive_state/lock').open('a+') as guard:
   fcntl.flock(guard,fcntl.LOCK_EX)
   files=storage.snapshot();todo=[]
   for rel,kind in sorted(files.items(),key=lambda item:(item[1]=='metadata',item[0])):
    p=root/rel;st=p.stat();signature=[st.st_size,st.st_mtime_ns]
    if index.get(rel,{}).get('signature')==signature:continue
    sha=storage.filehash(p)
    todo.append(dict(rel=rel,kind=kind,signature=signature,sha=sha,path=storage.PREFIX+kind+'/'+rel))
   for start in range(0,len(todo),4):
    rows=todo[start:start+4]
    existing={v.path:v for v in api.get_paths_info(storage.REPO,[r['path'] for r in rows],repo_type='dataset',revision=storage.BRANCH,token=False)}
    changed=[]
    for r in rows:
     entry=existing.get(r['path'])
     if entry is not None and entry.lfs and entry.lfs.sha256==r['sha'] and entry.size==r['signature'][0]:continue
     if entry is not None and not entry.lfs and r['kind']=='metadata':
      content=(root/r['rel']).read_bytes();blob=hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
      if entry.blob_id==blob:continue
     changed.append(r)
    commit=api.create_commit(storage.REPO,repo_type='dataset',revision=storage.BRANCH,
       operations=[CommitOperationAdd(path_in_repo=r['path'],path_or_fileobj=root/r['rel']) for r in changed],
       commit_message='Archive verified independent manipulation clips').oid if changed else api.repo_info(storage.REPO,repo_type='dataset',revision=storage.BRANCH,token=False).sha
    verified={v.path:v for v in api.get_paths_info(storage.REPO,[r['path'] for r in rows],repo_type='dataset',revision=commit,token=False)}
    for r in rows:
     v=verified[r['path']];assert v.size==r['signature'][0]
     if v.lfs:assert v.lfs.sha256==r['sha']
     else:assert r['kind']=='metadata'
     index[r['rel']]=dict(signature=r['signature'],sha256=r['sha'],commit=commit)
    tmp=index_path.with_suffix('.next');tmp.write_text(json.dumps(index));tmp.replace(index_path)
    print('PUBLISHED',len(changed),commit,flush=True)
    if any(r['kind']!='metadata' for r in rows):
     print('BATCH_RECLAIM',json.dumps(storage.verify(commit)),flush=True)
   commit=api.repo_info(storage.REPO,repo_type='dataset',revision=storage.BRANCH,token=False).sha
   print('RECLAIM',json.dumps(storage.verify(commit)),flush=True)
 except Exception as exc:print('ARCHIVE_ERROR',type(exc).__name__,flush=True)
 time.sleep(45)
