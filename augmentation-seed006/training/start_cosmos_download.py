"""Read authorization from SSH stdin; download detached, without saving credentials."""
import json,os,sys,time
from pathlib import Path
root=Path('/workspace/hero/training');root.mkdir(exist_ok=True)
request=json.loads(sys.stdin.readline());token=request.pop('token');request.clear()
assert isinstance(token,str) and token
pid=os.fork()
if pid:
 print(json.dumps({'started_pid':pid,'log':str(root/'cosmos_download.log')}),flush=True)
 raise SystemExit(0)
os.setsid()
with open('/dev/null','rb') as src:os.dup2(src.fileno(),0)
with (root/'cosmos_download.log').open('ab',buffering=0) as log:
 os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
os.environ['HF_HOME']=str(root/'hf-public')
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
try:
 from huggingface_hub import HfApi,snapshot_download
 model='nvidia/Cosmos-Reason2-2B'
 sha=HfApi(token=token).model_info(model).sha
 path=snapshot_download(model,revision=sha,token=token,local_dir=root/'models/Cosmos-Reason2-2B',
   allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'],max_workers=4)
 token=None
 (root/'cosmos_ready.json').write_text(json.dumps({'repo':model,'revision':sha,'path':path,'completed':time.time()}))
 print('DOWNLOAD_COMPLETE',flush=True)
except Exception as exc:
 print('DOWNLOAD_FAILED',type(exc).__name__,flush=True)
 raise SystemExit(1)
