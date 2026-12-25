"""Publish only the checkpoint, scoped provenance, and redistribution notices."""
import base64,hashlib,json,re,sys,urllib.request
from pathlib import Path
from urllib.parse import urlsplit
root=Path('/workspace/hero/training');tag=sys.argv[1]
if not re.fullmatch('(sponge|wipe)-(pilot|full)',tag):raise ValueError(tag)
run=root/'runs'/tag
if (run/'archive.json').is_file():
    print(json.dumps({'archive':json.loads((run/'archive.json').read_text())}),flush=True);raise SystemExit
if not (run/'done.json').exists():print('{}',flush=True);raise SystemExit
info=json.loads((run/'done.json').read_text());step=info['steps'];checkpoint=run/f'checkpoint-{step}'
files={};large={}
for p in sorted(checkpoint.iterdir()):
    if p.suffix=='.safetensors':
        with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        large[p.name]=dict(sha=sha,size=p.stat().st_size)
    elif p.name in ('config.json','processor_config.json','statistics.json','embodiment_id.json','model.safetensors.index.json'):
        files[p.name]=p.read_text().replace('/workspace/hero/training/models/nvidia/Cosmos-Reason2-2B','nvidia/Cosmos-Reason2-2B')
for fname in ['LICENSE','NOTICE']:files[fname]=(root/'models/GR00T-N1.7-3B'/fname).read_text()
inputs={}
for folder in info['datasets']:
    path=Path(folder);skill=path.name if tag.endswith('pilot') else path.parent.name
    sources=json.loads((root/'snapshots'/skill/'sources.json').read_text())
    inputs[skill]=dict(instruction=json.loads((path/'meta/tasks.jsonl').read_text())['task'], horizon=24,
                       train=[v['sha'] for v in sources['train'][:8 if tag.endswith('pilot') else 100]],
                       heldout=[v['sha'] for v in sources['validation']])
files['inputs.json']=json.dumps(inputs,indent=2)
files['README.md']='---\nlicense: other\nlicense_name: nvidia-open-model-license\nlicense_link: https://huggingface.co/nvidia/GR00T-N1.7-3B/blob/main/LICENSE\nbase_model: nvidia/GR00T-N1.7-3B\ntags:\n- robotics\n---\n# Galbot '+tag+'\n\nBuilt on NVIDIA Cosmos. GR00T N1.7 fine-tune for the ECM chamber service task. '+str(step)+' optimizer updates, 24-step absolute EEF predictions at 50 Hz. See inputs.json for the actual skill instructions and source hashes. Closed-loop performance for this checkpoint is pending.\n'
print(json.dumps(dict(files=files,large=large)),flush=True)
for line in sys.stdin:
    r=json.loads(line);p=checkpoint/r['name'];assert r['name'] in large
    parts=[]
    with p.open('rb') as f:
        for n,u in sorted(r['urls'].items(),key=lambda it:int(it[0])):
            host=urlsplit(u)
            assert host.scheme=='https' and host.hostname.endswith(('.amazonaws.com','.hf.co','.huggingface.co'))
            req=urllib.request.Request(u,data=f.read(r['chunk']),method='PUT')
            with urllib.request.urlopen(req,timeout=240) as resp:parts.append(dict(partNumber=int(n),etag=resp.headers['ETag']))
        assert f.tell()==p.stat().st_size
    print(json.dumps(parts),flush=True)
