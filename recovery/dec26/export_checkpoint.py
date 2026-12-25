"""Publish only the checkpoint, scoped provenance, and redistribution notices."""
import base64,hashlib,json,re,sys,urllib.request
from pathlib import Path
from urllib.parse import urlsplit
root=Path('/workspace/hero/training');tag=sys.argv[1]
if not re.fullmatch('(sponge|wipe)-(pilot|full|best_validation|latest)',tag):raise ValueError(tag)
group,slot=tag.split('-')
long=slot in ('best_validation','latest')
run=root/'runs'/(group+'-full' if long else tag)
if (run/'archive.json').is_file():
    print(json.dumps({'archive':json.loads((run/'archive.json').read_text())}),flush=True);raise SystemExit
if not (run/'done.json').exists():print('{}',flush=True);raise SystemExit
info=json.loads((run/'done.json').read_text());step=info['steps'];checkpoint=run/f'checkpoint-{step}'
files={};large={}
handles={}
hashes={}
if long:
    checkpoint=(root/'long'/group/slot).resolve()
    if not (checkpoint/'validation.json').is_file():print('{}',flush=True);raise SystemExit
    files['validation.json']=(checkpoint/'validation.json').read_text()
    step=json.loads(files['validation.json'])['step']
    hashfile=checkpoint/'weight_hashes.json'
    if hashfile.exists():hashes=json.loads(hashfile.read_text())
for p in sorted(checkpoint.iterdir()):
    if p.suffix=='.safetensors':
        f=p.open('rb')
        handles[p.name]=f
        sha=hashes.get(p.name) or hashlib.file_digest(f,'sha256').hexdigest()
        f.seek(0)
        large[p.name]=dict(sha=sha,size=p.stat().st_size)
    elif p.name in ('config.json','processor_config.json','statistics.json','embodiment_id.json','model.safetensors.index.json'):
        files[p.name]=p.read_text().replace('/workspace/hero/training/models/nvidia/Cosmos-Reason2-2B','nvidia/Cosmos-Reason2-2B')
for fname in ['LICENSE','NOTICE']:files[fname]=(root/'models/GR00T-N1.7-3B'/fname).read_text()
if long and not hashes:
    tmp=checkpoint/('hashes-'+str(__import__('os').getpid())+'.tmp')
    tmp.write_text(json.dumps({k:v['sha'] for k,v in large.items()}))
    tmp.replace(hashfile)
inputs={}
for folder in info['datasets']:
    path=Path(folder);skill=path.name if tag.endswith('pilot') else path.parent.name
    sources=json.loads((root/'snapshots'/skill/'sources.json').read_text())
    inputs[skill]=dict(instruction=json.loads((path/'meta/tasks.jsonl').read_text())['task'], horizon=24,
                       train=[v['sha'] for v in sources['train'][:8 if tag.endswith('pilot') else 100]],
                       heldout=[v['sha'] for v in sources['validation']])
files['inputs.json']=json.dumps(inputs,indent=2)
files['README.md']='---\nlicense: other\nlicense_name: nvidia-open-model-license\nlicense_link: https://huggingface.co/nvidia/GR00T-N1.7-3B/blob/main/LICENSE\nbase_model: nvidia/GR00T-N1.7-3B\ntags:\n- robotics\n---\n# Galbot '+tag+'\n\nBuilt on NVIDIA Cosmos. GR00T N1.7 fine-tune for the ECM chamber service task. '+str(step)+' optimizer updates, 24-step absolute EEF predictions at 50 Hz. See inputs.json for the actual skill instructions and source hashes. Closed-loop performance for this checkpoint is pending.\n'
finished=False
if long:
    history=json.loads((root/'long'/group/'retained.json').read_text())
    finished=history['stop']
print(json.dumps(dict(files=files,large=large,finished=finished)),flush=True)
for line in sys.stdin:
    r=json.loads(line);p=checkpoint/r['name'];assert r['name'] in large
    parts=[]
    with handles[r['name']] as f:
        for n,u in sorted(r['urls'].items(),key=lambda it:int(it[0])):
            host=urlsplit(u)
            assert host.scheme=='https' and host.hostname.endswith(('.amazonaws.com','.hf.co','.huggingface.co'))
            req=urllib.request.Request(u,data=f.read(r['chunk']),method='PUT')
            with urllib.request.urlopen(req,timeout=240) as resp:parts.append(dict(partNumber=int(n),etag=resp.headers['ETag']))
        assert f.tell()==large[r['name']]['size']
    print(json.dumps(parts),flush=True)
