"""Export the isolated pilot after its held-out evaluation."""
import hashlib,json,sys,urllib.request
from pathlib import Path
from urllib.parse import urlsplit
root=Path('/workspace/hero/training/parts-phase')
if not (root/'ready-for-sim.json').exists():print('{}',flush=True);raise SystemExit
ck=root/'pilot450/checkpoint-450'
hashes={name:sha for sha,name in (line.split() for line in (root/'phase-checksums.txt').read_text().splitlines())}
large={name:dict(sha=sha,size=(ck/name).stat().st_size) for name,sha in hashes.items() if name.endswith('.safetensors')}
names=('config.json','processor_config.json','embodiment_id.json','inputs.json','model.safetensors.index.json','statistics.json')
files={n:(ck/n).read_text().replace('/workspace/hero/training/models/Cosmos-Reason2-2B','nvidia/Cosmos-Reason2-2B').replace('/workspace/hero/training/models/nvidia/Cosmos-Reason2-2B','nvidia/Cosmos-Reason2-2B') for n in names}
for n in ('source_revision.json','comparison.json','ready.json'):files[n]=(root/n).read_text()
for n in ('LICENSE','NOTICE'):files[n]=(root.parent/'models/GR00T-N1.7-3B'/n).read_text()
files['README.md']='---\nlicense: other\nlicense_name: nvidia-open-model-license\nlicense_link: https://huggingface.co/nvidia/GR00T-N1.7-3B/blob/main/LICENSE\nbase_model: HYHero/sgeai-1213-gr00t-n17-parts-v4\n---\n# Galbot extraction pilot\n\nBuilt on NVIDIA Cosmos. Three phase-conditioned instructions for old part extraction at 50 Hz. Fine-tuned 450 updates from Parts 99k. Training provenance and held-out action errors are included. Closed-loop success is measured separately.\n'
print(json.dumps(dict(files=files,large=large,finished=True)),flush=True)
for line in sys.stdin:
    entry=json.loads(line);name=entry['name'];assert name in large
    parts=[]
    with (ck/name).open('rb') as f:
        for n,url in sorted(entry['urls'].items(),key=lambda item:int(item[0])):
            parsed=urlsplit(url)
            assert parsed.scheme=='https' and parsed.hostname.endswith(('.amazonaws.com','.hf.co','.huggingface.co'))
            req=urllib.request.Request(url,data=f.read(entry['chunk']),method='PUT')
            with urllib.request.urlopen(req,timeout=240) as res:parts.append(dict(partNumber=int(n),etag=res.headers['ETag']))
        assert f.tell()==large[name]['size']
    print(json.dumps(parts),flush=True)
