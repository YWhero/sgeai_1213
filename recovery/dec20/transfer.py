"""Server side. Only transfer finished campaign archives with file-scoped upload URLs."""
import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

folder=Path('/workspace/hero/campaign1220/delivery')
rows={p.stem:json.loads(p.read_text()) for p in folder.glob('*.json')}
manifests={uid:json.loads((folder/uid/'manifest.json').read_text()) for uid in rows}
active=subprocess.run(['pgrep','-f','^(python3 -u campaign1220/dec20/run.py|bash campaign1220/(follow|pack-loop).sh)'],stdout=subprocess.DEVNULL).returncode==0
print(json.dumps(dict(rows=rows,manifests=manifests,active=active)),flush=True)
for line in sys.stdin:
    request=json.loads(line)
    row=rows[request['uid']]
    path=folder/(row['rollout_id']+'.tar')
    parts=[]
    with path.open('rb') as stream:
        for n,url in sorted(request['urls'].items(),key=lambda x:int(x[0])):
            dest=urlsplit(url)
            assert dest.scheme=='https' and dest.hostname.endswith(('.amazonaws.com','.hf.co','.huggingface.co'))
            payload=stream.read(request['chunk_size'])
            req=urllib.request.Request(url,data=payload,method='PUT')
            with urllib.request.urlopen(req,timeout=240) as res:
                parts.append(dict(partNumber=int(n),etag=res.headers['ETag']))
        assert stream.tell()==row['bytes']
    print(json.dumps(parts),flush=True)
