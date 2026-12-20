"""Server side. Only transfer finished campaign archives with file-scoped upload URLs."""
import json
import time
from datetime import datetime
import subprocess
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

folder=Path('/workspace/hero/campaign1220/delivery')
day_root=folder.parent/'day21'
marker=day_root/'enabled'
status=day_root/'status.json'
day=json.loads(status.read_text()) if status.exists() else None
finished=day and day['complete'] and time.time()>=datetime.fromisoformat(day['min_service_until']).timestamp()
if marker.exists() and not finished and (not day or time.time()-status.stat().st_mtime>120):
    log=folder.parents[1]/'logs/c1220day.log'
    with log.open('ab') as out:
        subprocess.Popen(['bash',str(folder.parent/'dec20/service.sh')],stdin=subprocess.DEVNULL,
                         stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
rows={p.stem:json.loads(p.read_text()) for p in folder.glob('*.json')}
manifests={uid:json.loads((folder/uid/'manifest.json').read_text()) for uid in rows}
active=subprocess.run(['pgrep','-f','^(python3 -u campaign1220/dec20/(day_queue|run).py|bash campaign1220/(follow|pack-loop).sh)'],stdout=subprocess.DEVNULL).returncode==0
active=bool(active or marker.exists() and not finished)
print(json.dumps(dict(rows=rows,manifests=manifests,active=active,day=day)),flush=True)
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
