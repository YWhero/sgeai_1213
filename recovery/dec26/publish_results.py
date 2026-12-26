"""Periodically publish compact official episode scores and held-out action errors."""
import io
import json
import subprocess
import sys
import time
from huggingface_hub import HfApi, CommitOperationAdd

REMOTE = """
import json,sys
from pathlib import Path
root=Path('/workspace/hero')
out={}
if sys.argv[1]=='eval':
    for p in sorted((root/'results').glob('*/episodes/**/score.json')):
        score=json.loads(p.read_text())
        values={k:score[k] for k in ('process_score','end_reason','points') if k in score}
        trial=root/'results'/p.relative_to(root/'results').parts[0]
        for filename in ('carry-report','controller'):
            if (trial/(filename+'.json')).is_file():
                values[filename]=json.loads((trial/(filename+'.json')).read_text())
        if 'process_score' in values:
            key=str(p.relative_to(root/'results'))
            out[key]=values
    comparison=root/'training/idle/sponge-15500/comparison.json'
    if comparison.exists():out['idle_sponge_validation']=json.loads(comparison.read_text())
else:
    for name in ('sponge','wipe'):
        run=root/'training/runs'/(name+'-full')
        if (run/'done.json').is_file():
            out[name]={'steps':json.loads((run/'done.json').read_text())['steps']}
            if (run/'heldout.json').is_file():
                out[name]['heldout']=json.loads((run/'heldout.json').read_text())
        history=root/'training/long'/name/'retained.json'
        if history.is_file():
            h=json.loads(history.read_text())
            out.setdefault(name,{})['validation']=h
print(json.dumps(out,allow_nan=False))
"""
api = HfApi()
repo = "HYHero/ecm2027-seed13"
branch = "augmentation-seed-006"
for_host = dict(eval=sys.argv[1:3], train=sys.argv[3:5])
while True:
    for role,(host,port) in for_host.items():
        try:
            command = ["ssh","-T","-a","-o","BatchMode=yes","-o","ClearAllForwardings=yes",
                       "-o","ConnectTimeout=12","-p",port,host,"python3 - "+role]
            data = json.loads(subprocess.check_output(command,input=REMOTE,text=True,timeout=60))
            if not data:
                continue
            payload = dict(protocol="seed_006 reference-timed mixed-policy diagnosis" if role=="eval"
                           else "GR00T N1.7 grouped training and held-out action errors",results=data)
            raw = json.dumps(payload,indent=2,sort_keys=True,allow_nan=False).encode()
            path = f"augmentation/seed006/dec26/{role}-results.json"
            import httpx
            url = f"https://huggingface.co/datasets/{repo}/resolve/{branch}/{path}"
            prior = httpx.get(url,timeout=30,follow_redirects=True)
            if prior.status_code==200 and prior.content==raw:
                continue
            if prior.status_code!=404:
                prior.raise_for_status()
            op = CommitOperationAdd(path_in_repo=path,path_or_fileobj=io.BytesIO(raw))
            commit = api.create_commit(repo_id=repo,repo_type="dataset",revision=branch,
                operations=[op],commit_message="Update December 26 "+role+" results")
            check = httpx.get(url.replace("/"+branch+"/","/"+commit.oid+"/"),timeout=30,follow_redirects=True)
            check.raise_for_status()
            if check.content!=raw:
                raise ValueError("public readback mismatch")
            print(role,commit.oid,flush=True)
        except Exception as exc:
            print(role,type(exc).__name__,flush=True)
    time.sleep(300)
