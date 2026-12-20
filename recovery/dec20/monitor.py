"""Measure actual use of the shared GPU and cgroup while collection jobs are active."""
import json
import subprocess
import time
from pathlib import Path

root=Path('/workspace/hero')
c=root/'campaign1220'
cpu=Path('/sys/fs/cgroup/cpu.stat')
def usage():
    return int(dict(x.split() for x in cpu.read_text().splitlines())['usage_usec'])/1e6

previous=time.monotonic()
consumed=usage()
idle=0
while idle<4:
    time.sleep(10)
    now=time.monotonic()
    total=usage()
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
    gpu,vram=map(int,raw.strip().split(','))
    active=subprocess.run(['pgrep','-f','^[^ ]*python /workspace/hero/seed_full/revision06/server.py '],
                          stdout=subprocess.PIPE,text=True).stdout.splitlines()
    states={}
    for name in ['jobs','bank-jobs','feedback','alignment','setdown-linked','setdown-yaw','floor-a','floor-b']:
        f=c/(name+'.json')
        if f.exists():
            states.update({k:v['status'] for k,v in json.loads(f.read_text()).items() if v['status']=='running'})
    sample=dict(epoch=time.time(),workers=len(active),phases=list(states),cpu_cores=round((total-consumed)/(now-previous),2),
                ram_gib=round(int(Path('/sys/fs/cgroup/memory.current').read_text())/2**30,2),
                gpu_pct=gpu,vram_mib=vram)
    with (root/'logs/c1220parallel.jsonl').open('a') as out:
        out.write(json.dumps(sample)+'\n')
    idle=0 if active or states else idle+1
    previous,consumed=now,total
