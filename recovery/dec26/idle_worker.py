"""Yield the evaluation GPU to simulator lanes; run a bounded optional training probe."""
import fcntl
import os
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path

root=Path("/workspace/hero")
train=root/"training"
request=train/"eval-requested"

def busy():
    for port in (50000,50001):
        with socket.socket() as sock:
            sock.settimeout(0.5)
            if sock.connect_ex(("127.0.0.1",port))==0:return True
    return False

def run():
    if busy() or shutil.disk_usage(train).free<14*2**30:return
    if not (train/"idle-source/latest/source_revision.txt").is_file():return
    with (train/"evaluation.lock").open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        if busy():return
        acquired=time.time()
        def requested_since(timestamp):
            try:return request.stat().st_mtime>=timestamp
            except FileNotFoundError:return False
        if requested_since(acquired-30):return
        usage=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True)
        if int(usage.strip())>1000:return
        with (root/"logs/idle-sponge.log").open("a") as log:
            env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONPATH=str(train/"idle-deps")+":"+str(train),OMP_NUM_THREADS="4")
            proc=subprocess.Popen([str(train/"Isaac-GR00T/.venv/bin/python"),"-u",str(train/"idle_sponge.py")],
                     cwd=train/"Isaac-GR00T",env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            print("started idle 15.5k probe",proc.pid,flush=True)
            while proc.poll() is None:
                if requested_since(acquired-1) or busy():
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(15)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    print("released GPU for evaluation",flush=True)
                    return
                time.sleep(2)
            if proc.returncode:raise RuntimeError("idle probe failed; see logs/idle-sponge.log")

while not (train/"idle/sponge-15500/comparison.json").exists():
    run()
    time.sleep(20)
