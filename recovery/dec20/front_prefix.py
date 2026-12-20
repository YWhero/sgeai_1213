"""Replay the verified front wipe into set-down without resetting physics at the boundary."""
import json
from pathlib import Path
import h5py
import numpy as np

def actions(g, start, end):
    ref=Path('/workspace/hero/campaign1220/reference')
    report=json.loads((ref/'front_400.json').read_text())['report']
    assert report['passed'] and report['ranges']==[[11062,end]] and start==10753
    prefix=g['actions'][start:end]
    stop=10986
    steps=stop-start
    v=np.asarray(report['variant'])*[.001,.001,np.pi/180]
    for i in range(steps):
        prefix[i,16:]+=v*(1-np.cos(2*np.pi*(i+.5)/steps))/(steps*.02)
    prefix[:11062-start,:16]=prefix[0,:16]
    with h5py.File(ref/'front_400.h5') as src:
        prefix[11062-start:]=src['data/demo_0/actions'][:]
    return prefix
