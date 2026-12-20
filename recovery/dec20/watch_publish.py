"""Poll from the authenticated machine until the server's bounded queue and packer exit."""
import subprocess
import sys
import time
import os
import ctypes
from pathlib import Path

command=[sys.executable,str(Path(__file__).with_name('publish.py')),*sys.argv[1:]]
idle=0
if os.name=='nt':
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
try:
    while True:
        try:
            result=subprocess.run(command,stdout=subprocess.PIPE,text=True,timeout=5400)
            print(result.stdout,flush=True)
            idle=idle+1 if result.returncode==0 and 'CAMPAIGN_IDLE' in result.stdout else 0
        except (OSError,subprocess.TimeoutExpired) as exc:
            idle=0
            print('retry',type(exc).__name__,flush=True)
        if idle>=2:
            break
        time.sleep(60)
finally:
    if os.name=='nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
