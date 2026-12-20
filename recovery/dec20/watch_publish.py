"""Poll from the authenticated machine until the server's bounded queue and packer exit."""
import subprocess
import sys
import time
from pathlib import Path

command=[sys.executable,str(Path(__file__).with_name('publish.py')),*sys.argv[1:]]
idle=0
for _ in range(240):
    result=subprocess.run(command,stdout=subprocess.PIPE,text=True)
    print(result.stdout,flush=True)
    idle=idle+1 if result.returncode==0 and 'CAMPAIGN_IDLE' in result.stdout else 0
    if idle>=2:
        break
    time.sleep(60)
