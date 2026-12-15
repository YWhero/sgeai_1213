"""Wait for the current bounded experiment, then run a named detached queue."""
import fcntl
import os
import sys
from pathlib import Path
base=Path(__file__).resolve().parent
with (base/'controller.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
os.execv(sys.executable,[sys.executable,str(base/'launch_trials.py')])
