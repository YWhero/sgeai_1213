import os
from pathlib import Path
import subprocess
import sys
import time
run = Path(sys.argv[1])
client = Path('/proc') / sys.argv[2]
identity = (client / 'stat').read_text().split()[21]
def active():
    try:
        return (client / 'stat').read_text().split()[21] == identity
    except FileNotFoundError:
        return False
out = run / 'simulator-view.mp4'
cmd = ['ffmpeg','-nostdin','-hide_banner','-loglevel','warning','-n','-f','x11grab',
       '-draw_mouse','0','-framerate','15','-video_size','1440x900','-i',os.environ['DISPLAY'],
       '-vf','crop=930:500:54:62','-an','-c:v','libx264','-threads','2','-preset','veryfast',
       '-crf','20','-pix_fmt','yuv420p','-g','30','-movflags','+frag_keyframe+empty_moov+default_base_moof',str(out)]
with subprocess.Popen(cmd) as encoder:
    while active() and encoder.poll() is None:
        time.sleep(2)
    if encoder.poll() is None:
        encoder.send_signal(2)
    encoder.wait()
