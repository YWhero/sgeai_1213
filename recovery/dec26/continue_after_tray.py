"""Continue a validated prefix through the downstream scenario under the same control mode."""
import json,os,subprocess,sys,time
from pathlib import Path
if len(sys.argv)==4 and sys.argv[1]=='--reconnect':
    # Run on the laptop. Never provision an instance or send authentication tokens.
    remote="""
import os,json,pathlib,subprocess
root=pathlib.Path('/workspace/hero')
if not (root/'training/seed/sponge-camera.json').is_file() or 'short_dock_clear' not in (root/'training/docking.py').read_text():
    raise SystemExit('workspace needs restoration first')
live=set()
for proc in pathlib.Path('/proc').glob('[0-9]*'):
    try:
        args=(proc/'cmdline').read_bytes().split(bytes([0]))
        if b'training/run_linked.sh' not in args or b'dock-control' not in args:continue
        for entry in (proc/'environ').read_bytes().split(bytes([0])):
            if entry.startswith(b'ECM_RUN_TAG='):live.add(entry.decode().split('=',1)[1])
    except (OSError,UnicodeError):continue
for seed,port,tag in [(42,50001,'dock-through-grasp-wipe-42'),(45,50000,'dock-through-short-transfer45')]:
    run=root/'results'/tag
    if tag in live or any(run.glob('episodes/**/score.json')):
        print(tag,'running' if tag in live else 'finished');continue
    if run.exists():tag+='-reconnect'
    dest=root/'results'/tag
    if tag in live or dest.exists():print(tag,'already scheduled or recorded');continue
    aligned=str(int(seed==45))
    env=dict(os.environ,ECM_RUN_TAG=tag,ECM_CASE_SEED=str(seed),ECM_DOCK_PORT=str(port),
             ECM_LOAD_BRAKE=aligned,ECM_ALIGNED_DOCK=aligned,ECM_WRIST_SUPPORT=aligned,
             ECM_GRASP_EVIDENCE='1',ECM_POST_TRAY='1',ECM_SPONGE_RGB='1',ECM_SPONGE_WRIST='1',
             ECM_WIPE_STROKE='1',ECM_GRASP_RETARGET='1')
    with (root/'logs'/(tag+'-reconnect.log')).open('ab') as log:
        subprocess.Popen(['bash','training/run_linked.sh','dock-control'],cwd=root,env=env,stdin=subprocess.DEVNULL,
                         stdout=log,stderr=log,start_new_session=True)
    print(tag,'queued')
"""
    endpoint,port=sys.argv[2:]
    while True:
        try:
            checked=subprocess.run(['ssh','-T','-a','-o','StrictHostKeyChecking=yes','-o','BatchMode=yes','-o','ClearAllForwardings=yes','-o','ConnectTimeout=12','-p',port,endpoint,
                'cd /workspace/hero && flock -n training/reconnect-check.lock python3 -'],input=remote,text=True,timeout=60)
            if checked.returncode==0:break
        except (OSError,subprocess.TimeoutExpired) as exc:print(type(exc).__name__,flush=True)
        time.sleep(180)
    sys.exit(0)
root=Path('/workspace/hero')
since=time.monotonic()
while True:
    good=[]
    for d in (root/'results').glob('dock-*'):
        report=d/'carry-report.json';config=d/'experiment.json'
        if not report.exists() or not config.exists() or d.name.startswith('dock-through-'):continue
        try:r=json.loads(report.read_text());env=json.loads(config.read_text())
        except (ValueError,OSError):continue
        if d.name.startswith(('dock-evidence','dock-correction','dock-load-brake','dock-ablation')) and 'ECM_GRASP_EVIDENCE' not in env:continue
        if r.get('tray_credit') and r.get('post_release_stable') and r.get('peak_lift_m',0)>.20:
            good.append((env.get('ECM_CASE_SEED')!='42',env.get('ECM_EXTRACT_ADAPTER')=='1' or env.get('ECM_PARTS_PHASE')=='1',d.name,env))
    if good and (any(g[0] for g in good) or time.monotonic()-since>900):
        _,_,name,overrides=max(good,key=lambda g:g[:3]);break
    if time.monotonic()-since>1200:
        known=root/'results/dock-carry-reconnect42/carry-report.json'
        if known.exists() and json.loads(known.read_text()).get('post_release_stable'):
            name='dock-carry-reconnect42';overrides={'ECM_CASE_SEED':'42'};break
    time.sleep(30)
env=dict(os.environ)
env.update(overrides)
env.update(ECM_RUN_TAG='dock-through-'+name[5:],ECM_CARRY_ONLY='0',ECM_DOCK_PORT='50001',ECM_CAPTURE_EXTRACT='0')
print('continuing',name,flush=True)
subprocess.run(['bash','training/run_linked.sh','dock-control'],cwd=root,env=env,check=True)
