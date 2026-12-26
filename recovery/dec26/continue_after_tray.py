"""Continue a validated prefix through the downstream scenario under the same control mode."""
import json,os,subprocess,time
from pathlib import Path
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
