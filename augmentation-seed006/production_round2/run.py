"""One resource-aware dispatcher per server, detached from SSH and laptop."""
import fcntl,json,os,shutil,subprocess,time
from pathlib import Path

B=Path(__file__).resolve().parent;P=B.parent;R=Path('/workspace/hero');R6=R/'seed_full/revision06'
locks=[]
for path in [B/'controller.lock',P/'early_campaign/controller.lock',P/'diverse_campaign/controller.lock']:
    lock=path.open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
plan=json.loads((B/'plan.json').read_text());jobs=plan['jobs'];active={};failed={};retries={};last=0.
def folder(j):return P/(j['kind']+'_campaign')/'raw'/((j['layout'] if j['kind']=='early' else j['layout']+'__'+j['skill'])+j['out_tag'])
def atomic(p,value):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.next');t.write_text(json.dumps(value,indent=2));t.replace(p)
def read(p,default):return json.loads(p.read_text()) if p.exists() else default
for j in jobs:
    cfg=P/'wave5'/j['layout']/'chamber.json';c=read(cfg,{})
    assert c.get('device')=='cpu' and c.get('replay_cfgs',{}).get('add_camera_to_observation')
    assert Path(c['layout']).is_file() and (cfg.parent/'scene_check.json').is_file()
pending=[j for j in jobs if not (folder(j)/'done.json').exists()]
converter_python=(R/'training/Isaac-GR00T/.venv/bin/python' if plan['role']=='A' else R/'tools/actenv/bin/python')
converters={};last_converter={};converters_started=False
skills=sorted({j['skill'] for j in jobs})
def spawn_converter(skill):
    kind='early' if skill=='extract_old_part' else 'diverse';d=P/(kind+'_campaign')
    with (B/('convert_'+skill+'.log')).open('ab') as log:
        p=subprocess.Popen([str(converter_python),str(d/'prepare_groot.py')],cwd=R,
            env={**os.environ,'HERO_SKILL':skill},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    converters[skill]=p;last_converter[skill]=time.monotonic()
while pending or active:
    for ident,(j,p) in list(active.items()):
        if p.poll() is not None:
            del active[ident]
            if not (folder(j)/'done.json').exists():
                retries[ident]=retries.get(ident,0)+1
                if retries[ident]<=1:pending.append(j)
                else:failed[ident]=dict(returncode=p.returncode,reason='worker exited before done; see worker.log')
    cg=Path('/sys/fs/cgroup');stats=dict(x.split() for x in (cg/'memory.stat').read_text().splitlines())
    ceiling=(cg/'memory.max').read_text().strip()
    if ceiling=='max':
        mem=dict((x.split(':')[0],int(x.split()[1])*1024) for x in Path('/proc/meminfo').read_text().splitlines())
        available=mem['MemAvailable']
    else:available=int(ceiling)-int((cg/'memory.current').read_text())+int(stats['inactive_file'])
    gpu=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    disk=shutil.disk_usage(B).free
    if pending and len(active)<plan['max_workers'] and available>14*2**30 and gpu>7200 and disk>24*2**30 and time.monotonic()-last>45:
        j=pending.pop(0);d=folder(j);d.mkdir(parents=True,exist_ok=True)
        q=R6/'jobs'/('round2_'+j['id']+'_'+str(time.time_ns()));q.mkdir(parents=True)
        collector=P/(j['kind']+'_campaign')/('extract.py' if j['kind']=='early' else 'collect.py')
        (q/'10collect.py').write_text('import runpy\nrunpy.run_path('+repr(str(collector))+',init_globals=dict(env=env,raw=raw,task=task))\n')
        (q/'99stop.py').write_text("(queue/'stop').touch()\n")
        command=(R6/'server.sh').read_text().replace('"$HERO/chamber.json"',str(P/'wave5'/j['layout']/'chamber.json'))
        options={**os.environ,'HERO_LAYOUT':j['layout'],'HERO_SKILL':j['skill'],'HERO_JOB_QUEUE':q.name,
            'HERO_CASE_PLAN':j['case_plan'],'HERO_OUT_TAG':j['out_tag'],'HERO_TARGET':str(j['target'])}
        with (d/'worker.log').open('ab') as log:
            p=subprocess.Popen(['bash','-c',command],cwd=R,env=options,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        active[j['id']]=(j,p);last=time.monotonic()
    for kind in ('early','diverse'):
        atomic(P/(kind+'_campaign')/'status.json',dict(controller='production_round2',
            active={n:p.pid for n,(j,p) in active.items() if j['kind']==kind},
            pending=[j['id'] for j in pending if j['kind']==kind],failed=failed))
    results={j['id']:read(folder(j)/'done.json',{}) for j in jobs}
    atomic(B/'status.json',dict(role=plan['role'],active={n:p.pid for n,(j,p) in active.items()},
        pending=[j['id'] for j in pending],failed=failed,retries=retries,results=results,
        available_ram_GiB=round(available/2**30,2),free_gpu_MiB=gpu,free_disk_GiB=round(disk/2**30,2),
        phase='collecting' if active else 'waiting for resources' if pending else 'converting final clips'))
    for skill in skills:
        p=converters.get(skill)
        if p is None or (p.poll() is not None and time.monotonic()-last_converter[skill]>60):spawn_converter(skill)
    if pending or active:time.sleep(10)
# Final pass catches clips committed after a converter's last scan.
for skill,p in list(converters.items()):
    p.wait();spawn_converter(skill)
for p in converters.values():p.wait()
state=read(B/'status.json',{});state['phase']='collection complete';state['conversion_returncodes']={s:p.returncode for s,p in converters.items()}
atomic(B/'status.json',state)
