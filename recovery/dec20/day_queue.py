"""Keep five single-environment workers fed by the remaining per-skill quotas."""
import fcntl
import json
import os
import random
import shutil
import signal
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path('/workspace/hero')
C=ROOT/'campaign1220'
DAY=C/'day21'
RUNS=DAY/'runs'
CODE=Path(__file__).resolve().parent
P=ROOT/'augmentation/seed006_pilot'
RAW=P/'diverse_campaign/raw'
JOBS=ROOT/'seed_full/revision06/jobs'
WALL='wipe_left_back_right'
FLOOR='wipe_floor'
PLACE='set_down_sponge'
SHORT={WALL:'wall',FLOOR:'floor',PLACE:'place'}
QUOTAS={'train':100,'validation':5}
MIDNIGHT='2026-12-22T00:00:00+09:00'
pack_proc=None


def read(path):
    return json.loads(path.read_text())


def save(path,value):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)


def worker_processes():
    found={}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            cmd=(proc/'cmdline').read_bytes().split(b'\0')
            if str(ROOT/'seed_full/revision06/server.py').encode() not in cmd:
                continue
            values=(proc/'environ').read_bytes().split(b'\0')
            q=next(x[15:].decode() for x in values if x.startswith(b'HERO_JOB_QUEUE='))
            found[q]=int(proc.name)
        except (OSError,StopIteration):
            continue
    return found


def inventory():
    baseline=read(DAY/'baseline.json')
    counts=Counter()
    seen=set()
    for skill,hashes in baseline.items():
        for sha,split in hashes.items():
            # The handoff budget includes 79 training donors for set-down.
            # Independently reserve five fresh validation cases in this cohort.
            if skill==PLACE and split=='validation':
                continue
            seen.add((skill,sha))
            counts[skill,split]+=1
    physics=Counter()
    outcomes={}
    for path in RAW.glob('*_c1220*/case_*.json'):
        r=read(path)
        if 'control' in path.parent.name:
            continue
        uid=path.parent.name+'_'+path.stem
        split='validation' if r.get('split')=='validation' else 'train'
        outcomes[uid]=r['accepted']
        if r['accepted']:
            physics[r['skill'],split]+=1
    for journal in C.glob('floor*/results.jsonl'):
        audit=journal.parent/'reopened_clips.json'
        reopened={v['file'] for v in read(audit)} if audit.exists() else set()
        for line in journal.read_text().splitlines():
            try:
                r=json.loads(line)
            except json.JSONDecodeError:
                continue
            if 'control' in r['name']:
                continue
            outcomes[r['name']]=r['accepted']
            if r['accepted'] and r['name']+'.h5' in reopened:
                physics[FLOOR,r.get('split','train')]+=1
    packed=Counter()
    delivered=Counter()
    for p in (C/'delivery').glob('*.json'):
        receipt=read(p)
        if not receipt['accepted'] or receipt['control']:
            continue
        m=read(p.with_suffix('')/'manifest.json')
        k=(m['skill'],m['files']['raw.h5']['sha256'])
        if k in seen or not m.get('episodes'):
            continue
        seen.add(k)
        split=m['episodes'][0]['split']
        key=(m['skill'],split)
        counts[key]+=1
        packed[key]+=1
        proof=C/'cleanup'/p.name
        if proof.exists() and read(proof).get('status')=='cleaned':
            delivered[key]+=1
    return counts,packed,delivered,physics,outcomes


def make_plan(n,skill,split,size,previous):
    rng=random.Random(20261221*100000+n)
    batch=f'{SHORT[skill]}_day{n:06d}'
    val=split=='validation'
    layout='nominal' if skill==FLOOR else 'holdout_g' if val else 'train_d'
    cap=3.
    donor=31013
    # Favor replicated settings while testing nearby corrections. If one recipe
    # keeps failing, change one approach rather than dropping any QA criterion.
    history=[p for p in previous if p['skill']==skill and p['split']==split]
    if skill==WALL and history:
        finished=[p for p in history if p['status']=='finished']
        alternatives=[(31013,3.),(31013,4.5),(31204,3.),(40008,3.),(20103,3.),(31013,6.)]
        if len(history)%4==3 or (len(finished)>=3 and not any(p['accepted'] for p in finished[-3:])):
            def score(recipe):
                rows=[p for p in finished if (p['donor'],p['cap_mm'])==recipe]
                return rng.betavariate(1+sum(p['accepted'] for p in rows),
                                       2+sum(len(p['cases'])-p['accepted'] for p in rows))
            donor,cap=max(alternatives,key=score)
        if not val and len(history)%5==4:
            layout='train_c'
    if skill==PLACE and len(history)%4==3 and not val:
        layout='train_c'
    cases=[]
    for i in range(size):
        case=32100000+10*n+i
        if skill==FLOOR:
            y=rng.uniform(1.7,3.8) if val else rng.uniform(-1.6,1.6)
            sponge=[round(rng.uniform(-2.8,2.8)*.001,8),round(y*.001,8),
                    round(rng.uniform(1.6,2.8) if val else rng.uniform(-.7,.7),5)]
            cases.append(dict(name=batch+'_'+str(i),case=case,sponge=sponge,depth_m=.003,split=split))
        else:
            # Each planned case has a new physical docking condition.
            center=[-11.88132,-.81226,-.00114] if skill==WALL else [.18,0.,.14]
            recent=[p for p in history if p.get('good_variants')]
            if recent and rng.random()<.6:
                center=rng.choice(rng.choice(recent[-6:])['good_variants'])
            widths=[.36,.29,.019] if skill==WALL else [.8,.65,.11]
            v=[round(a+rng.uniform(-w,w),6) for a,w in zip(center,widths)]
            cases.append(dict(case=case,variant=v))
    return dict(batch=batch,skill=skill,split=split,layout=layout,donor=donor,cap_mm=cap,
                cases=cases,created=time.time())


def launch(p,attempt=1):
    batch=p['batch'];phase={WALL:'wall_bank_day',FLOOR:'floor_day',PLACE:'setdown_day'}[p['skill']]
    qname='c1220'+batch.replace('_','');q=JOBS/qname
    q.mkdir(parents=True,exist_ok=True)
    if attempt>1:
        for name in ('stop','10work.running','10work.done','10work.failed','99stop.running','99stop.done','99stop.failed'):
            old=q/name
            if old.exists():
                old.replace(q/(name+f'.attempt{attempt-1}'))
    plan=DAY/(batch+'.json')
    variants=DAY/(batch+'-cases.json')
    save(plan,p);save(variants,p['cases'])
    (q/'10work.py').write_text(f"import runpy\nrunpy.run_path({str(CODE/'work.py')!r},init_globals=dict(env=env,raw=raw,task=task))")
    (q/'99stop.py').write_text("(queue/'stop').touch()")
    config=ROOT/'chamber.json' if p['layout']=='nominal' else P/'wave5'/p['layout']/'chamber.json'
    launcher=(ROOT/'seed_full/revision06/server.sh').read_text().replace('"$HERO/chamber.json"',str(config))
    env=dict(os.environ,HERO_PHASE=phase,HERO_LAYOUT=p['layout'],HERO_SKILL=p['skill'],HERO_OUT_TAG='_'+qname,
             HERO_JOB_QUEUE=qname,HERO_CASE_PLAN=str(variants),HERO_DAY_PLAN=str(plan),HERO_TARGET=str(len(p['cases'])))
    save(RUNS/(batch+'.json'),{batch:dict(status='starting',queue=qname,started=time.time(),attempt=attempt)})
    with (ROOT/'logs'/(qname+'.log')).open('ab') as log:
        proc=subprocess.Popen(['bash','-c',launcher],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(RUNS/(batch+'.json'),{batch:dict(status='running',queue=qname,started=time.time(),pid=proc.pid,attempt=attempt)})


def collect_states(live,outcomes):
    reserved=Counter();lanes=Counter();plans=[];starting=0
    for path in sorted(RUNS.glob('*.json')):
        batch=path.stem
        p=read(DAY/(batch+'.json'))
        state=read(path)[batch];queue=state['queue'];q=JOBS/queue
        key=(p['skill'],p['split'])
        uids=[r.get('name') or f"{p['layout']}__{p['skill']}_{queue}_case_{r['case']}" for r in p['cases']]
        if state['status'] in ('running','starting'):
            active=queue in live
            if not active and not (q/'10work.done').exists() and time.time()-state['started']<120:
                starting+=1;active=True
            if active:
                lanes[key[0]]+=1
                reserved[key]+=sum(uid not in outcomes for uid in uids)
                if p['skill']==FLOOR and not (C/batch/'reopened_clips.json').exists():
                    reserved[key]+=sum(outcomes.get(uid) is True for uid in uids)
                # Kill only our own process group after no filesystem progress for 40 min.
                if queue in live and time.time()-state['started']>2400:
                    recent=[(ROOT/'logs'/(queue+'.log')).stat().st_mtime]
                    folder=C/batch if p['skill']==FLOOR else RAW/f"{p['layout']}__{p['skill']}_{queue}"
                    recent.extend(f.stat().st_mtime for f in folder.glob('*') if f.exists())
                    pid=live[queue]
                    if time.time()-max(recent)>2400 and os.getpgid(pid)==pid:
                        os.killpg(pid,signal.SIGTERM)
            else:
                state['status']='finished' if (q/'10work.done').exists() and all(uid in outcomes for uid in uids) else 'error'
                state['ended']=time.time()
                state['accepted']=sum(bool(outcomes.get(uid)) for uid in uids)
                state['good_variants']=[r['variant'] for r,uid in zip(p['cases'],uids) if 'variant' in r and outcomes.get(uid)]
                save(path,{batch:state})
                if state['status']=='error' and state.get('attempt',1)<3 and shutil.disk_usage(ROOT).free>22*2**30:
                    launch(p,state.get('attempt',1)+1)
                    starting+=1
                    lanes[p['skill']]+=1
                    reserved[key]+=sum(uid not in outcomes for uid in uids)
        plans.append(dict(p,**{k:state[k] for k in ['accepted','good_variants','status'] if k in state}))
    return reserved,lanes,plans,starting


def tick():
    global pack_proc
    live=worker_processes()
    counts,packed,delivered,physics,outcomes=inventory()
    reserved,lanes,plans,starting=collect_states(live,outcomes)
    # Pilot workers launched before this supervisor also occupy GPU slots.
    for q in live:
        if 'day' not in q:
            skill=WALL if 'wall' in q else FLOOR if 'floor' in q else PLACE
            lanes[skill]+=1
    keys=[(k,s) for k in SHORT for s in QUOTAS]
    gaps={k:max(0,QUOTAS[k[1]]-counts[k]) for k in keys}
    free=shutil.disk_usage(ROOT).free/2**30
    vram_free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    status=dict(time=datetime.now(timezone.utc).isoformat(),min_service_until=MIDNIGHT,workers=list(live),
                free_gib=round(free,1),gpu_free_mib=vram_free,skills={})
    for skill in SHORT:
        status['skills'][skill]={s:dict(qualified=counts[skill,s],remaining=gaps[skill,s],
                                      day_and_pilot_packed=packed[skill,s],remote_checked=delivered[skill,s],
                                      physics=physics[skill,s]) for s in QUOTAS}
    if pack_proc is None or pack_proc.poll() is not None:
        with (ROOT/'logs/c1220daypack.log').open('ab') as log:
            pack_proc=subprocess.Popen([str(ROOT/'tools/qa/bin/python'),str(CODE/'pack.py')],stdout=log,stderr=subprocess.STDOUT)
    can={k:max(0,gaps[k]-reserved[k]-max(0,physics[k]-packed[k])) for k in keys}
    # One launch per tick allows the RTX allocation to become visible before the next.
    if any(can.values()) and len(live)+starting<5 and free>22 and vram_free>5100:
        candidates=[skill for skill in SHORT if any(can[skill,s] for s in QUOTAS)]
        def priority(skill):
            gap=sum(gaps[skill,s] for s in QUOTAS)
            return (lanes[skill]==0,gap/(lanes[skill]+1)**2)
        skill=max(candidates,key=priority)
        n=1+max([int(p['batch'].split('day')[-1]) for p in plans],default=0)
        attempts=sum(1 for p in plans if p['skill']==skill)
        split='validation' if can[skill,'validation'] and (not can[skill,'train'] or attempts%5==2) else 'train'
        size=min(3 if skill==WALL else 4,can[skill,split])
        p=make_plan(n,skill,split,size,plans)
        launch(p)
        status['launched']=p['batch']
        print('launch',p['batch'],skill,split,size,flush=True)
    status['complete']=not any(gaps.values()) and all(delivered[k]>=packed[k] for k in keys)
    save(DAY/'status.json',status)
    return status['complete'] and not live and time.time()>=datetime.fromisoformat(MIDNIGHT).timestamp()


if __name__=='__main__':
    RUNS.mkdir(parents=True,exist_ok=True)
    lock=(DAY/'scheduler.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while (DAY/'enabled').exists():
        try:
            if tick():
                break
        except Exception:
            import traceback
            traceback.print_exc()
        time.sleep(20)
