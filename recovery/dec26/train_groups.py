"""Run short group pilots first, then train each frozen 100-per-skill snapshot."""
import json,os,subprocess,time,shutil,sys
from pathlib import Path
R=Path('/workspace/hero');T=R/'training';S=T/'snapshots';P=T/'Isaac-GR00T/.venv/bin/python'
groups={'sponge':['pick_sponge','set_down_sponge'],'wipe':['wipe_floor','wipe_left_back_right','wipe_front']}
tasks={'pick_sponge':'Pick up the sponge.','set_down_sponge':'Place the sponge on the table.','wipe_floor':'Wipe the bottom of the chamber with the sponge.','wipe_left_back_right':'Wipe the left, back, and right walls with the sponge.','wipe_front':'Wipe the front wall with the sponge.'}
def pilot(skill):
    target=T/'pilots'/skill
    if (target/'meta/info.json').exists():return target
    import pandas
    journal=S/skill/'train.json'
    if not journal.exists():return
    rows=json.loads(journal.read_text())
    if len(set(r['sha256'] for r in rows))<8:return
    hashes=list(dict.fromkeys(r['sha256'] for r in rows))[:8]
    rows=[r for r in rows if r['sha256'] in hashes]
    src=R/'team/augmentation-seed006/diverse_campaign/prepare_groot.py'
    code=src.read_text().split('journal=OUT/')[0].replace("OUT=Path('/workspace/hero/training/datasets')/(SKILL+'_round1')",'OUT=Path('+repr(str(target))+')')
    os.environ['HERO_SKILL']=skill
    scope={'__file__':str(src)};exec(compile(code,str(src),'exec'),scope);scope['TASK']=tasks[skill]
    for row in rows:
        idx=row['episode_index']
        for path in (S/skill/'train').glob('**/episode_%06d.*'%idx):
            out=target/path.relative_to(S/skill/'train');out.parent.mkdir(exist_ok=True,parents=True)
            if not out.exists():os.link(path,out)
    scope['metadata'](target,rows)
    return target
queue=[(name,stage) for stage in ('pilot','full') for name in groups]
while queue:
    started=False
    for name,stage in queue.copy():
        tag=f'{name}-{stage}';out=T/'runs'/tag
        if (out/'done.json').exists():queue.remove((name,stage));continue
        if stage=='full' and not all((T/'runs'/(g+'-pilot')/'done.json').exists() for g in groups):continue
        datasets=[pilot(s) if stage=='pilot' else S/s/'train' if (S/s/'ready.json').exists() else None for s in groups[name]]
        if not all(datasets):continue
        if shutil.disk_usage(T).free<25*2**30:continue
        out.mkdir(exist_ok=True,parents=True)
        steps=100 if stage=='pilot' else 2000
        cmd=[str(P),str(T/'launch24.py'),'--base-model-path',str(T/'models/GR00T-N1.7-3B-local'),'--dataset-path',os.pathsep.join(map(str,datasets)),'--embodiment-tag','new_embodiment','--modality-config-path',str(T/'galbot24.py'),'--output-dir',str(out),'--num-gpus','1','--global-batch-size','2','--gradient-accumulation-steps','2','--max-steps',str(steps),'--save-steps',str(steps),'--save-total-limit','1','--save-only-model','--dataloader-num-workers','2','--shard-size','256','--num-shards-per-epoch','100','--episode-sampling-rate','1.0','--no-use-wandb']
        print('START',tag,flush=True)
        with (R/'logs'/(tag+'.log')).open('ab') as log:
            rc=subprocess.call(cmd,cwd=T/'Isaac-GR00T',stdout=log,stderr=subprocess.STDOUT)
        if rc:raise SystemExit(f'{tag} failed, rc={rc}')
        (out/'done.json').write_text(json.dumps(dict(steps=steps,datasets=list(map(str,datasets)))))
        queue.remove((name,stage));started=True;break
    if not started:time.sleep(20)
