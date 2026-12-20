"""Create immutable, per-rollout handoffs after the originating QA journal closes."""
import fcntl
import hashlib
import json
import os
import tarfile
from pathlib import Path

import h5py

root = Path('/workspace/hero')
c = root/'campaign1220'
raw = root/'augmentation/seed006_pilot/diverse_campaign'
deliver = c/'delivery'
deliver.mkdir(exist_ok=True)
pack_lock=(deliver/'pack.lock').open('a')
fcntl.flock(pack_lock,fcntl.LOCK_EX)
tasks = {'wipe_left_back_right':'Wipe the left, back, and right walls with the sponge.',
         'wipe_floor':'Wipe the bottom of the chamber with the sponge.',
         'set_down_sponge':'Place the sponge on the table.'}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def bundle(uid, skill, control, report, path, accepted):
    receipt = deliver/(uid+'.json')
    if receipt.exists():
        return
    directory = deliver/uid
    directory.mkdir(exist_ok=True)
    files = {}
    if report.get('face_archive'):
        diagnostic = (raw/report['face_archive']).resolve()
        assert diagnostic.is_relative_to(raw/'wall_faces') and diagnostic.is_file()
        files['wall_faces_and_trace.h5'] = diagnostic
    row = dict(rollout_id=uid,skill=skill,source=report.get('source','seed_006'),control=control,
               unique_candidate=bool(accepted and not control),instruction=tasks[skill],
               physical_and_file_pass=accepted,horizon=24,report=report)
    if accepted:
        sha=digest(path)
        if report.get('sha256'):
            assert report['sha256']==sha
        files['raw.h5']=path
        with h5py.File(path) as h:
            groups=['data/'+g for g in h['data']]
        if not control:
            # The downstream snapshot builder groups provenance and allocates held-out cohorts.
            # This package exposes candidate training episodes only.
            src=raw/'prepare_groot.py'
            os.environ['HERO_SKILL']=skill
            code=src.read_text().split("journal=OUT/")[0]
            code=code.replace("OUT=Path('/workspace/hero/training/datasets')/(SKILL+'_round1')",
                              "OUT=Path("+repr(str(directory/'lerobot'))+")")
            scope=dict(__file__=str(src))
            exec(compile(code,str(src),'exec'),scope)
            scope.update(BASE=root,TASK=tasks[skill])
            split='validation' if report.get('split')=='validation' else 'train'
            unit=dict(split=split,sha256=sha,layout=report.get('layout','nominal'),
                      condition=report.get('condition',{k:report.get(k,0) for k in ('sponge_dx_m','sponge_dy_m','sponge_yaw_deg')}))
            records=[]
            for g in groups:
                records.append(scope['export'](path,unit,records,g))
            target=directory/'lerobot'/split
            scope['metadata'](target,records)
            if split=='validation':
                info=target/'meta/info.json'
                data=json.loads(info.read_text())
                data['splits']={split:data['splits']['train']}
                info.write_text(json.dumps(data,indent=2))
            row['episodes']=records
            files.update({f.relative_to(directory).as_posix():f for f in (directory/'lerobot').rglob('*') if f.is_file() and f.suffix!='.lock'})
    row['files']={k:dict(bytes=v.stat().st_size,sha256=digest(v)) for k,v in files.items()}
    meta=directory/'manifest.json'
    meta.write_text(json.dumps(row,indent=2))
    files['manifest.json']=meta
    tar=deliver/(uid+'.tar')
    with tarfile.open(tar.with_suffix('.partial'),'w') as out:
        for name,f in files.items():
            out.add(f,arcname=name)
    tar.with_suffix('.partial').replace(tar)
    temp=receipt.with_suffix('.pending')
    temp.write_text(json.dumps(dict(rollout_id=uid,accepted=accepted,control=control,
                                    sha256=digest(tar),bytes=tar.stat().st_size),indent=2))
    temp.replace(receipt)


for report in sorted((raw/'raw').glob('*_c1220*/case_*.json')):
    row=json.loads(report.read_text())
    uid=report.parent.name+'_'+report.stem
    bundle(uid,row['skill'],'control' in uid,row,report.with_suffix('.h5'),row['accepted'])
for floor in [c/'floor',*sorted(c.glob('floor_[ab][0-2]')),*sorted(c.glob('floor_day[0-9]*'))]:
    if not (floor/'reopened_clips.json').exists():
        continue
    reopened={v['file'] for v in json.loads((floor/'reopened_clips.json').read_text())}
    for line in (floor/'results.jsonl').read_text().splitlines():
        row=json.loads(line)
        k=row['name']
        if row['accepted'] and k+'.h5' not in reopened:
            continue
        bundle(k,'wipe_floor','control' in k,row,floor/(k+'.h5'),row['accepted'])
