"""Build Galbot skill snapshots from pinned public sources without retaining raw videos twice."""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib, io, json, os, shutil, sys, tarfile, tempfile, time
import h5py
import numpy as np
import pandas as pd
import requests
from huggingface_hub import HfApi

ROOT = Path('/workspace/hero')
OUT = ROOT/'training/snapshots'
OUT.mkdir(exist_ok=True, parents=True)
REPO = 'HYHero/ecm2027-seed13'
OLD = '936e9f0908d7304b2e64fd1d8951ef76183d213a'
NEW = '903462020'
PREFIX = 'augmentation/seed006'
TEXT = {'pick_sponge':'Pick up the sponge.', 'set_down_sponge':'Place the sponge on the table.',
        'wipe_floor':'Wipe the bottom of the chamber with the sponge.',
        'wipe_left_back_right':'Wipe the left, back, and right walls with the sponge.',
        'wipe_front':'Wipe the front wall with the sponge.'}
API = HfApi(token=False)
current = API.repo_info(REPO, repo_type='dataset', revision='augmentation-seed-006').sha
assert current.startswith(NEW)
NEW=current
def url(rev, path):
    return f'https://huggingface.co/datasets/{REPO}/resolve/{rev}/{path}'
def fetch(rev,path,headers=None):
    for i in range(5):
        try:
            r=requests.get(url(rev,path),headers=headers,timeout=(20,180))
            r.raise_for_status()
            if headers and r.status_code!=206:raise ValueError('range unavailable')
            return r.content
        except Exception:
            if i==4:raise
            time.sleep(max(2**i,65 if getattr(locals().get('r'),'status_code',0)==429 else 0))
def catalog(split):
    result={}
    for v in API.list_repo_tree(REPO, path_in_repo=f'{PREFIX}/{split}', recursive=True,revision=OLD,repo_type='dataset'):
        if getattr(v,'lfs',None):
            result[v.path]=dict(sha=v.lfs.sha256,size=v.size)
    return result
def atomic(path,obj):
    tmp=path.with_suffix('.%d.next'%os.getpid());tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)
def sha(data):return hashlib.sha256(data).hexdigest()
def load_reports():
    folder=OUT/'reports';folder.mkdir(exist_ok=True)
    paths=[p.path for p in API.list_repo_tree(REPO,path_in_repo=PREFIX+'/campaign1220/reports',revision=NEW,repo_type='dataset') if p.path.endswith('.json')]
    def get(p):
        f=folder/Path(p).name
        if not f.exists():atomic(f,requests.get('https://huggingface.co/datasets/'+REPO+'/raw/'+NEW+'/'+p,timeout=45).json())
        return json.loads(f.read_text())
    with ThreadPoolExecutor(6) as workers:return list(workers.map(get,paths))
def balanced(rows):
    groups=defaultdict(list)
    for r in sorted(rows,key=lambda x:x['sha']):groups[r['layout']].append(r)
    return [v[i] for i in range(max(map(len,groups.values()),default=0)) for v in groups.values() if i<len(v)]
def select(skill,inventory,reports):
    allowed=json.loads((ROOT/'team/recovery/dec20/day21-baseline.json').read_text()).get(skill,{})
    found={'train':{},'validation':{}}
    for r in reports:
        m=r['manifest']
        if not m.get('unique_candidate') or m['skill']!=skill:continue
        ep=m['episodes'][0]; split=ep['split'];s=ep['sha256']
        found[split][s]=dict(sha=s,layout=ep['layout'],report=m['rollout_id'],condition=ep['condition'])
    for split in found:
        for path,entry in inventory[split].items():
            if not path.endswith('.h5') or '/wall_faces/' in path:continue
            s=entry['sha']
            if skill in ('set_down_sponge','wipe_floor','wipe_left_back_right'):
                eligible=split=='train' and allowed.get(s)=='train'
            elif skill=='pick_sponge':eligible='/wave5/sponge_small/' in path
            else:eligible='/diverse_campaign/raw/' in path and '__wipe_front' in path
            if not eligible or s in found[split]:continue
            folder=path.split('/')[-2];layout=folder.split('__')[0]
            if layout=='floor':layout='nominal'
            found[split][s]=dict(sha=s,raw=path,layout=layout,condition={'source_path':path})
    assert not (set(found['train']) & set(found['validation']))
    if skill=='set_down_sponge':
        for name in ('set_down_sponge_resume17','set_down_sponge_resume18'):
            prefix=f'{PREFIX}/train/training/datasets/{name}'
            for ep in json.loads(fetch(OLD,prefix+'/conversion_manifest.json')):
                s=ep['sha256'];split=ep['split']
                if split=='train' and allowed.get(s)=='train' and s not in found[split]:
                    found[split][s]=dict(sha=s,layout=ep['layout'],converted=prefix,episode=ep,condition=ep['condition'])
    if skill=='wipe_front' and len(found['validation'])<5:
        reserve='train_c'
        for k,r in list(found['train'].items()):
            if r['layout']==reserve:found['validation'][k]=found['train'].pop(k)
    result={s:balanced(v.values())[:100 if s=='train' else 5] for s,v in found.items()}
    if len(result['train'])<100 or len(result['validation'])<5:raise ValueError((skill,{k:len(v) for k,v in result.items()}))
    return result
def tail_files(row):
    j=json.loads((OUT/'reports'/(row['report']+'.json')).read_text());m=j['manifest']
    wanted={k:v for k,v in m['files'].items() if k.startswith('lerobot/')}
    size=j['archive']['bytes']
    offset=max(0, (size-sum(x['bytes'] for x in wanted.values())-1024*1024)//512*512)
    data=fetch(NEW,PREFIX+'/campaign1220/rollouts/'+m['rollout_id']+'.tar',{'Range':f'bytes={offset}-{size-1}'})
    recovered={}
    for n in range(0,len(data)-512,512):
        if not data[n:n+8]==b'lerobot/':continue
        try: member=tarfile.TarInfo.frombuf(data[n:n+512],'utf-8','strict')
        except tarfile.HeaderError:continue
        if member.name not in wanted:continue
        content=data[n+512:n+512+member.size]
        assert sha(content)==wanted[member.name]['sha256']
        recovered[member.name]=content
    if set(wanted)!=set(recovered):raise RuntimeError(('missing members',set(wanted)-set(recovered)))
    return m,recovered
def build(skill):
    target=OUT/skill
    if (target/'ready.json').exists():return
    target.mkdir(exist_ok=True);plan=select(skill,inventory,reports);atomic(target/'sources.json',plan)
    src=ROOT/'team/augmentation-seed006/diverse_campaign/prepare_groot.py'
    os.environ['HERO_SKILL']=skill
    code=src.read_text().split("journal=OUT/")[0]
    code=code.replace("OUT=Path('/workspace/hero/training/datasets')/(SKILL+'_round1')","OUT=Path("+repr(str(target))+")")
    code=code.replace("json.loads(h.attrs['joint_names'])", "(json.loads(h.attrs['joint_names']) if 'joint_names' in h.attrs else official_names)")
    official_names=json.loads((ROOT/'training/scene.json').read_text())['robot_joint_names'];assert len(official_names)==77
    scope={'__file__':str(src),'official_names':official_names};exec(compile(code,str(src),'exec'),scope);scope.update(BASE=ROOT,TASK=TEXT[skill])
    def stage(r):
        if 'raw' not in r:return None
        stagefile=ROOT/'tmp'/(r['sha']+'.h5')
        if not stagefile.exists():
            data=fetch(OLD,r['raw']);assert sha(data)==r['sha']
            stagefile.write_bytes(data)
        return stagefile
    for split,rows in plan.items():
        dest=target/split; journal=target/(split+'.json')
        records=json.loads(journal.read_text()) if journal.exists() else []
        completed={r['sha256'] for r in records}
        for n,r in enumerate(rows):
            if r['sha'] in completed:continue
            if shutil.disk_usage(ROOT).free<10*2**30:raise RuntimeError('low workspace disk')
            if 'raw' in r:
                local=stage(r)
                with h5py.File(local) as h:groups=['data/'+k for k in sorted(h['data'])]
                for group in groups:
                    rec=scope['export'](local,dict(split=split,sha256=r['sha'],layout=r['layout'],condition=r['condition']),records,group)
                    rec['source']=r['raw'];records.append(rec)
                local.unlink()
            else:
                if 'converted' in r:
                    ep=r['episode'];i=ep['episode_index'];m={'episodes':[ep]};files={}
                    paths=[f'data/chunk-000/episode_{i:06d}.parquet']+[f'videos/chunk-000/observation.images.{c}/episode_{i:06d}.mp4' for c in ep['camera_shapes']]
                    for rel in paths:
                        path=r['converted']+'/'+split+'/'+rel
                        b=fetch(OLD,path);assert sha(b)==inventory[split][path]['sha'];files['lerobot/'+split+'/'+rel]=b
                else:m,files=tail_files(r)
                for orig in m['episodes']:
                    old=orig['episode_index'];new=len(records);first=sum(v['frames'] for v in records)
                    for path,data in files.items():
                        rel=path.split('/',2)[2]
                        if '/episode_%06d.'%old not in rel:continue
                        out=dest/rel.replace('episode_%06d.'%old,'episode_%06d.'%new)
                        out.parent.mkdir(parents=True,exist_ok=True)
                        if out.suffix=='.parquet':
                            df=pd.read_parquet(io.BytesIO(data));assert len(df)==orig['frames']
                            df['index']=np.arange(first,first+len(df),dtype='i8');df['episode_index']=np.int64(new)
                            df.to_parquet(out,index=False)
                        else:out.write_bytes(data)
                    records.append(dict(orig,episode_index=new))
            atomic(journal,records);print(skill,split,n+1,'/',len(rows),flush=True)
        scope['metadata'](dest,records)
        info=dest/'meta/info.json';j=json.loads(info.read_text());j['splits']={split:f'0:{len(records)}'};atomic(info,j)
    atomic(target/'ready.json',{k:len(v) for k,v in plan.items()})
inventory={k:catalog(k) for k in ('train','validation')}
reports=[json.loads(p.read_text()) for p in (OUT/'reports').glob('*.json')] if sys.argv[1] not in ('pick_sponge','wipe_front') else []
for skill in sys.argv[1:]:build(skill)
