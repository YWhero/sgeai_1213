"""Overlap remote raw reads with the current converters, keeping a bounded lookahead."""
import concurrent.futures,hashlib,json,os,shutil,time
from pathlib import Path
import requests
R=Path('/workspace/hero');S=R/'training/snapshots'
prefix='https://huggingface.co/datasets/HYHero/ecm2027-seed13/resolve/936e9f0908d7304b2e64fd1d8951ef76183d213a/'
def pull(r):
    target=R/'tmp'/(r['sha']+'.h5')
    partial=target.with_suffix('.prefetching')
    if target.exists():return
    try:
        with requests.get(prefix+r['raw'],stream=True,timeout=(20,150)) as res:
            res.raise_for_status();h=hashlib.sha256()
            with partial.open('wb') as f:
                for block in res.iter_content(2**20):f.write(block);h.update(block)
        if h.hexdigest()!=r['sha']:raise ValueError('source digest')
        try:os.link(partial,target)
        except FileExistsError:pass
    finally:partial.unlink(missing_ok=True)
while not all((S/s/'ready.json').exists() for s in ['wipe_floor','wipe_front','set_down_sponge']):
    candidates=[]
    for s in ['wipe_front','wipe_floor','set_down_sponge']:
        p=S/s
        if (p/'ready.json').exists():continue
        options=json.loads((p/'sources.json').read_text())
        for k,rows in options.items():
            j=p/(k+'.json')
            done={r['sha256'] for r in json.loads(j.read_text())} if j.exists() else set()
            todo=[r for r in rows if r['sha'] not in done]
            if todo:
                candidates.extend(r for r in todo[3:10] if 'raw' in r and not (R/'tmp'/(r['sha']+'.h5')).exists());break
    if shutil.disk_usage(R).free>28*2**30:
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for future in [pool.submit(pull,x) for x in candidates]:
                try:future.result()
                except Exception as e:print(type(e).__name__,flush=True)
    time.sleep(4)
