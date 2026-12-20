"""Release archived campaign bytes after anonymous verification at an immutable Hub revision."""
import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import tarfile
import time
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path('/workspace/hero')
C = ROOT/'campaign1220'
D = C/'delivery'
RAW = ROOT/'augmentation/seed006_pilot/diverse_campaign'
J = C/'cleanup'
REPO = 'HYHero/ecm2027-seed13'
BRANCH = 'augmentation-seed-006'
PREFIX = 'augmentation/seed006/campaign1220'
api = HfApi(token=False)


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    tmp = path.with_suffix('.next')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def digest(file):
    return hashlib.file_digest(file, 'sha256').hexdigest()


def regular(path):
    return path.resolve() == path and path.is_relative_to(ROOT) and path.is_file()


def open_paths():
    result = set()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        for fd in (proc/'fd').glob('*'):
            try:
                dest = os.readlink(fd)
            except OSError:
                continue
            if dest.startswith(str(ROOT)+'/'):
                result.add(Path(dest))
    return result


def match_hub(entry, size, sha):
    return entry is not None and entry.size == size and entry.lfs and entry.lfs.sha256 == sha


def clean_case(uid, receipt, entries, revision, busy, apply):
    case = D/uid
    report = read(case/'manifest.json')
    tar = D/(uid+'.tar')
    remote = f'{PREFIX}/rollouts/{uid}.tar'
    details = entries.get(f'{PREFIX}/reports/{uid}.json')
    encoded = json.dumps(dict(archive=receipt,manifest=report),indent=2).encode()
    blob = hashlib.sha1(b'blob '+str(len(encoded)).encode()+b'\0'+encoded).hexdigest()
    if not (match_hub(entries.get(remote),receipt['bytes'],receipt['sha256']) and
            details and details.size == len(encoded) and (details.blob_id == blob or
            match_hub(details,len(encoded),hashlib.sha256(encoded).hexdigest()))):
        return 0
    if uid != receipt['rollout_id'] or uid != report['rollout_id']:
        raise ValueError('rollout ID mismatch')
    checks = {}
    for name, meta in report['files'].items():
        if name.startswith('lerobot/') and Path(name).suffix in {'.mp4','.parquet'}:
            if '..' in Path(name).parts:
                raise ValueError('invalid member path')
            checks[case/name] = meta
        elif name in ('raw.h5','wall_faces_and_trace.h5'):
            if report['skill']=='wipe_floor':
                if re.fullmatch(r'floor_day\d+_\d+',uid):
                    folder=C/uid.rsplit('_',1)[0]
                    finished=C/'day21'/'runs'/(folder.name+'.json')
                    phase=folder.name
                elif re.fullmatch(r'floor_[ab][0-2]_[0-3]',uid):
                    folder=C/uid.rsplit('_',1)[0]
                    finished=(C/('floor-'+uid[6]+'.json'))
                    phase=folder.name
                elif uid=='reverse3_control' or re.fullmatch(r'floor_1220_0[0-3]',uid):
                    folder=C/'floor'
                    finished=C/'jobs.json'
                    phase='floor_pilot'
                else:
                    raise ValueError('unknown floor output')
                if read(finished).get(phase,{}).get('status')!='finished':
                    return 0
                path=folder/(uid+'.h5')
            else:
                folder, tail = uid.rsplit('_case_',1)
                if '_c1220' not in folder or not tail.isdigit():
                    raise ValueError('unknown campaign output')
                path=RAW/('raw' if name=='raw.h5' else 'wall_faces')/folder/('case_'+tail+'.h5')
            checks[path]=meta
    if any(p in busy for p in [tar,*checks]):
        return 0
    journal = J/(uid+'.json')
    prior = read(journal) if journal.exists() else {}
    if prior and prior.get('archive_sha256')!=receipt['sha256']:
        raise ValueError('archive changed after verification')
    if not prior:
        if not regular(tar) or tar.stat().st_size!=receipt['bytes']:
            raise ValueError('local archive missing or size mismatch')
        with tar.open('rb') as stream:
            if digest(stream)!=receipt['sha256']:
                raise ValueError('local archive digest mismatch')
        with tarfile.open(tar,'r:') as archive:
            names=archive.getnames()
            if len(names)!=len(set(names)) or set(names)!=set(report['files'])|{'manifest.json'}:
                raise ValueError('archive membership mismatch')
            if json.load(archive.extractfile('manifest.json'))!=report:
                raise ValueError('archive manifest mismatch')
            for name, meta in report['files'].items():
                member=archive.getmember(name)
                if not member.isfile() or member.size!=meta['bytes'] or digest(archive.extractfile(member))!=meta['sha256']:
                    raise ValueError('archive member mismatch')
    paths = {**checks,tar:dict(bytes=receipt['bytes'],sha256=receipt['sha256'])}
    existing = []
    for path, meta in paths.items():
        if prior and not path.exists():
            continue
        if not regular(path) or path.stat().st_size!=meta['bytes']:
            raise ValueError('local copy differs: '+path.name)
        if path!=tar or prior:
            with path.open('rb') as stream:
                if digest(stream)!=meta['sha256']:
                    raise ValueError('local data differs: '+path.name)
        existing.append(path)
    count=sum(p.stat().st_size for p in existing)
    if not apply:
        return count
    if not prior:
        prior=dict(status='verified',revision=revision,archive=remote,archive_sha256=receipt['sha256'],
                   bytes=count,paths=[str(p.relative_to(ROOT)) for p in existing])
        save(journal,prior)
    for path in existing:
        path.unlink()
    prior['status']='cleaned'
    save(journal,prior)
    return count


def cache_files(busy, apply):
    paths=[]
    sysroot=ROOT/'tools/sysroot/usr/lib/x86_64-linux-gnu'
    if (ROOT/'migration/base.ready').is_file():
        for package,lib in [('libglu1-mesa','libGLU.so.1'),('libice6','libICE.so.6'),
                            ('libsm6','libSM.so.6'),('libxt6t64','libXt.so.6')]:
            if (sysroot/lib).is_file():
                paths.extend((ROOT/'tools/debs').glob(package+'_*_amd64.deb'))
    # Pip's regenerable HTTP response pairs, after two idle days.
    http=ROOT/'cache/pip/http-v2'
    for body in http.rglob('*.body'):
        meta=body.with_suffix('')
        if re.fullmatch('[0-9a-f]{56}',meta.name) and all(regular(p) and p not in busy and
                p.stat().st_mtime<time.time()-172800 for p in (meta,body)):
            paths.extend([body,meta])
    files=[p for p in paths if regular(p) and p not in busy]
    count=sum(p.stat().st_size for p in files)
    if apply:
        for p in files:
            p.unlink()
    return count


def reference_inputs(busy,apply):
    record=read(C/'reference/verified.json')
    candidates=[r for r in record['files'] if Path(r['path']).name in ('case_31204.h5','reverse3.h5')]
    entries={x.path:x for x in api.get_paths_info(REPO,[r['path'] for r in candidates],repo_type='dataset',revision=record['revision'])}
    count=0
    for r in candidates:
        p=C/'reference'/Path(r['path']).name
        if not regular(p) or p in busy or not match_hub(entries.get(r['path']),r['size'],r['sha256']):
            continue
        with p.open('rb') as stream:
            if digest(stream)!=r['sha256']:
                continue
        count+=p.stat().st_size
        if apply:
            save(J/(p.stem+'.reference.json'),dict(revision=record['revision'],**r))
            p.unlink()
    return count


def cycle(apply, references):
    busy=open_paths()
    cached=cache_files(busy,apply)
    inputs=reference_inputs(busy,apply) if references else 0
    pending={}
    for p in D.glob('*.json'):
        if not re.fullmatch('[A-Za-z0-9_]+',p.stem):
            continue
        status=J/p.name
        if status.exists() and read(status).get('status')=='cleaned':
            continue
        pending[p.stem]=read(p)
    count=cases=0
    if pending:
        rev=api.repo_info(REPO,repo_type='dataset',revision=BRANCH).sha
        names=[f'{PREFIX}/{kind}/{uid}.{ext}' for uid in pending for kind,ext in [('rollouts','tar'),('reports','json')]]
        entries={}
        for i in range(0,len(names),80):
            entries.update({x.path:x for x in api.get_paths_info(REPO,names[i:i+80],repo_type='dataset',revision=rev)})
        for uid,receipt in pending.items():
            try:
                size=clean_case(uid,receipt,entries,rev,busy,apply)
            except (OSError,ValueError,KeyError,tarfile.TarError) as err:
                print('retained',uid,type(err).__name__,str(err)[:120],flush=True)
                continue
            count+=size
            cases+=int(size>0)
    if count or cached or inputs or not args.watch:
        print(json.dumps(dict(applied=apply,cases=cases,output_bytes=count,reference_bytes=inputs,
                              cache_bytes=cached,free_bytes=shutil.disk_usage(ROOT).free)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--release-reference-copies',action='store_true')
    args=parser.parse_args()
    J.mkdir(exist_ok=True)
    lock=(J/'worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:
            cycle(args.apply,args.release_reference_copies)
        except Exception as err:
            if not args.watch:
                raise
            print('retry',type(err).__name__,flush=True)
        if not args.watch:
            break
        args.release_reference_copies=False
        time.sleep(60)
