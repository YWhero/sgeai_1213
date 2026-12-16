"""Server-side archive inventory, compressed SSH stream and public-only verification."""
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import quote

ROOT=Path("/workspace/hero/augmentation/seed006_pilot")
STATE=ROOT/".archive_state"
REPO="HYHero/ecm2027-seed13"
BRANCH="augmentation-seed-006"
PREFIX="augmentation/seed006/"


def load(path,default):
    return json.loads(path.read_text()) if path.is_file() else default


def snapshot():
    files={}
    production=ROOT/'parallel_campaign'
    converted=load(Path('/workspace/hero/training/datasets/sponge_round1/conversion_manifest.json'),[])
    converted_sha={r['source']:r['sha256'] for r in converted}
    for report in production.glob('raw/*/case_*.json'):
        files[report]='metadata'
        row=load(report,{})
        clip=report.with_suffix('.h5')
        key=str(clip.relative_to(production))
        # Only expose raw clips for upload/pruning after verified conversion.
        if row.get('accepted') and converted_sha.get(key)==row.get('sha256'):
            files[clip]=row['split']
    for pattern in ('*.py','*.md','raw/*/done.json'):
        for file in production.glob(pattern):files[file]='metadata'
    # Extraction clips are reclaimable only after lossless source hashing,
    # conversion and verification of the published raw source.
    early=ROOT/'early_campaign'
    converted=load(Path('/workspace/hero/training/datasets/extract_round1/conversion_manifest.json'),[])
    converted_sha={r['source']:r['sha256'] for r in converted}
    for report in early.glob('raw/*/case_*.json'):
        files[report]='metadata'
        row=load(report,{})
        clip=report.with_suffix('.h5')
        if row.get('accepted') and converted_sha.get(str(clip.relative_to(early)))==row.get('sha256'):
            files[clip]=row['split']
    for pattern in ('*.py','*.md','status.json','raw/*/done.json'):
        for file in early.glob(pattern):files[file]='metadata'
    diverse=ROOT/'diverse_campaign'
    manifests={}
    for report in diverse.glob('raw/*/case_*.json'):
        files[report]='metadata';row=load(report,{})
        skill=row.get('skill','')
        if skill not in manifests:
            manifests[skill]=load(Path('/workspace/hero/training/datasets')/(skill+'_round1')/'conversion_manifest.json',[])
        clip=report.with_suffix('.h5');rel=str(clip.relative_to(diverse))
        matches=[r for r in manifests[skill] if r['source']==rel and r['sha256']==row.get('sha256')]
        groups={r.get('group') for r in matches}
        required={'data/demo_'+str(i) for i in range(len(row.get('report',{}).get('ranges',[])))}
        if row.get('accepted') and required and groups==required and row.get('split') in ('train','validation'):
            files[clip]=row['split']
    for pattern in ('*.py','*.md','status.json','raw/*/done.json'):
        for file in diverse.glob(pattern):files[file]='metadata'
    layout_pilot=ROOT/"wave5"
    for ident in ("small_a","small_b","nominal","train_c","train_d","train_e","train_f","holdout_g","train_h","train_i","train_j","train_k"):
        layout=layout_pilot/ident
        for name in ("scene_check.json","layout.json"):
            if (layout/name).is_file():files[layout/name]="metadata"
        folders=[layout/skill for skill in ("place_old_part","wipe_front","install_new_part")]
        for skill_dir in [*folders,layout_pilot/"linked"/ident,layout_pilot/"sponge_small"/ident]:
            for report in skill_dir.glob("case_[0-9][0-9].json"):
                files[report]="metadata"
                if ident!="nominal" and load(report,{}).get("accepted"):
                    files[report.with_suffix(".h5")]="validation" if ident=="holdout_g" else "train"
    for folder in [ROOT,*sorted(ROOT.glob("wave[0-9]*"))]:
        if not folder.is_dir() or folder.is_symlink():
            continue
        picks=folder if folder==ROOT else folder/"pick"
        for row in load(picks/"clip_audit.json",[]):
            if re.fullmatch(r"(?:identity|s[a-z0-9_]+|pick_[a-z0-9_]+)\.h5",row["file"]):
                files[picks/row["file"]]="train" if row["passed"] else "excluded"
        for row in load(folder/"floor/reopened_clips.json",[]):
            if re.fullmatch(r"[A-Za-z0-9_-]+\.h5",row["file"]):
                files[folder/"floor"/row["file"]]="train"
        for name in ("part","extract"):
            row=load(folder/name/"camera_result.json",{})
            if row.get("accepted") and re.fullmatch(r"[a-z0-9_]+",row["name"]):
                files[folder/name/"camera"/(row["name"]+".h5")]="train"
        for name in ("place_old_part","set_down_sponge","install_new_part","pick_new_part",
                     "wipe_front","wipe_left_back_right","open_lid_handoff","close_lid"):
            skill=folder/name
            audit=skill/"clip_audit.json"
            if audit.is_file():
                files[audit]="metadata"
                for row in load(audit,[]):
                    if row.get("passed") and re.fullmatch(r"case_\d{2}\.h5",row["file"]):
                        files[skill/row["file"]]="train"
                for report in skill.glob("case_[0-9][0-9].json"):
                    files[report]="metadata"
        for sub in {folder,picks,folder/"floor",folder/"part",folder/"extract"}:
            for name in ("clip_audit.json","cases.json","reopened_clips.json","camera_result.json","verified_clips.json",
                         "identity.json","floor_results.jsonl","first_divergence.csv","pick_results.jsonl","results.jsonl"):
                file=sub/name
                if file.is_file():
                    files[file]="metadata"
    return {str(p.relative_to(ROOT)):kind for p,kind in files.items() if p.is_file() and p.resolve()==p}


def filehash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def sealed_duplicates(open_files):
    removed=[]
    for wave in ROOT.glob("wave[0-9]*"):
        if not (wave/"verified_clips.json").is_file():
            continue
        for name in ("pick","floor","part/camera","extract/camera"):
            for tmp in (wave/name).glob("*.partial"):
                final=tmp.with_suffix(".h5")
                if tmp.resolve()!=tmp or final.resolve()!=final or not final.is_file():
                    continue
                st=tmp.stat()
                if (st.st_dev,st.st_ino) in open_files or st.st_size!=final.stat().st_size:
                    continue
                if filehash(tmp)==filehash(final):
                    removed.append(str(tmp.relative_to(ROOT)))
                    tmp.unlink()
    return removed


def send():
    skip=json.loads(sys.stdin.buffer.readline())
    with tarfile.open(fileobj=sys.stdout.buffer,mode="w|gz",compresslevel=1) as tar:
        for rel,kind in sorted(snapshot().items(),key=lambda kv:(kv[1]!="metadata",kv[0])):
            p=ROOT/rel
            if not p.is_file() or (os.environ.get("ECM_METADATA_ONLY") and kind!="metadata"):
                continue
            if kind=="metadata":
                content=p.read_bytes()
                size=len(content);sha=hashlib.sha256(content).hexdigest()
            else:
                size=p.stat().st_size;sha=filehash(p)
            if skip.get(rel)==sha:
                continue
            info=tarfile.TarInfo(rel)
            info.size=size
            info.pax_headers={"ECM.sha256":sha,"ECM.kind":kind}
            with (io.BytesIO(content) if kind=="metadata" else p.open("rb")) as f:
                tar.addfile(info,f)


def verify(commit):
    if not re.fullmatch("[0-9a-f]{40}",commit):
        raise ValueError("Expected pinned commit SHA")
    current=snapshot()
    listing={}
    before=shutil.disk_usage(ROOT).free
    receipts=STATE/"receipts.jsonl"
    if (STATE/"HOLD").exists():
        return {"free_before":before,"free_after":before,"hold":True}
    open_files=set()
    for directory in Path("/proc").glob("[0-9]*/fd"):
        try:
            for handle in directory.iterdir():
                try:
                    st=handle.stat()
                    open_files.add((st.st_dev,st.st_ino))
                except OSError:
                    continue
        except OSError:
            continue
    duplicates=sealed_duplicates(open_files)
    for rel,kind in current.items():
        if kind=="metadata":
            continue
        p=ROOT/rel
        cloud_path=PREFIX+kind+"/"+rel
        parent=cloud_path.rsplit("/",1)[0]
        if parent not in listing:
            api="https://huggingface.co/api/datasets/"+REPO+"/tree/"+commit+"/"+quote(parent,safe="/")+"?limit=100"
            try:
                listing[parent]={}
                while api:
                    assert api.startswith("https://huggingface.co/api/datasets/"+REPO+"/tree/")
                    with urlopen(Request(api,headers={"User-Agent":"ECM-public-restore-check"}),timeout=30) as f:
                        listing[parent].update({r["path"]:r for r in json.load(f)})
                        link=f.headers.get("Link","")
                        next_page=re.search(r'<([^>]+)>;\s*rel="next"',link)
                        api=next_page.group(1) if next_page else None
            except Exception as exc:
                if getattr(exc,"code",None)==404:
                    listing[parent]={}
                else:
                    raise
        entry=listing[parent].get(cloud_path,{})
        digest=entry.get("lfs",{}).get("oid") or entry.get("lfs",{}).get("sha256")
        if not digest or entry["size"]!=p.stat().st_size:
            continue
        if p.name=="identity.h5" or "/floor/" in rel or "/camera/" in rel or (STATE/("pin-"+digest)).exists():
            continue
        # Finish the wave's file-based audit before reclaiming its training clips.
        wave_root=ROOT/rel.split("/")[0]
        if rel.startswith("wave") and not any((wave_root/f).is_file() for f in ("verified_clips.json","peer_verified.json")):
            continue
        st=p.stat()
        if (st.st_dev,st.st_ino) in open_files:
            continue
        if filehash(p)!=digest:
            continue
        fresh=p.stat()
        if (st.st_ino,st.st_size,st.st_mtime_ns)!=(fresh.st_ino,fresh.st_size,fresh.st_mtime_ns):
            continue
        with receipts.open("a") as log:
            log.write(json.dumps(dict(local=rel,path=cloud_path,repo=REPO,revision=commit,sha256=digest,bytes=st.st_size))+"\n")
            log.flush();os.fsync(log.fileno())
        p.unlink()
    return {"free_before":before,"free_after":shutil.disk_usage(ROOT).free,"duplicate_temps":duplicates}


if __name__=="__main__":
    STATE.mkdir(exist_ok=True)
    if sys.argv[1]=="stream":
        send()
    elif sys.argv[1]=="inventory":
        rows=[]
        for rel,kind in snapshot().items():
            if kind!="metadata":
                p=ROOT/rel
                rows.append(dict(local=rel,sha=filehash(p),size=p.stat().st_size,kind=kind,remote=PREFIX+kind+"/"+rel))
        print(json.dumps(rows))
    elif sys.argv[1]=="restore":
        rel=sys.argv[2]
        receipt=next(r for r in reversed([json.loads(s) for s in (STATE/"receipts.jsonl").read_text().splitlines()]) if r["local"]==rel)
        p=(ROOT/rel).resolve()
        assert p.is_relative_to(ROOT) and not p.exists()
        tmp=p.with_suffix(".restoring")
        url=f"https://huggingface.co/datasets/{REPO}/resolve/{receipt['revision']}/{quote(receipt['path'])}"
        with urlopen(url,timeout=90) as src,tmp.open("xb") as dest:
            shutil.copyfileobj(src,dest,1<<20)
        assert filehash(tmp)==receipt["sha256"]
        (STATE/("pin-"+receipt["sha256"])).touch()
        tmp.replace(p)
        print(str(p))
    elif sys.argv[1]=="prune":
        import fcntl
        with (STATE/"lock").open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            print(json.dumps(verify(sys.argv[2])))
    elif sys.argv[1]=="watch":
        import fcntl
        while True:
            try:
                with urlopen(f"https://huggingface.co/api/datasets/{REPO}/revision/{BRANCH}",timeout=25) as res:
                    revision=json.load(res)["sha"]
                with (STATE/"lock").open("a+") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    record=dict(epoch=time.time(),commit=revision,**verify(revision))
                state=STATE/"sweep.tmp"
                state.write_text(json.dumps(record))
                state.replace(STATE/"sweep.json")
            except Exception as exc:
                print(type(exc).__name__,flush=True)
            time.sleep(300)
