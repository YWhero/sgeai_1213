"""Relay file-scoped upload URLs from the signed-in laptop and verify published weights."""
import argparse,base64,json,subprocess,time,re
from pathlib import Path
from urllib.parse import urlsplit
import httpx
from huggingface_hub import HfApi,get_token
from huggingface_hub.lfs import LFS_HEADERS,UploadInfo,post_lfs_batch_info
parser=argparse.ArgumentParser();parser.add_argument('host');parser.add_argument('port',type=int);parser.add_argument('--long',action='store_true');parser.add_argument('--phase',action='store_true')
args=parser.parse_args();assert re.fullmatch('[0-9A-Za-z@.-]+',args.host) and not args.host.startswith('-')
api=HfApi();token=get_token();assert token
pending=['sponge-pilot','wipe-pilot','sponge-full','wipe-full']
if args.phase:pending=['parts-phase450']
finished_slots=set()
def publish(tag):
    repo='HYHero/sgeai-1213-gr00t-n17-'+tag.split('-')[0]+'-v4'
    branch='pilot-100' if tag.endswith('pilot') else 'main'
    slot=tag.split('-')[1]
    prefix=slot+'/' if slot in ('best_validation','latest') else ''
    exporter='export_checkpoint.py'
    if tag=='parts-phase450':
        repo='HYHero/sgeai-1213-gr00t-n17-extract-phase450';exporter='phase_exporter.py'
    path=lambda name:prefix+name
    with subprocess.Popen(['ssh','-T','-a','-o','ClearAllForwardings=yes','-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=25','-p',str(args.port),args.host,'python3 -u /workspace/hero/training/'+exporter+' '+tag],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf-8') as proc:
        try:
            line=proc.stdout.readline()
            if not line:raise RuntimeError('no SSH response')
            packet=json.loads(line)
            if not packet:return False
            if 'archive' in packet:
                receipt=packet['archive']
                assert receipt['repository']==repo and receipt['sha256']
                remote={f.path:f for f in api.get_paths_info(repo,list(receipt['sha256']),revision=receipt['revision'],token=False)}
                return all(remote[n].lfs.sha256==sha for n,sha in receipt['sha256'].items())
            api.create_repo(repo,repo_type='model',private=False,exist_ok=True)
            if branch!='main':api.create_branch(repo,branch=branch,exist_ok=True)
            files=packet['files'];large=packet['large']
            existing={v.path:v for v in api.get_paths_info(repo,[path(k) for k in large],revision=branch)}
            if all(path(k) in existing and existing[path(k)].lfs.sha256==v['sha'] for k,v in large.items()):
                if not prefix:return True
                old=httpx.get(f'https://huggingface.co/{repo}/resolve/main/{prefix}validation.json',follow_redirects=True,timeout=30)
                if old.status_code==200 and old.json()==json.loads(files['validation.json']):
                    if packet.get('finished'):finished_slots.add(tag)
                    return True
            body=[dict(key='header',value=dict(summary='Publish '+tag+' training checkpoint',description=''))]
            for name,v in large.items():
                act,errors,_=post_lfs_batch_info([UploadInfo(size=v['size'],sha256=bytes.fromhex(v['sha']),sample=b'')],token,'model',repo,revision=branch,transfers=['multipart','basic'])
                assert not errors and act[0]['oid']==v['sha']
                if 'upload' in act[0].get('actions',{}):
                    u=act[0]['actions']['upload'];hdr=u.get('header',{})
                    urls={k:a for k,a in hdr.items() if k.isdigit()} or {'1':u['href']}
                    proc.stdin.write(json.dumps(dict(name=name,urls=urls,chunk=int(hdr.get('chunk_size',v['size']))))+'\n');proc.stdin.flush()
                    parts=json.loads(proc.stdout.readline())
                    if 'chunk_size' in hdr:
                        assert urlsplit(u['href']).hostname=='huggingface.co'
                        httpx.post(u['href'],headers=LFS_HEADERS,json={'oid':v['sha'],'parts':parts},timeout=240).raise_for_status()
                body.append(dict(key='lfsFile',value=dict(path=path(name),algo='sha256',oid=v['sha'],size=v['size'])))
            for name,value in files.items():body.append(dict(key='file',value=dict(path=path(name),encoding='base64',content=base64.b64encode(value.encode()).decode())))
            res=httpx.post(f'https://huggingface.co/api/models/{repo}/commit/{branch}',content='\n'.join(map(json.dumps,body)).encode(),headers={'Authorization':'Bearer '+token,'Content-Type':'application/x-ndjson'},timeout=300)
            res.raise_for_status();rev=res.json()['commitOid']
            got={v.path:v for v in api.get_paths_info(repo,[path(k) for k in large],revision=rev,token=False)}
            assert all(got[path(k)].lfs.sha256==v['sha'] and got[path(k)].size==v['size'] for k,v in large.items())
            if prefix and packet.get('finished'):finished_slots.add(tag)
            print(tag,rev,flush=True);return True
        finally:proc.stdin.close()
def finish(group):
    from huggingface_hub import CommitOperationDelete, CommitOperationAdd
    import io
    repo=f'HYHero/sgeai-1213-gr00t-n17-{group}-v4'
    info=api.model_info(repo,files_metadata=True)
    names={f.rfilename for f in info.siblings}
    for slot in ('latest','best_validation'):
        assert slot+'/validation.json' in names and slot+'/model.safetensors.index.json' in names
    legacy={'config.json','processor_config.json','statistics.json','embodiment_id.json','model.safetensors.index.json','inputs.json'}
    ops=[CommitOperationDelete(path_in_repo=n) for n in names if n in legacy or re.fullmatch(r'model-\d+-of-\d+\.safetensors',n)]
    if ops:
        readme='---\nlicense: other\nbase_model: nvidia/GR00T-N1.7-3B\n---\n# Galbot '+group+'\n\nLoad best_validation/ for the lowest held-out loss or latest/ for the final update. Each contains validation.json, training provenance and the full model.\n'
        ops.append(CommitOperationAdd(path_in_repo='README.md',path_or_fileobj=io.BytesIO(readme.encode())))
        api.create_commit(repo_id=repo,operations=ops,commit_message='Retain final best validation and latest models',parent_commit=info.sha)
    if any(b.name=='pilot-100' for b in api.list_repo_refs(repo).branches):
        api.delete_branch(repo,branch='pilot-100')

finalized=set()
while args.long:
    for group in ('sponge','wipe'):
        if group in finalized:continue
        for slot in ('best_validation','latest'):
            try:publish(group+'-'+slot)
            except Exception as exc:print(group,slot,type(exc).__name__,flush=True)
        if all(group+'-'+key in finished_slots for key in ('latest','best_validation')):
            try:finish(group);finalized.add(group)
            except Exception as exc:print(group,'finalize',type(exc).__name__,flush=True)
    if len(finalized)==2:raise SystemExit(0)
    time.sleep(300)
while pending:
    for tag in pending.copy():
        try:
            if publish(tag):pending.remove(tag)
        except Exception as err:
            print(tag,'retry',type(err).__name__,getattr(getattr(err,'response',None),'status_code',''),flush=True)
    if pending:time.sleep(90)
