"""Create verified, deduplicated workspace volumes. Run from the project on Linux."""
import argparse
import ctypes as C
import hashlib
import json
import os
import re
import socket
import stat
from pathlib import Path

ROOT = Path('/workspace/hero')
OUTPUT = ROOT / 'replica_20261213'
lib = C.CDLL('libzstd.so.1')
lib.ZSTD_compressBound.argtypes = [C.c_size_t]
lib.ZSTD_compressBound.restype = C.c_size_t
lib.ZSTD_compress.argtypes = [C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_int]
lib.ZSTD_compress.restype = C.c_size_t
lib.ZSTD_isError.argtypes = [C.c_size_t]

def zipblock(data):
    buf = C.create_string_buffer(lib.ZSTD_compressBound(len(data)))
    size = lib.ZSTD_compress(buf,len(buf),data,len(data),1)
    if lib.ZSTD_isError(size):
        raise ValueError('zstd compression failed')
    return buf.raw[:size]

secrets = re.compile(rb'(?i)gh[pousr]_[a-z0-9_]{24,}|github_pat_[a-z0-9_]{35,}|hf_[a-z0-9]{25,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----|(?<=token=)[a-zA-Z0-9._~-]{16,}|(?<=access_token=)[^&\s"\']{8,}|(?<=Authorization: Bearer )[a-zA-Z0-9._-]{12,}|https?://[^/\s:@]+:[^/@\s]+@')
identifiers=[item.encode() for item in os.getenv('SNAPSHOT_REDACT','').split('|') if item]
personal=re.compile(b'|'.join(map(re.escape,identifiers))) if identifiers else None
host = socket.gethostname().encode()
def classify(rel):
    parts = rel.split('/')
    name = parts[-1].lower()
    if rel=='tools/gui/auth' or name in {'auth','passwd','.xauthority'}:return 'skip-credentials'
    if parts[0] == OUTPUT.name: return 'skip-output'
    if any(x in {'.ssh','.aws','.gnupg','.credentials','.secrets','security','keyrings'} for x in parts):
        return 'skip-credentials'
    if name in {'token','stored_tokens','.netrc','.git-credentials','credentials.json','credentials','id_rsa','id_ed25519','cookies','cookies.sqlite','.bash_history','history.sqlite'} or re.fullmatch(r'kernel-.*\.json',name):
        return 'skip-credentials'
    if rel.startswith('tmp/tmp') and name.endswith('.json'):return 'skip-runtime-auth'
    if parts[0] in {'repo','data','weights','cache','tmp','home'} or rel.startswith(('tools/actenv','tools/viewenv','tools/sysroot','tools/debs','tools/gui/')) or name in {'batch1.html','batch1.ipynb'}:
        return 'sealed'
    return 'work'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('layer',choices=['work','sealed','latest'])
    args=parser.parse_args()
    folder=OUTPUT/args.layer
    folder.mkdir(parents=True,exist_ok=True)
    manifest=folder/'manifest.jsonl'
    if manifest.exists(): raise FileExistsError(manifest)
    indices={}
    seq=0
    stream=None
    def close_volume():
        nonlocal stream
        if stream:
            stream.flush();os.fsync(stream.fileno());stream.close()
            tmp=Path(stream.name);tmp.rename(tmp.with_suffix(''));stream=None
    with (folder/'index.tmp').open('w') as out:
        def emit(row):out.write(json.dumps(row,separators=(',',':'))+'\n')
        def collect(path):
            nonlocal stream,seq
            rel=path.relative_to(ROOT).as_posix()
            kind=classify(rel)
            if kind.startswith('skip'):
                if kind!='skip-output':emit({'excluded':rel,'reason':kind})
                return
            active=rel=='seed_full/complete13' or rel.startswith('seed_full/complete13/')
            if active and args.layer!='latest':return
            if args.layer=='latest' and not active:
                if rel=='seed_full':collect(path/'complete13')
                return
            if args.layer=='work' and kind=='sealed':return
            st=path.lstat()
            meta={'path':rel,'mode':stat.S_IMODE(st.st_mode),'mtime_ns':st.st_mtime_ns}
            if stat.S_ISLNK(st.st_mode):
                if args.layer==kind or active:emit(dict(meta,link=os.readlink(path)))
                return
            if stat.S_ISDIR(st.st_mode):
                if args.layer==kind or active:emit(dict(meta,directory=True))
                for entry in sorted(path.iterdir()):collect(entry)
                return
            if args.layer!=kind and not active:return
            if not stat.S_ISREG(st.st_mode):
                emit({'excluded':rel,'reason':'transient special file'});return
            digest=hashlib.sha256();refs=[];changed=False
            with path.open('rb') as file:
                while data:=file.read(1024*1024):
                    if b'\0' not in data[:8192]:
                        cleaned=secrets.sub(b'[REDACTED]',data)
                        if kind=='work':
                            if personal:cleaned=personal.sub(b'[LOCAL]',cleaned)
                            if len(host)>5:cleaned=cleaned.replace(host,b'gpu-host')
                        changed |= cleaned!=data
                        data=cleaned
                    digest.update(data)
                    key=hashlib.sha256(data).hexdigest()
                    if key not in indices:
                        zipped=zipblock(data)
                        if stream is None or stream.tell()+len(zipped)>384*1024**2:
                            close_volume()
                            stream=(folder/f'{args.layer}-{seq:04d}.pack.partial').open('xb')
                            seq+=1
                        pos=stream.tell();stream.write(zipped)
                        indices[key]=[seq-1,pos,len(zipped),len(data)]
                    refs.append(indices[key])
            if st.st_size!=path.stat().st_size or st.st_mtime_ns!=path.stat().st_mtime_ns:
                raise RuntimeError('Source changed during snapshot: '+rel)
            emit(dict(meta,blocks=refs,sha256=digest.hexdigest(),sanitized=changed))
        for path in sorted(ROOT.iterdir()):collect(path)
        close_volume()
    (folder/'index.tmp').replace(manifest)
    (folder/'DONE').write_text(str(seq))
    print(args.layer,seq,'volumes',flush=True)
if __name__=='__main__':main()
