"""Restore snapshot files to a clean project root. Requires Python 3.11+, libzstd, cryptography for sealed."""
import argparse,ctypes as C,hashlib,json,os,re,sys,urllib.request,shutil
from pathlib import Path,PurePosixPath
from functools import lru_cache
tag='hero-workspace-2026-12-13'
repo='YWhero/sgeai_1213'
def digest(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def unseal(src,dst,key):
 from cryptography.hazmat.primitives import serialization,hashes
 from cryptography.hazmat.primitives.asymmetric import padding
 from cryptography.hazmat.primitives.ciphers import Cipher,algorithms,modes
 with src.open('rb') as inp,dst.open('wb') as out:
  if inp.read(4)!=b'ECM1':raise ValueError('Unknown volume format')
  length=int.from_bytes(inp.read(2),'big');wrapped=inp.read(length);nonce=inp.read(12)
  secret=key.decrypt(wrapped,padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),algorithm=hashes.SHA256(),label=None))
  start=inp.tell();end=inp.seek(-16,2);tagbytes=inp.read();inp.seek(start)
  dec=Cipher(algorithms.AES(secret),modes.GCM(nonce,tagbytes)).decryptor()
  while inp.tell()<end:out.write(dec.update(inp.read(min(1024*1024,end-inp.tell()))))
  out.write(dec.finalize())
def apply(manifest,root,volume):
 lib=C.CDLL('libzstd.so.1');z=lib.ZSTD_decompress
 z.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t];z.restype=C.c_size_t
 @lru_cache(maxsize=4)
 def get(number):return volume(number).open('rb')
 links=[];dirs=[]
 with manifest.open() as f:
  for line in f:
   row=json.loads(line)
   if 'excluded' in row:continue
   rel=PurePosixPath(row['path'])
   if rel.is_absolute() or '..' in rel.parts:raise ValueError(rel)
   dest=root/rel
   if not dest.parent.resolve().is_relative_to(root):raise ValueError(rel)
   if 'link' in row:links.append((dest,row['link']));continue
   if dest.is_symlink():raise ValueError(dest)
   if 'directory' in row:
    dest.mkdir(parents=True,exist_ok=True);dirs.append((dest,row['mode'],row['mtime_ns']));continue
   dest.parent.mkdir(parents=True,exist_ok=True)
   if dest.is_file() and digest(dest)==row['sha256']:continue
   tmp=dest.with_name('.'+dest.name+'.restore-part');hasher=hashlib.sha256()
   with tmp.open('wb') as out:
    for number,off,n,size in row['blocks']:
     file=get(number);file.seek(off);block=file.read(n)
     buffer=C.create_string_buffer(size)
     if z(buffer,size,block,len(block))!=size:raise ValueError(f'Damaged block in {rel}')
     data=buffer.raw;hasher.update(data);out.write(data)
   if hasher.hexdigest()!=row['sha256']:raise ValueError(f'Hash failed for {rel}')
   tmp.chmod(row['mode']);os.utime(tmp,ns=(row['mtime_ns'],row['mtime_ns']));tmp.replace(dest)
 for dest,target in links:
  dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.is_symlink():
   if os.readlink(dest)==target:continue
   tmp=dest.with_name('.'+dest.name+'.restore-symlink');tmp.symlink_to(target);tmp.replace(dest);continue
  dest.symlink_to(target)
 for path,mode,mtime in reversed(dirs):
  path.chmod(mode);os.utime(path,ns=(mtime,mtime))
 get.cache_clear()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--root',type=Path,default=Path('/workspace/hero'));p.add_argument('--cache',type=Path,required=True)
 p.add_argument('--layers',nargs='+',choices=['history','latest','finish'],required=True)
 p.add_argument('--key',help='Private recovery key filename or - for stdin')
 args=p.parse_args();root=args.root.resolve();folder=args.cache.resolve();marker=root/'.ecm-recovery'
 if root.exists() and not marker.exists():
  tools_dir=root/'.restore-tools'
  for entry in root.iterdir():
   if entry==tools_dir and not entry.is_symlink() and Path(__file__).resolve().parents[1]==entry:continue
   raise SystemExit('Choose an empty restore directory')
 root.mkdir(parents=True,exist_ok=True);marker.touch();folder.mkdir(parents=True,exist_ok=True)
 if 'sealed' in args.layers:
  from cryptography.hazmat.primitives.serialization import load_pem_private_key
  if not args.key:raise SystemExit('The sealed environment needs --key')
  key=load_pem_private_key(sys.stdin.buffer.read() if args.key=='-' else Path(args.key).read_bytes(),None)
 def api(url):
  with urllib.request.urlopen(url,timeout=60) as res:return json.load(res)
 base='https://api.github.com/repos/'+repo
 release=api(base+'/releases/tags/'+tag);assets={}
 count=1
 while True:
  page=api(release['assets_url']+f'?per_page=100&page={count}')
  assets.update({a['name']:a for a in page})
  if len(page)<100:break
  count+=1
 for layer in args.layers:
  def fetch(name):
   final=folder/name;sealed=layer=='sealed'
   asset_name=name+('.enc' if sealed else '');asset=assets[asset_name]
   src=folder/asset_name
   if not src.exists() or 'sha256:'+digest(src)!=asset['digest']:
    temp=src.with_suffix('.download')
    with urllib.request.urlopen(asset['browser_download_url'],timeout=180) as response,temp.open('wb') as out:shutil.copyfileobj(response,out,1024*1024)
    if 'sha256:'+digest(temp)!=asset['digest']:raise ValueError(asset_name)
    temp.replace(src)
   if sealed:
    temp=final.with_suffix('.decrypting');unseal(src,temp,key);temp.replace(final)
   return final
  manifest=fetch(layer+'-manifest.jsonl')
  @lru_cache(maxsize=None)
  def volume(n):return fetch(f'{layer}-{n:04d}.pack')
  apply(manifest,root,volume)
  if layer=='sealed':
   import tarfile
   for name in ('sealed-python-modules.tar','sealed-distributions.tar'):
    with tarfile.open(fetch(name)) as extra:
     for member in extra:
      if not member.name.startswith(('repo/.venv/','repo/.deps/','tools/actenv/','tools/viewenv/','cache/pip/')):raise ValueError(member.name)
      extra.extract(member,path=root,filter='data')
  print('Verified',layer,flush=True)
if __name__=='__main__':main()
