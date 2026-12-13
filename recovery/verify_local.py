"""Verify decompression and every file digest against a local plaintext layer."""
import ctypes as C, hashlib, json, sys
from pathlib import Path
from functools import lru_cache
root=Path(sys.argv[1]);layer=root.name
lib=C.CDLL('libzstd.so.1');z=lib.ZSTD_decompress
z.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t];z.restype=C.c_size_t
@lru_cache(maxsize=8)
def volume(i):return (root/f'{layer}-{i:04d}.pack').open('rb')
counts={'files':0,'directories':0,'symlinks':0,'excluded':0,'bytes':0,'sanitized':0}
for line in (root/'manifest.jsonl').open():
 row=json.loads(line)
 if 'blocks' not in row:
  counts['excluded' if 'excluded' in row else 'symlinks' if 'link' in row else 'directories']+=1;continue
 h=hashlib.sha256()
 for i,off,length,size in row['blocks']:
  f=volume(i);f.seek(off);packed=f.read(length);buf=C.create_string_buffer(size)
  if z(buf,size,packed,len(packed))!=size:raise ValueError(row['path'])
  h.update(buf.raw);counts['bytes']+=size
 if h.hexdigest()!=row['sha256']:raise ValueError(row['path'])
 counts['files']+=1;counts['sanitized']+=int(row['sanitized'])
print(json.dumps(counts),flush=True)