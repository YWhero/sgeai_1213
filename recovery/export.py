"""Finalize a transfer catalog. The sealed layer uses a laptop-generated RSA recipient."""
import base64,hashlib,json,os,sys
from pathlib import Path
from cryptography.hazmat.primitives import hashes,serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers import Cipher,algorithms,modes
folder=Path('/workspace/hero/replica_20261213')
layer=sys.argv[1];assert layer in ('work','sealed','latest')
source=folder/layer
assert (source/'DONE').exists()
publish=folder/'publish';publish.mkdir(exist_ok=True)
def seal(src,dst):
 pub=serialization.load_pem_public_key((folder/'recipient.pem').read_bytes())
 key=os.urandom(32);nonce=os.urandom(12)
 wrapped=pub.encrypt(key,padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),algorithm=hashes.SHA256(),label=None))
 enc=Cipher(algorithms.AES(key),modes.GCM(nonce)).encryptor()
 with src.open('rb') as inp,dst.open('wb') as out:
  out.write(b'ECM1'+len(wrapped).to_bytes(2,'big')+wrapped+nonce)
  while chunk:=inp.read(1024*1024):out.write(enc.update(chunk))
  out.write(enc.finalize());out.write(enc.tag)
files=[*sorted(source.glob('*.pack')),source/'manifest.jsonl']
rows=[]
for src in files:
 name=src.name if src.suffix=='.pack' else layer+'-manifest.jsonl'
 dst=publish/(name+('.enc' if layer=='sealed' else ''))
 if not dst.exists():
  if layer=='sealed':
   tmp=dst.with_suffix('.partial');seal(src,tmp);tmp.replace(dst)
  else:os.link(src,dst)
 with dst.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
 rows.append(dict(name=dst.name,sha256=digest,size=dst.stat().st_size))
catalog=publish/(layer+'.catalog');tmp=catalog.with_suffix('.tmp')
tmp.write_text(json.dumps(rows,indent=2));tmp.replace(catalog)
print(layer,len(rows),'assets',sum(r['size'] for r in rows),flush=True)