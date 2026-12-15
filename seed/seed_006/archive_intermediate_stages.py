"""Archive the derived verification stages, recording the two duplicate files as links to their original recordings."""
import hashlib,json,os,zipfile
from pathlib import Path
root=Path('/workspace/hero');r=root/'seed_full/revision06';out=r/'resume/intermediate_stages.zip';tmp=out.with_suffix('.building')
items=[];links=[]
def hashfile(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
 for folder in sorted(r.glob('stage_trial[0-9][0-9]')):
  trial=r/folder.name.removeprefix('stage_')
  for p in sorted(folder.rglob('*')):
   if not p.is_file():continue
   rel=p.relative_to(root).as_posix();orig=trial/p.relative_to(folder)
   info={'path':rel,'bytes':p.stat().st_size,'sha256':hashfile(p)}
   if orig.is_file() and os.path.samefile(orig,p):
    links.append({**info,'source':orig.relative_to(root).as_posix()})
   else:
    z.write(p,rel);items.append(info)
 z.writestr('inventory.json',json.dumps({'files':items,'aliases':links},indent=2))
with zipfile.ZipFile(tmp) as z:
 for item in items:
  with z.open(item['path']) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==item['sha256']
tmp.replace(out);print('VERIFIED_INTERMEDIATE_STAGES',len(items),len(links),out.stat().st_size,hashfile(out),flush=True)
