from pathlib import Path
import hashlib,json,time,os
R=Path('/workspace/hero');P=R/'augmentation/seed006_pilot/diverse_campaign';template=R/'.restore-tools/augmentation-seed006/diverse_campaign/prepare_groot.py'
source=template.read_text().split("journal=OUT/")[0]
contexts={}
for f in sorted((P/'raw').glob('*_resume17*/case_*.json')):
 row=json.loads(f.read_text());skill=row['skill']
 if not row['accepted'] or skill=='wipe_left_back_right':continue
 if skill not in contexts:
  os.environ['HERO_SKILL']=skill
  ns={'__file__':str(P/'prepare_groot.py')}
  exec(compile(source.replace("(SKILL+'_round1')","(SKILL+'_resume17')"),str(template),'exec'),ns)
  contexts[skill]=ns
 ns=contexts[skill]
 # Export only this campaign. Keep the recovered historical datasets available unchanged.
 out=R/'training/datasets'/(skill+'_resume17');out.mkdir(exist_ok=True);ns['OUT']=out
 journal=out/'conversion_manifest.json';records=json.loads(journal.read_text()) if journal.exists() else []
 h=f.with_suffix('.h5');key=str(h.relative_to(P));done={(r['source'],r['group']) for r in records};groups=['data/demo_'+str(i) for i in range(len(row['report']['ranges']))]
 if all((key,g) in done for g in groups):continue
 with h.open('rb') as io:assert hashlib.file_digest(io,'sha256').hexdigest()==row['sha256']
 for g in groups:
  if (key,g) in done:continue
  item=ns['export'](h,row,records,g);records.append(item);ns['metadata'](out/row['split'],[r for r in records if r['split']==row['split']]);ns['atomic'](journal,records);print(skill,item['frames'],flush=True)
