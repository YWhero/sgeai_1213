"""Disjoint deterministic collection jobs; reuse validated small translated scenes."""
import hashlib,json,random,sys
from pathlib import Path

B=Path(__file__).resolve().parent
role=sys.argv[1];assert role in ('A','B')
B.mkdir(parents=True,exist_ok=True);(B/'plans').mkdir(exist_ok=True)
jobs=[]
def add(skill,layout,target,attempts=24):
    kind='early' if skill=='extract_old_part' else 'diverse'
    ident=layout+'__'+skill+'_r2'
    seed=int(hashlib.sha256(('seed006-round2-'+ident).encode()).hexdigest()[:8],16)
    rng=random.Random(seed)
    axes=[]
    for axis in range(3):
        a=[(i+rng.random())/attempts*2-1 for i in range(attempts)];rng.shuffle(a);axes.append(a)
    cases=[]
    for i in range(attempts):
        if kind=='early':variant=[axes[0][i]*.003,axes[1][i]*.003,0.]
        elif skill=='open_lid_handoff':variant=[-12+axes[0][i],axes[1][i],0.]
        else:variant=[axes[0][i]*3,axes[1][i]*3,axes[2][i]*.25]
        cases.append(dict(case=100+i,variant=variant))
    plan=B/'plans'/(ident+'.json')
    if plan.exists():assert json.loads(plan.read_text())==cases
    else:plan.write_text(json.dumps(cases,indent=2))
    jobs.append(dict(id=ident,kind=kind,skill=skill,layout=layout,target=target,
        attempts=attempts,case_plan=str(plan),out_tag='_r2',seed=seed,
        split='validation' if layout.startswith('holdout') else 'train'))

if role=='A':
    for skill,layout in [('extract_old_part','train_d'),('extract_old_part','train_f'),
                         ('place_old_part','train_i'),('pick_new_part','train_i'),
                         ('extract_old_part','train_i'),('extract_old_part','train_j'),
                         ('place_old_part','train_j'),('install_new_part','train_i'),
                         ('extract_old_part','train_k'),('place_old_part','train_k'),
                         ('pick_new_part','train_j'),('install_new_part','train_j')]:add(skill,layout,10)
else:
    for skill,layout,target in [('open_lid_handoff','train_c',6),('open_lid_handoff','train_d',6),
        ('wipe_front','train_h',10),('close_lid','train_h',10),
        ('open_lid_handoff','train_i',6),('open_lid_handoff','train_j',6),
        ('wipe_front','train_k',10),('close_lid','train_k',10),
        ('wipe_left_back_right','train_h',3),('wipe_left_back_right','train_k',3),
        ('open_lid_handoff','holdout_g',2),('wipe_front','holdout_g',2),('close_lid','holdout_g',2)]:
        add(skill,layout,target,12 if skill=='wipe_left_back_right' else 24)
plan=dict(role=role,max_workers=4 if role=='A' else 2,jobs=jobs,
    source='seed_006',stage='independent manipulation, no linked full-task claim',
    new_train_target=sum(j['target'] for j in jobs if j['split']=='train'),
    new_validation_target=sum(j['target'] for j in jobs if j['split']=='validation'))
(B/'plan.json').write_text(json.dumps(plan,indent=2));print(json.dumps({k:v for k,v in plan.items() if k!='jobs'}))
