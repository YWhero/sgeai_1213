"""Measure sponge lift, transport and per-stage score without feeding diagnostics to the controller."""
import json
import sys
from pathlib import Path
import numpy as np


def report(d):
    def rows(name):
        p=d/name
        return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
    trace=[r for r in rows('parts-trace.jsonl') if 'sponge' in r]
    marks=rows('phase-events.jsonl')
    result={'isolated_suffix':d.name.startswith('dock-debug-post-')}
    score=next(d.glob('episodes/**/score.json'),None)
    if score and not result['isolated_suffix']:
        data=json.loads(score.read_text())
        result.update(score=data['process_score'],points=data['points'])
    if trace:
        xyz=np.array([r['sponge'] for r in trace])
        table=np.median(xyz[10:40,2]) if len(xyz)>40 else xyz[0,2]
        result['max_sponge_lift_m']=float(xyz[:,2].max()-table)
        if trace[-1].get('debug_face_peak_s'):
            result['isolated_face_peak_s']=trace[-1]['debug_face_peak_s']
        if trace[-1].get('held_face_peak_s'):
            result['held_face_peak_s']=trace[-1]['held_face_peak_s']
        if 'replacement' in trace[-1]:
            replacement=np.array([r['replacement'] for r in trace])
            result['replacement_lift_m']=float(replacement[:,2].max()-np.median(replacement[:30,2]))
            result['replacement_final_xyz']=replacement[-1].tolist()
            result['final_lid_normalized']=trace[-1]['lid_norm']
            if result['isolated_suffix'] and (Path('/workspace/hero/training/seed/demo.h5')).is_file():
                import h5py
                with h5py.File('/workspace/hero/training/seed/demo.h5') as f:
                    goal=f['data/demo_0/pre_action_states/rigid_object/Chamber002/root_pose'][50,:3]
                result['replacement_final_target_error_mm']=float(1000*np.linalg.norm(replacement[-1]-goal))
        clock=np.array([r.get('clock',-1) for r in trace])
        for i,m in enumerate(marks):
            if m['phase']!='carry_sponge_to_floor':continue
            end=marks[i+1]['clock'] if i+1<len(marks) else np.inf
            pts=xyz[(clock>=m['clock']) & (clock<end)]
            if len(pts)>1:
                result['sponge_carry_xy_m']=float(np.linalg.norm(pts[-1,:2]-pts[0,:2]))
                result['sponge_carry_min_lift_m']=float(np.min(pts[:,2])-table)
    if marks:result['last_phase']=marks[-1]['phase']
    (d/'downstream-report.json').write_text(json.dumps(result,indent=2))
    print(d.name,json.dumps(result),flush=True)
    return result


if __name__=='__main__':report(Path(sys.argv[1]))
