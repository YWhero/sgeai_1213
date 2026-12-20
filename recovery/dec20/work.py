"""Execute one independent pilot in an already running official environment."""
import json
import os
import runpy
from pathlib import Path

import h5py
import numpy as np


root = Path("/workspace/hero")
campaign = root / "campaign1220"
pilot = root / "augmentation/seed006_pilot"
script = Path(__file__).resolve().parent
phase = os.environ["HERO_PHASE"]
day_plan = json.loads(Path(os.environ['HERO_DAY_PLAN']).read_text()) if os.environ.get('HERO_DAY_PLAN') else None


def execute(path, replacements, bindings):
    source = path.read_text()
    for before, after in replacements:
        assert source.count(before) == 1, before
        source = source.replace(before, after)
    exec(compile(source, str(path), "exec"), dict(bindings, __file__=str(path)))


bindings = dict(env=env, raw=raw, task=task)
if phase.startswith("floor"):
    pending = phase == 'floor_control'
    cases = [('reverse3_control', .003, -1)] if pending else [
        ('floor_1220_%02d' % i, d / 1000, -1)
        for i, d in enumerate([3., 3., 3., 3.])]
    work = campaign / "floor"
    if phase[-2:] in [side+str(n) for side in 'ab' for n in range(3)]:
        work=campaign/phase
        cases=[(phase+'_'+str(i),.003,-1) for i in range(4)]
    if day_plan:
        work=campaign/day_plan['batch']
        cases=[(r['name'],r['depth_m'],-1) for r in day_plan['cases']]
    work.mkdir(exist_ok=True)
    execute(script / 'wave_floor.py', [
        ('work=pilot/"wave2"/"floor"', 'work=Path(' + repr(str(work)) + ')'),
        ('work.parent/"floor_probe.py"', repr(str(script / 'floor_probe.py'))),
        ('[("forward2",.002,1),("reverse3",.003,-1),("forward1p5",.0015,1),("reverse2p5",.0025,-1)]', repr(cases)),
        ('d=file.create_group("data/demo_0")',
         'file.attrs["joint_names"]=json.dumps(list(raw.scene["robot"].data.joint_names))\n        d=file.create_group("data/demo_0")'),
    ], bindings)
    execute(script / 'audit_floor_capture.py', [
        ('Path("/workspace/hero/augmentation/seed006_pilot/wave2/floor")', 'Path(' + repr(str(work)) + ')'),
    ], {})
else:
    collector = pilot / 'diverse_campaign/collect.py'
    probe = pilot / 'linked-improvement/campaign_probe.py'
    changes = []
    if phase.startswith('wall'):
        def verify_links(cap, info):
            trace = cap['wall_trace']
            stages = trace['segment'].asstr()[:]
            links = {}
            for a, b in [('x_neg', 'y_pos'), ('y_pos', 'x_pos')]:
                i = int(np.flatnonzero(stages == 'wipe_wall_' + a)[-1])
                j = int(np.flatnonzero(stages == 'wipe_wall_' + b)[0])
                gap = float(np.linalg.norm(trace['base_after'][i:j, :3] - trace['base_before'][i+1:j+1, :3], axis=1).max() * 1000)
                offset = trace['grasp_offset'][i:j+1]
                slip = float(np.linalg.norm(offset - offset[0], axis=1).max() * 1000)
                grip = trace['action'][i:j+1, 15]
                links[a+'_'+b] = dict(gap_mm=gap, slip_mm=slip, passed=bool(gap < .1 and slip < 35 and (grip == grip[0]).all() and grip[0] < 0))
            info['links'] = links
            return all(x['accepted'] for x in info['faces'].values()) and all(x['passed'] for x in links.values())
        bindings['verify_links'] = verify_links
        changes.append(("row['face_archive']=str", "report['checks']['faces_and_links']=verify_links(cap,row['face_clips'])\n     report['passed']=all(report['checks'].values())\n     row['face_archive']=str"))
        if phase.startswith('wall_bank'):
            original = probe.read_text()
            marker = '        if mode=="MANIP" and np.any(cmd[16:])'
            assert original.count(marker)==1
            # Switch only the active right-hand target in MANIP. All base and
            # settle commands and the live physical state are carried by the official worker.
            insert = """        if t==first:
            from runpy import run_path
            choose=run_path('/workspace/hero/campaign1220/dec20/wall_bank.py')['choose']
            held_now=np.linalg.solve(hand,pose(body(asset)))[:3,3]
            bank_first,bank_actions,bank_info=choose(Path('/workspace/hero/campaign1220/reference'),root,held_now)
            assert bank_first==first
        if first<=t<end and mode=='MANIP' and active in ('right','both'):
            recorded=bank_actions[t-bank_first]
            assert recorded[15]<0 and not recorded[16:].any()
            # Body-frame commands reproduce the donor's response to contact;
            # a second world-to-body compensation would undo that response.
            cmd[7:14]=recorded[7:14]
"""
            original=original.replace(marker,insert+marker)
            if phase in ('wall_bank_feedback_control','wall_bank_day'):
                # Compare bounded translational correction to the failed direct
                # replay of donor 31013. Keep orientation, docking and grip unchanged.
                donor=day_plan['donor'] if day_plan else 31013
                original=original.replace('root,held_now)',f'root,held_now,case={donor})')
                original=original.replace('assert bank_first==first', """assert bank_first==first
            with np.load('/workspace/hero/campaign1220/reference/walls/case_31013.npz') as archive:
                donor_roots=archive['base_before']
            cap_mm=[3.,6.][j-1221000]
            bank_info['position_correction_cap_mm']=cap_mm""")
                original=original.replace('cmd[7:14]=recorded[7:14]',"""cmd[7:14]=recorded[7:14]
            reference_world=(pose(donor_roots[t-bank_first])@pose(recorded[7:14]))[:3,3]
            current=pose(root)
            target=current[:3,:3].T@(reference_world-current[:3,3])
            correction=target-recorded[7:10]
            cmd[7:10]+=correction*min(1.,cap_mm*.001/max(np.linalg.norm(correction),1e-9))""")
            if day_plan:
                original=original.replace('walls/case_31013.npz',f'walls/case_{donor}.npz')
                original=original.replace('cap_mm=[3.,6.][j-1221000]',f"cap_mm={day_plan['cap_mm']!r}")
                original=original.replace('target=current[:3,:3].T@(reference_world-current[:3,3])',
                    "target=current[:3,:3].T@(reference_world-current[:3,3])\n            layout_step=np.r_[np.asarray(layout['chamber'])-[-.002,-.004],0.]\n            cmd[7:10]+=min(1.,(t-first)/50.)*(current[:3,:3].T@layout_step)")
            marker="    if wall_trace is not None:\n        trace = dest.create_group"
            assert original.count(marker)==1
            original=original.replace(marker,"    report.update(wall_bank=bank_info,generator='recorded successful right-arm actions')\n"+marker)
            variant=probe.with_name('campaign1220_bank_'+(day_plan['batch'] if day_plan else phase)+'.py')
            variant.write_text(original)
            changes.extend([("L/'campaign_probe.py'",f"L/{variant.name!r}"),
                            ("cap.attrs['joint_names']=", "row.update(generator=report['generator'],source='seed_006 / case_'+str(report['wall_bank']['donor']))\n    cap.attrs['joint_names']=")])
    else:
        # The wipe and set-down use one scene. Replay the prefix through physics
        # before the first docking action, without restoring the hand or sponge at the boundary.
        prefix = """if name=='set_down_sponge':
            wipe_start=START['wipe_front']
            reset.__globals__['first_dock']=wipe_start
            reset(g,dict(dx=0.,dy=0.,yaw=0.,offsets=offsets))
            streak=longest=0
            for prefix_cmd in g['actions'][wipe_start:begin]:
                assert prefix_cmd[15]<0
                prefix_obs=step(prefix_cmd)
                observed=check_wall(body(asset)[:3],origin)
                streak=streak+1 if observed==2 else 0
                longest=max(longest,streak)
            prefix_hand=pose(np.r_[array(prefix_obs['eef_pos'])[0,1],array(prefix_obs['eef_quat'])[0,1]])
            prefix_grip=np.linalg.solve(prefix_hand,pose(body(asset)))
        else:
            reset(g,dict(dx=pad[0],dy=pad[1],yaw=layout["yaw"] if free_sponge else 0.,offsets=offsets))"""
        if phase in ('setdown_linked','setdown_yaw','setdown_day'):
            prefix=prefix.replace("for prefix_cmd in g['actions'][wipe_start:begin]:",
                """from runpy import run_path
            make_actions=run_path('/workspace/hero/campaign1220/dec20/front_prefix.py')['actions']
            face_streak=[];prefix_span=0.
            for prefix_cmd in make_actions(g,wipe_start,begin):""").replace('longest=max(longest,streak)',"""longest=max(longest,streak)
                if observed==2:
                    face_streak.append(body(asset)[[0,2]].copy())
                    if len(face_streak)>=125:
                        prefix_span=max(prefix_span,float(np.linalg.norm(np.asarray(face_streak)-face_streak[-1],axis=1).max()*1000))
                else:
                    face_streak=[]""")
        if day_plan:
            prefix=prefix.replace("for prefix_cmd in make_actions(g,wipe_start,begin):","""for ii,prefix_cmd in enumerate(make_actions(g,wipe_start,begin)):
                if ii>=11062-wipe_start:
                    delta=np.r_[np.asarray(layout['chamber'])-[-.002,-.004],0.]
                    prefix_cmd=prefix_cmd.copy()
                    prefix_cmd[7:10]+=min(1.,(ii-(11062-wipe_start))/50.)*R.from_quat(body('robot')[3:]).inv().apply(delta)""")
        source = probe.read_text()
        for before, after in [
            ('reset(g,dict(dx=pad[0],dy=pad[1],yaw=layout["yaw"] if free_sponge else 0.,offsets=offsets))', prefix),
            ('obs=None;last=source[0].copy();base_anchor=None;prevslot=-1',
             "obs=prefix_obs if name=='set_down_sponge' else None;last=(prefix_cmd if name=='set_down_sponge' else source[0]).copy();base_anchor=None;prevslot=-1"),
            ('if name=="install_new_part":checks["orientation"]', '''if name=='set_down_sponge':
            separation=np.linalg.norm(held[:,:3,3],axis=1)
            checks.update(previous_wipe=longest>=125,table_height=abs(pts[-1,2]-expected[2])<.01,
                          hand_retracted=bool(len(opened) and separation[-1]>separation[opened[0]]+.02))
            report.update(inherited_grasp='continuous final wipe',prefix_contact_steps=longest,actual_prefix_grip=prefix_grip.tolist(),prefix_start=wipe_start)
        if name=="install_new_part":checks["orientation"]''')]:
            assert source.count(before)==1
            source=source.replace(before,after)
        if phase in ('setdown_linked','setdown_yaw','setdown_day'):
            source=source.replace('previous_wipe=longest>=125','previous_wipe=longest>=125 and prefix_span>=20')
            source=source.replace("report.update(inherited_grasp='continuous final wipe'","report.update(front_donor=400,front_span_mm=prefix_span,inherited_grasp='continuous final wipe'")
        # campaign_probe resolves wave5 through its parent's parent.
        linked = probe.with_name('campaign1220_setdown_'+(day_plan['batch'] if day_plan else phase)+'.py')
        linked.write_text(source)
        changes.append(("L/'campaign_probe.py'", f"L/{linked.name!r}"))
    if day_plan:
        changes.append(("with h5py.File(tmp,'w') as cap:", "row['split']="+repr(day_plan['split'])+"\n   row['condition']['dock_variant']=api['generate'].__globals__['CASES'][case]\n   with h5py.File(tmp,'w') as cap:"))
    execute(collector, changes, bindings)
