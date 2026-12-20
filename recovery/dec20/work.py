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
        source = probe.read_text()
        for before, after in [
            ('reset(g,dict(dx=pad[0],dy=pad[1],yaw=layout["yaw"] if free_sponge else 0.,offsets=offsets))', prefix),
            ('obs=None;last=source[0].copy();base_anchor=None;prevslot=-1',
             "obs=prefix_obs if name=='set_down_sponge' else None;last=(prefix_cmd if name=='set_down_sponge' else source[0]).copy();base_anchor=None;prevslot=-1"),
            ('if name=="install_new_part":checks["orientation"]', '''if name=='set_down_sponge':
            separation=np.linalg.norm(held[:,:3,3],axis=1)
            checks.update(previous_wipe=longest>=125,table_height=abs(pts[-1,2]-expected[2])<.01,
                          hand_retracted=bool(len(opened) and separation[-1]>separation[opened[0]]+.02))
            report.update(prefix_contact_steps=longest,actual_prefix_grip=prefix_grip.tolist(),prefix_start=wipe_start)
        if name=="install_new_part":checks["orientation"]''')]:
            assert source.count(before)==1
            source=source.replace(before,after)
        # campaign_probe resolves wave5 through its parent's parent.
        linked = probe.with_name('campaign1220_setdown.py')
        linked.write_text(source)
        changes.append(("L/'campaign_probe.py'", "L/'campaign1220_setdown.py'"))
    execute(collector, changes, bindings)
