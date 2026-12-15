"""Short physical rollouts from the pre-dock checkpoint, using the official environment."""
import csv
import json
import shutil
from pathlib import Path
import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from robofinals.distributed.chamber_schema import OBSERVATION_SCHEMA

root = Path("/workspace/hero")
out = root / "augmentation/seed006_pilot"
seed = root / "seed_full/validated/seed_006"
first_dock, first_pick, stop_pick = 5769, 5935, 6199
hold = 35


def array(x):
    if hasattr(x, "torch"):
        x = x.torch
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def pose(values):
    matrix = np.eye(4)
    matrix[:3, 3] = values[:3]
    matrix[:3, :3] = Rotation.from_quat(values[3:7]).as_matrix()
    return matrix


def current_pose(asset):
    return array(raw.scene[asset].data.root_pose_w)[0].copy()


def cases():
    rows = list(csv.DictReader((root / "analysis/initial/report/episodes.csv").open()))
    batch = [r for r in rows if r["batch"] == "batch1"]
    donor = next(r for r in batch if r["episode"] == "ChamberServiceTask_1793172869923601")
    unique = {r["state"]: r for r in batch}
    ranked = []
    for key, row in unique.items():
        if key == donor["state"]:
            continue
        dx = float(row["x"]) - float(donor["x"])
        dy = float(row["y"]) - float(donor["y"])
        angle = (float(row["yaw_deg"]) - float(donor["yaw_deg"]) + 180) % 360 - 180
        ranked.append((np.hypot(dx, dy) / .06 + abs(angle) / 90, key, dx, dy, angle))
    ranked.sort()
    reserved = {r[1] for r in ranked[4::5]}
    available = [r for r in ranked if r[1] not in reserved]
    result = [dict(name="identity", state=donor["state"], fraction=0., dx=0., dy=0., yaw=0.)]
    for fraction in (.20, .50, 1.):
        for j in np.unique(np.linspace(0, len(available)-1, min(8, len(available))).astype(int)):
            _, key, dx, dy, angle = available[j]
            result.append(dict(name=f"s{key}_{int(fraction*100)}", state=key, fraction=fraction,
                               dx=fraction*dx, dy=fraction*dy, yaw=fraction*angle))
    (out / "cases.json").write_text(json.dumps(dict(train=result, reserved_batch1_states=sorted(reserved)), indent=2))
    return result


def reset_before_dock(g, item):
    env.reset()
    state = {kind: {name: {key: torch.as_tensor(field[first_dock:first_dock+1], device=raw.device)
                           for key, field in fields.items()} for name, fields in group.items()}
             for kind, group in g["pre_action_states"].items()}
    for asset_name, delta in item.get("offsets", {}).items():
        kind = "articulation" if asset_name == "Chamber001_01" else "rigid_object"
        position = state[kind][asset_name]["root_pose"]
        position[0, :2] += torch.as_tensor(delta, device=raw.device, dtype=position.dtype)
    pad = state["rigid_object"]["spongebody"]["root_pose"]
    value = array(pad)[0].copy()
    value[:2] += [item["dx"], item["dy"]]
    value[3:] = (Rotation.from_euler("z", item["yaw"], degrees=True) * Rotation.from_quat(value[3:])).as_quat()
    pad[0] = torch.as_tensor(value, device=raw.device)
    raw.scene.reset_to(state, is_relative=True)
    for name, asset in raw.scene.articulations.items():
        ids = list(range(len(asset.data.joint_names)))
        pos = [i for i in ids if name != "robot" or ("arm_joint" not in asset.data.joint_names[i] and asset.data.joint_names[i] not in ("right_gripper_joint","left_gripper_joint"))]
        vel = [i for i in ids if name != "robot" or asset.data.joint_names[i] not in ("wheel1_joint","wheel2_joint","wheel3_joint","wheel4_joint")]
        initial = g["initial_state/articulation/" + name]
        for subset, key, setter in [(pos, "joint_position", asset.set_joint_position_target_index),
                                    (vel, "joint_velocity", asset.set_joint_velocity_target_index)]:
            if subset:
                setter(target=torch.as_tensor(initial[key][:, subset], device=raw.device), joint_ids=subset)
    raw.scene.write_data_to_sim()
    raw.sim.forward()
    for _ in range(3):
        raw.sim.render()


def advance(action):
    obs, _, end, trunc, _ = env.step(torch.as_tensor(action[None], device=raw.device))
    if bool(end[0]) or bool(trunc[0]):
        raise RuntimeError("Episode ended during the local pick probe")
    return obs["policy"]


def run_pick(g, targets, item, capture=True):
    reset_before_dock(g, item)
    actions = g["actions"][first_dock:stop_pick]
    for t,action in enumerate(actions[:first_pick-first_dock]):
        cmd=action.copy()
        if t<86:
            cmd[16:18]+=np.asarray(item["dock_mm"])*.001*(1-np.cos(2*np.pi*(t+.5)/86))/(86*.02)
        else:
            assert not cmd[16:].any()
        obs = advance(cmd)
    reference = pose(current_pose("spongebody"))
    official = None
    if globals().get("official_builder") is not None:
        official = official_builder(g, reference, obs)
    start_base = current_pose("robot")
    n = stop_pick-first_pick
    buffers = {key: np.empty((n, *shape), dtype=dtype) for key, dtype, shape in OBSERVATION_SCHEMA} if capture else {}
    labels = np.empty((n, 19), np.float32)
    sponge_trace, hand_trace, base_trace, pre_base_trace = [], [], [], []
    initial_action = actions[first_pick-first_dock].copy()
    for i in range(n + hold):
        b = current_pose("robot")
        if i<n:pre_base_trace.append(b.copy())
        if i < n:
            action = actions[first_pick-first_dock+i].copy()
            target = np.linalg.inv(pose(b)) @ (official[i] if official is not None else reference @ targets[i])
            # Fade in the correction before the unchanged grasp approach to prevent an initial jump.
            donor = Rotation.from_quat(action[10:14])
            corrected = Rotation.from_matrix(target[:3,:3])
            f = min(1., i/40.)
            f = f*f*(3.-2.*f)
            action[7:10] += f*(target[:3,3]-action[7:10])
            action[10:14] = (donor * Rotation.from_rotvec(f*(donor.inv()*corrected).as_rotvec())).as_quat()
            assert np.allclose(action[:7], initial_action[:7]) and action[14] == initial_action[14] and not action[16:].any()
            for key in buffers:
                buffers[key][i] = array(obs[key])[0]
            labels[i] = action
        obs = advance(action)
        hand = pose(np.r_[array(obs["eef_pos"])[0,1], array(obs["eef_quat"])[0,1]])
        sponge = current_pose("spongebody")
        hand_trace.append(np.linalg.solve(hand, np.r_[sponge[:3], 1.])[:3])
        sponge_trace.append(sponge[:3])
        base_trace.append(current_pose("robot"))
    height = np.array(sponge_trace)[-hold:,2] - reference[2,3]
    slip = np.linalg.norm(np.array(hand_trace)[-hold:] - hand_trace[-hold], axis=1).max()
    bases = np.stack(base_trace)
    xy = np.linalg.norm(bases[:,:2] - start_base[:2], axis=1).max()
    dyaw = (Rotation.from_quat(bases[:,3:]).as_euler("xyz")[:,2]-Rotation.from_quat(start_base[3:]).as_euler("xyz")[2]+np.pi)%(2*np.pi)-np.pi
    closed = np.flatnonzero(labels[:,15] < 0)
    fixed = len(closed)>0 and np.all(labels[closed[0]:,15]==labels[closed[0],15])
    passed = bool(height.min() >= .025 and slip < .010 and fixed and xy <= .012 and np.max(np.abs(np.rad2deg(dyaw))) <= 2.)
    report = dict(**item, frames=n, min_hold_lift_mm=float(1000*height.min()), hold_slip_mm=float(1000*slip),
                  drive_mm=float(1000*xy), drive_deg=float(np.max(np.abs(np.rad2deg(dyaw)))),
                  passed=passed, hold_seconds=float(hold*raw.step_dt), actual_dock=start_base.tolist(),
                  actual_sponge=reference.tolist(), full_episode=False)
    if passed and capture:
        dest = out / (item["name"] + ".h5")
        with h5py.File(dest.with_suffix(".partial"), "w") as f:
            d = f.create_group("data/demo_0")
            for key, value in buffers.items():
                d.create_dataset("obs/"+key, data=value, compression="lzf", chunks=(1,*value.shape[1:]) if value.ndim==4 else True)
            d.create_dataset("actions", data=labels)
            d.create_dataset("qa/sponge_xyz_after_step", data=sponge_trace)
            d.create_dataset("qa/robot_pose_after_step", data=base_trace)
            d.create_dataset("qa/robot_pose_before_step", data=pre_base_trace)
            d.attrs["validation"] = json.dumps(report)
        dest.with_suffix(".partial").replace(dest)
    return report


with h5py.File(seed/"demo.h5") as h, h5py.File(seed/"augmentation.h5") as aug:
    skill = aug["skills/pick_sponge"]
    assert np.array_equal(skill["source_index"][:], np.arange(first_pick,stop_pick))
    right = skill["reference_relative_target"][:,1].astype("f8")
    journal = out/"pick_results.jsonl"
    previous = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if any(r["name"] == "identity" and not r["passed"] for r in previous):
        raise RuntimeError("Previously failed identity. Use a new experiment directory after diagnosing it.")
    done = {r["name"] for r in previous}
    for item in ([] if globals().get("PICK_LIBRARY_ONLY") else cases()):
        if item["name"] in done:
            continue
        if shutil.disk_usage(out).free < 2*1024**3:
            raise RuntimeError("Insufficient output space")
        result = run_pick(h["data/demo_0"], right, item)
        with journal.open("a") as stream:
            stream.write(json.dumps(result)+"\n")
        print("PICK", item["name"], result["passed"], round(result["min_hold_lift_mm"], 1), flush=True)
        if item["name"] == "identity" and not result["passed"]:
            raise RuntimeError("Identity pick failed physical checks. Review checkpoint and tracking before scaling.")
