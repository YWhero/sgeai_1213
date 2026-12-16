"""Export manipulation clips and their shared rollout provenance before raw cleanup."""
import json
import uuid

import h5py
import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation


FACES = (("left", "wipe_wall_x_neg", 0), ("back", "wipe_wall_y_pos", 3),
         ("right", "wipe_wall_x_pos", 1))


def export_faces(capture, destination, row, report, audit):
    trace = capture["wall_trace"]
    frames = trace["frame"][:]
    stages = trace["segment"].asstr()[:]
    assert np.all(np.diff(frames) == 1)
    spans = {}
    for name, label, _ in FACES:
        indices = np.flatnonzero(stages == label)
        assert len(indices) and np.all(np.diff(indices) == 1)
        spans[name] = (int(indices[0]), int(indices[-1] + 1))
    assert spans["left"][1] == spans["back"][0]
    bridge = slice(spans["back"][1], spans["right"][0])
    labels = stages[bridge]
    assert list(dict.fromkeys(labels)) == [
        "raise_for_right_dock", "dock_front_for_right_wall", "settle_dock_front_for_right_wall"]
    settle = labels == "settle_dock_front_for_right_wall"
    assert settle.sum() >= 75 and not trace["action"][bridge][settle, 16:].any()
    run = uuid.uuid4().hex
    info = dict(rollout_id=run, source=row["source"], layout=row["layout"], split=row["split"],
                condition=row["condition"], variant=report["variant"], connected_physics_pass=bool(report["passed"]),
                transition_frames=[int(frames[bridge.start]), int(frames[bridge.stop])], faces={})
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".partial")
    try:
        with h5py.File(tmp, "w") as out:
            capture.copy(trace, out, name="wall_trace")
            out.attrs["joint_names"] = capture.attrs["joint_names"]
            for name, _, face in FACES:
                i, j = spans[name]
                s = slice(i, j)
                start, stop = int(frames[i]), int(frames[j-1])+1
                mask = trace["face"][s] == face
                edges = np.diff(np.r_[False, mask, False].astype(int))
                xyz = trace["sponge_after"][s, :3]
                tangent = [0, 2] if name == "back" else [1, 2]
                widths = [pdist(xyz[a:b, tangent]).max()*1000 for a, b in
                          zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)) if b-a >= 125]
                base = np.vstack((trace["base_before"][i], trace["base_after"][s]))
                yaw = np.unwrap(Rotation.from_quat(base[:, 3:]).as_euler("xyz")[:, 2])
                drift = float(np.linalg.norm(base[:, :2]-base[0, :2], axis=1).max()*1000)
                angle = float(np.rad2deg(np.abs(yaw-yaw[0]).max()))
                group = next(g for g in capture["data"].values()
                             if g.attrs["source_range"][0] <= start and stop <= g.attrs["source_range"][1])
                offset = int(group.attrs["source_range"][0])
                first = start-offset
                hand = group["obs/eef_pos"][first, 1]
                rotation = Rotation.from_quat(group["obs/eef_quat"][first, 1])
                initial = rotation.inv().apply(group["qa/pre_action_object_pose"][first, :3]-hand)
                slip = float(np.linalg.norm(trace["grasp_offset"][s]-initial, axis=1).max()*1000)
                cmd = trace["action"][s]
                passed = bool(max(widths, default=0) >= 20 and drift < 28 and angle < 5 and slip < 35
                              and not cmd[:, 16:].any() and np.all(cmd[:, 15] == cmd[0, 15])
                              and cmd[0, 15] < 0 and np.allclose(cmd[:, :7], cmd[0, :7], atol=1e-5)
                              and np.all(cmd[:, 14] == cmd[0, 14]))
                entry = dict(frames=[start, stop], span_mm=float(max(widths, default=0)),
                             base_mm=drift, yaw_deg=angle, slip_mm=slip, accepted=passed)
                info["faces"][name] = entry
                if not passed:
                    continue
                # Reuse the normal image, finite-value and obs/action alignment audit per face.
                target = out.create_group("faces/"+name+"/data/demo_0")
                for key in ["actions"]+["obs/"+k for k in group["obs"]]:
                    src = group[key]
                    ds = target.create_dataset(key, (stop-start, *src.shape[1:]), dtype=src.dtype,
                                               chunks=(1, *src.shape[1:]), compression="lzf")
                    for t in range(0, stop-start, 16):
                        n = min(16, stop-start-t)
                        ds[t:t+n] = src[first+t:first+t+n]
                if not audit(out["faces/"+name]):
                    del out["faces/"+name]
                    entry["accepted"] = False
                    entry["failed_audit"] = True
            out.attrs["metadata"] = json.dumps(info)
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)
    return info
