---
pretty_name: ECM 2027 chamber service, continuous manipulation seed
task_categories:
- robotics
tags:
- imitation-learning
- bimanual-manipulation
- simulation
---

# Chamber service seed

One continuous, locally scored 13/13 simulator demonstration from the public Batch 1 reference initial state. The 19-dimensional official control interface, CPU physics, RTX rendering and free mobile base were used. The privileged collection controller uses simulation state for supervision. This is a training demonstration. It measures one initial condition and is not an official leaderboard evaluation.

## Training

Open `demo.h5` at `data/demo_0`. Observations precede their matching actions at 50 Hz. All nine official observation fields are present, including a 480x640 first-person RGB image and two 224x224 wrist RGB images. Actions contain the left and right base-relative absolute IK targets (xyz, xyzw), two grippers and three base commands. Indices 16 to 18 are zero during manipulation. `obs/actions[t]` contains the preceding command. The initial state, 16 pre-action and post-action state fields, final observation and pre-reset terminal state are included.

`skills.json` has 11 manipulation skills and half-open index ranges. Use `manipulation_index.npz` to select aligned observation indices, skill IDs and 16-component targets. Sample temporal windows within each range. BASE and SETTLE intervals are preserved in the full episode. `segments.csv` gives the role of each arm, physical base displacement and residual rotation in every segment. World-frame motion of an inactive arm may persist under load even when its command is held constant.

## Augmentation

`augmentation.h5` contains measured left/right EEF poses, commanded left/right poses, gripper commands, object transforms, subtask signals and range-start-relative targets. `scene.json` records joint names and independent lid-FK calibration measurements. Run `python examples.py . --skill pick_sponge` to read a window and validate an identity retarget. Pass a new reference frame and docked base frame to `retarget` for a candidate action. Check reachability, collision, bilateral contact, task scoring, and the wipe interval again in the official simulator for every augmented rollout. The HDF5 sidecar can be read directly by the example; using Isaac Lab SkillGen's generator requires a chamber-specific environment adapter and planner.

## Recollection and provenance

Unzip `collection_code.zip` under `/workspace/hero` on the restored host. Use the official commit and original archive pinned in `provenance.json`; `python fetch_reference.py` fetches that single original archive. Run `bash seed_full/complete13/recollect.sh` once the official simulator environment is installed. New runs write to separate timestamped directories. The exact installed environment and prior work are backed up in the companion setup repository.

`official_result.json` contains the evaluator's per-point flags. `opening_metrics.json` gives the bilateral contact measurements. `audit.json` distinguishes total contact time from the longest uninterrupted interval. `demo.mp4` shows all three recorded cameras. `quality.json` records frame decoding and state alignment. `SHA256SUMS` covers all distributed files.

Use `python make_candidates.py . wipe_front trial.npz --translate 0.01 0 0` for an offline retargeting example. Run `ECM_SEED_H5=/absolute/path/demo.h5 bash seed_full/complete13/replay.sh` inside the restored workspace to try the complete action trace.

Recorded 16214 actions over 324.28 simulated seconds.


## Right-arm posture revision

The three camera streams are recorded directly from the official simulator. See posture_comparison.json for measured joint-limit margins and optical roll by segment, clearance.json for contacts, and review_wrist.mp4 for synchronized stage comparisons. Roll is only classified when the world vertical has at least 0.35 projection in the image plane. The 5-degree threshold measures proximity to a joint stop. The archive includes the fixed recipe and the collector.
