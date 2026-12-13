import json
import os
import sys
from pathlib import Path

import cv2
import grpc
import numpy as np
import torch
from safetensors.torch import load_file
from lerobot.policies.act.modeling_act import ACTPolicy

root = Path(os.environ["HERO"])
sys.path[:0] = [str(root / "repo"), str(root / "repo/examples/policy_docker")]
from example_policy import decode
from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.grpc_policy import PolicyClient

checkpoint = root / "weights/act-40000"
policy = ACTPolicy.from_pretrained(str(checkpoint)).cuda().eval()
stats = load_file(str(next(checkpoint.glob("*step_3*.safetensors"))), device="cuda")
out = load_file(str(next(checkpoint.glob("*step_0*.safetensors"))), device="cuda")

@torch.inference_mode()
def predict(obs):
    state = "observation.state"
    batch = {state: torch.from_numpy(obs["joint_pos"]).cuda()[None]}
    for camera in ("first_person_camera_rgb", "left_hand_camera_rgb", "right_hand_camera_rgb"):
        img = cv2.resize(obs[camera], (224, 224), interpolation=cv2.INTER_AREA)
        batch["observation.images." + camera] = torch.from_numpy(img).cuda().permute(2,0,1)[None].float()/255
    for key in batch:
        batch[key] = (batch[key]-stats[key+".mean"])/(stats[key+".std"]+1e-8)
    action = policy.select_action(batch) * out["action.std"] + out["action.mean"]
    row = action[0].cpu().numpy()
    assert row.shape == (20,) and np.isfinite(row).all()
    return row

def run():
    channel = grpc.insecure_channel(os.environ.get("ECM27_EVAL_ENDPOINT", "127.0.0.1:50000"), options=[("grpc.max_receive_message_length", 64 << 20)])
    grpc.channel_ready_future(channel).result(timeout=900)
    client = PolicyClient(channel)
    trans = client.get_observation(pb.Empty(), timeout=300)
    policy.reset()
    step = 0
    while True:
        assert len(trans.observations) == 1
        obs = decode(trans.observations[0])
        action = predict(obs)
        try:
            trans = client.step(pb.ActionBatch(actions=[pb.Action(values=action.tolist())]), timeout=300)
        except grpc.RpcError as exc:
            if exc.code() != grpc.StatusCode.FAILED_PRECONDITION:
                raise
            trans = client.get_observation(pb.Empty(), timeout=300)
            if not (any(trans.terminated) or any(trans.truncated)):
                raise
        step += 1
        if step == 1 or step % 30 == 0:
            view = Path(os.environ.get("ACT_PREVIEW_DIR", root / "preview"))
            cv2.imwrite(str(view / "next.jpg"), cv2.cvtColor(obs["first_person_camera_rgb"], cv2.COLOR_RGB2BGR))
            (view / "next.jpg").replace(view / "camera.jpg")
            (view / "next.json").write_text(json.dumps(dict(step=step,run=os.environ["RUN_NAME"])))
            (view / "next.json").replace(view / "progress.json")
        if step == 1 or step % 100 == 0 or any(trans.terminated) or any(trans.truncated):
            print(json.dumps(dict(steps=step,terminated=list(trans.terminated),truncated=list(trans.truncated))),flush=True)
        if any(trans.terminated) or any(trans.truncated):
            break

if __name__ == "__main__":
    run()
