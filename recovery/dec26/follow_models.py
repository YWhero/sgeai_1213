"""Feed the second simulator lane from public immutable checkpoint revisions."""
import json
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path("/workspace/hero")
os.chdir(ROOT)

def lane_busy():
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", 50001)) == 0

def fetch(group):
    repo = f"HYHero/sgeai-1213-gr00t-n17-{group}-v4"
    api = HfApi(token=False)
    info = api.model_info(repo, revision="main", files_metadata=True)
    files = {f.rfilename: f for f in info.siblings}
    if "inputs.json" not in files or "model.safetensors.index.json" not in files:
        return False
    dest = ROOT / "training/models" / (group + "2000") / "latest"
    if not dest.exists() and shutil.disk_usage(ROOT).free < 18 * 2**30:
        raise RuntimeError("insufficient space for checkpoint")
    snapshot_download(repo, revision=info.sha, token=False, local_dir=dest, max_workers=3,
                      allow_patterns=["*.safetensors", "*.json", "README.md"])
    if "2000 optimizer updates" not in (dest / "README.md").read_text():
        raise ValueError("unexpected checkpoint step")
    index = json.loads((dest / "model.safetensors.index.json").read_text())
    for name in set(index["weight_map"].values()):
        if (dest / name).stat().st_size != files[name].size:
            raise ValueError(name)
    (dest / "revision.txt").write_text(info.sha)
    return True

awaited = ROOT / "results/matched-parts20k/finished"
while not awaited.exists():
    time.sleep(30)
pending = ["parts99k", "sponge", "wipe"]
attempts = {}
while pending:
    for group in pending.copy():
        model = group if group == "parts99k" else group + "2000"
        if group == "parts99k" and (ROOT / "results/paired-parts99k/client.log").is_file():
            if list((ROOT / "results/paired-parts99k").rglob("score.json")):
                pending.remove(group)
            continue
        if (ROOT / f"results/matched-{model}/finished").exists():
            pending.remove(group)
            continue
        if lane_busy() or time.monotonic() < attempts.get(model, 0):
            continue
        try:
            if group != "parts99k" and not fetch(group):
                continue
            subprocess.run(["bash", "training/run_20k_sim.sh", model], check=True)
            pending.remove(group)
        except Exception as exc:
            print(model, type(exc).__name__, str(exc)[:200], flush=True)
            attempts[model] = time.monotonic() + 300
    if pending:
        time.sleep(45)
