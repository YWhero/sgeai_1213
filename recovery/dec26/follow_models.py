"""Feed the second simulator lane from public immutable checkpoint revisions."""
import json
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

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
    prefix = "best_validation/"
    if prefix+"validation.json" not in files:
        return None
    cache = ROOT / "training/models/public" / group
    record = hf_hub_download(repo, prefix+"validation.json", revision=info.sha, token=False, local_dir=cache)
    step = int(json.loads(Path(record).read_text())["step"])
    name = f"{group}-best-{step}"
    dest = ROOT / "training/models" / name / "latest"
    if not dest.exists() and shutil.disk_usage(ROOT).free < 18 * 2**30:
        raise RuntimeError("insufficient space for checkpoint")
    snapshot_download(repo, revision=info.sha, token=False, local_dir=cache, max_workers=3,
                      allow_patterns=[prefix+"*.safetensors", prefix+"*.json", prefix+"README.md"])
    dest.mkdir(parents=True,exist_ok=True)
    for src in (cache/"best_validation").iterdir():
        target=dest/src.name
        if src.is_file() and not target.exists():os.link(src,target)
    index = json.loads((dest / "model.safetensors.index.json").read_text())
    for shard in set(index["weight_map"].values()):
        if (dest / shard).stat().st_size != files[prefix+shard].size:
            raise ValueError(shard)
    (dest / "revision.txt").write_text(info.sha)
    print("Ready",name,info.sha,flush=True)
    return name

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
        if lane_busy() or time.monotonic() < attempts.get(group, 0):
            continue
        try:
            if group != "parts99k":
                model=fetch(group)
                if not model:continue
                if (ROOT / f"results/matched-{model}/finished").exists():
                    pending.remove(group)
                    continue
            subprocess.run(["bash", "training/run_20k_sim.sh", model], check=True)
            pending.remove(group)
        except Exception as exc:
            print(model, type(exc).__name__, str(exc)[:200], flush=True)
            attempts[group] = time.monotonic() + 300
    if pending:
        time.sleep(45)
