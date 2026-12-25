"""Reclaim closed pilot weights after anonymous verification of every published shard."""
import hashlib
import json
import os
import time
from pathlib import Path

from huggingface_hub import HfApi

root = Path("/workspace/hero/training/runs")
api = HfApi(token=False)

def archive(group):
    run = root / (group + "-pilot")
    marker = run / "archive.json"
    if marker.exists():
        return True
    if not (run / "done.json").is_file():
        return False
    repo = f"HYHero/sgeai-1213-gr00t-n17-{group}-v4"
    info = api.model_info(repo, revision="pilot-100", files_metadata=True)
    files = {f.rfilename: f for f in info.siblings}
    checkpoint = run / "checkpoint-100"
    index = "model.safetensors.index.json"
    if info.private or index not in files or "inputs.json" not in files:
        return False
    names = sorted(set(json.loads((checkpoint / index).read_text())["weight_map"].values()))
    receipt = {"repository": repo, "revision": info.sha, "sha256": {}}
    remove = []
    for name in names:
        source = checkpoint / name
        alias = run / name
        if name not in files or not files[name].lfs:
            return False
        if not source.is_file():
            if (run / "archive-pending.json").is_file():
                old = json.loads((run / "archive-pending.json").read_text())
                if old["revision"] == info.sha and old["sha256"][name] == files[name].lfs.sha256 and not alias.exists():
                    receipt["sha256"][name] = old["sha256"][name]
                    continue
            raise RuntimeError("pilot shard missing without receipt")
        if alias.exists() and not source.samefile(alias):
            return False
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != files[name].lfs.sha256 or files[name].size != source.stat().st_size:
            raise ValueError(name)
        receipt["sha256"][name] = digest
        remove.extend((alias, source))
    pending = run / "archive-pending.json"
    pending.write_text(json.dumps(receipt, indent=2))
    for path in remove:
        path.unlink(missing_ok=True)
    os.replace(pending, marker)
    print(group, "archived", info.sha, flush=True)
    return True

pending = {"sponge", "wipe"}
while pending:
    for group in pending.copy():
        try:
            if archive(group):
                pending.remove(group)
        except Exception as exc:
            print(group, type(exc).__name__, flush=True)
    if pending:
        time.sleep(90)
