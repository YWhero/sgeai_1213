"""Fetch one original demonstration and the inference files at fixed public revisions."""
import json
import os
from pathlib import Path
import subprocess
import tarfile

root = Path(os.environ["HERO"])
def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size:
        return
    part = dest.with_name(dest.name + ".part")
    subprocess.run(["curl", "--disable", "-fLsS", "--retry", "4", "-o", str(part), url], check=True)
    part.replace(dest)

model = "https://huggingface.co/sgeaichallenge/ecm27_sim_track/resolve/4afc1e0aaea0c6412944edbee8accc548cd03e92/checkpoint-40000/pretrained_model/"
for name in ("config.json", "model.safetensors", "policy_preprocessor.json",
             "policy_postprocessor.json", "policy_preprocessor_step_3_normalizer_processor.safetensors",
             "policy_postprocessor_step_0_unnormalizer_processor.safetensors", "train_config.json"):
    fetch(model + name, root / "weights/act-40000" / name)
episode = "ChamberServiceTask_1793172869923601"
data = root / "data"
if not (data / episode).exists():
    archive = root / "tmp" / (episode + ".tar.gz")
    fetch("https://huggingface.co/datasets/sgeaichallenge/ecm2027_sim_data/resolve/b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59/Roco_ChamberTask/batch1/" + archive.name, archive)
    import tempfile
    with tempfile.TemporaryDirectory(dir=data) as staging:
        with tarfile.open(archive) as stream:
            stream.extractall(staging, filter="data")
        sample = Path(staging) / episode
        if not (sample / "galbot_success.hdf5").is_file():
            raise ValueError("Unexpected archive layout")
        sample.rename(data / episode)
    archive.unlink()
config = json.loads((root / "repo/configs/evaluation/chamber_server.example.json").read_text())
config["layout"] = str(root / "repo/robofinals/data/assets/Scene/scene04_1.usd")
(root / "chamber.json").write_text(json.dumps(config, indent=2))
