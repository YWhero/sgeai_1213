"""Restore the seed_006 workspace additions from the two public project archives."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

setup = Path(__file__).resolve().parents[1]
root = Path("/workspace/hero")
cache = root / "cache" / "recovery-seed006"
release = "https://github.com/YWhero/sgeai_1213/releases/download/hero-workspace-seed-006"
def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def collect(url, output, expected):
    if output.is_file() and sha(output) == expected:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.name + ".partial")
    subprocess.run(["curl", "-fLsS", "--retry", "4", "--retry-all-errors",
                    "-C", "-", "-o", str(pending), url], check=True)
    if sha(pending) != expected:
        raise ValueError("Checksum mismatch in " + pending.name)
    pending.replace(output)

def hashes(path):
    result = {}
    for line in path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert re.fullmatch(r"[a-zA-Z0-9_.-]+", name) and re.fullmatch("[a-f0-9]{64}", digest)
        result[name] = digest
    return result

def restore_experiments(manifest):
    archive = cache / "revision_history.zip"
    collect(release + "/" + archive.name, archive, manifest[archive.name])
    with zipfile.ZipFile(archive) as source:
        for item in json.loads(source.read("revision06-inventory.json")):
            relative = Path(item["path"])
            dest = (root / relative).resolve()
            if relative.is_absolute() or not dest.is_relative_to(root.resolve()):
                raise ValueError("Unsafe path in restore archive")
            if dest.exists():
                current = sha(dest)
                if current == item["sha256"]:
                    continue
                if current == item.get("prior_sha256"):
                    original = cache / "before-seed006" / relative
                    original.parent.mkdir(parents=True, exist_ok=True)
                    if not original.exists():
                        shutil.copy2(dest, original)
                    if sha(original) != current:
                        raise ValueError("Original backup differs for " + str(relative))
                elif relative.parts[0] == "logs":
                    dest = root / "seed_full/revision06/restored_logs" / relative.relative_to("logs")
                    if dest.exists():
                        if sha(dest) == item["sha256"]:
                            continue
                        raise ValueError("Saved log differs: " + str(relative))
                else:
                    raise ValueError("Local file differs, preserved: " + str(relative))
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".restore")
            with source.open(item["path"]) as stream, tmp.open("wb") as out:
                shutil.copyfileobj(stream, out)
            assert sha(tmp) == item["sha256"]
            tmp.replace(dest)

def restore_intermediate_stages(metadata, aliases_only=False):
    archive = metadata / "intermediate_stages.zip"
    expected = hashes(metadata / "intermediate_stages.sha256")
    if sha(archive) != expected[archive.name]:
        raise ValueError("Intermediate archive checksum differs")
    with zipfile.ZipFile(archive) as source:
        index = json.loads(source.read("inventory.json"))
        rows = index["aliases"] if aliases_only else index["files"] + index["aliases"]
        for row in rows:
            name = row["path"]
            match = re.fullmatch(r"seed_full/revision06/stage_(trial[0-9]{2})/([^/]+)", name)
            dest = (root / name).resolve()
            if not match or not dest.is_relative_to(root.resolve()):
                raise ValueError("Invalid intermediate artifact path")
            if dest.exists():
                if sha(dest) != row["sha256"]:
                    raise ValueError("Existing intermediate file differs: " + name)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if "source" in row:
                original = root / "seed_full/revision06" / match[1] / match[2]
                if original != root / row["source"] or not original.resolve().is_relative_to(root.resolve()):
                    raise ValueError("Invalid recording alias")
                if original.is_file():
                    if sha(original) != row["sha256"]:
                        raise ValueError("Restored recording checksum differs")
                    os.link(original, dest)
                continue
            tmp = dest.with_name(dest.name + ".restore")
            with source.open(name) as member, tmp.open("wb") as output:
                shutil.copyfileobj(member, output)
            if sha(tmp) != row["sha256"]:
                raise ValueError("Intermediate payload checksum differs: " + name)
            tmp.replace(dest)

def restore_attempt(name, manifest):
    assert re.fullmatch(r"trial[0-9]+", name)
    output = root / "seed_full" / "revision06" / name / "demo.h5"
    receipt = name + ".sha256"
    collect(release + "/" + receipt, cache / receipt, manifest[receipt])
    digest = (cache / receipt).read_text().split()[0]
    if output.is_file():
        if sha(output) == digest:
            return
        raise ValueError("Existing recording differs: " + name)
    parts = sorted(key for key in manifest if key.startswith(name + "-demo.h5.zst."))
    assert parts
    for part in parts:
        collect(release + "/" + part, cache / part, manifest[part])
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".h5.restore")
    with tmp.open("wb") as out:
        process = subprocess.Popen(["zstd", "-dc"], stdin=subprocess.PIPE, stdout=out)
        try:
            for part in parts:
                with (cache / part).open("rb") as stream:
                    shutil.copyfileobj(stream, process.stdin, 1024 * 1024)
        finally:
            process.stdin.close()
        assert process.wait() == 0
    assert sha(tmp) == digest
    tmp.replace(output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["seed", "work", "attempt"])
    parser.add_argument("attempts", nargs="*")
    args = parser.parse_args()
    metadata = setup / "seed" / "seed_006"
    if args.kind == "seed":
        names = hashes(metadata / "SHA256SUMS")
        ref = json.loads((metadata / "published.json").read_text())["commit"]
        assert re.fullmatch(r"[0-9a-f]{40}", ref)
        base = "https://huggingface.co/datasets/HYHero/ecm2027-seed13/resolve/" + ref + "/"
        dst = root / "seed_full" / "validated" / "seed_006"
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda pair: collect(base + pair[0], dst / pair[0], pair[1]), names.items()))
        shutil.copyfile(metadata / "SHA256SUMS", dst / "SHA256SUMS")
    else:
        archive_manifest = hashes(metadata / "restore-assets.sha256")
        if args.kind == "work":
            restore_experiments(archive_manifest)
            restore_intermediate_stages(metadata)
        else:
            if not args.attempts:
                raise SystemExit("Specify the trial to restore")
            for name in args.attempts:
                restore_attempt(name, archive_manifest)
            restore_intermediate_stages(metadata, aliases_only=True)
