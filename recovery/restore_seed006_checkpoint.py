"""Restore the latest verified development snapshot over a seed_005 workspace."""
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import seed006


def restore(bundle, root, cache):
    root = root.resolve()
    expected = seed006.hashes(bundle / "SHA256SUMS")
    paths = [bundle / n for n in ("revision_history.zip", "revision_update.zip")]
    for path in paths:
        if seed006.sha(path) != expected[path.name]:
            raise ValueError(f"Archive checksum differs for {path.name}")
    with zipfile.ZipFile(paths[0]) as base, zipfile.ZipFile(paths[1]) as delta:
        old = {v["path"]: v for v in json.loads(base.read("revision06-inventory.json"))}
        new = json.loads(delta.read("revision06-inventory.json"))
        updates = set(delta.namelist())
        for row in new:
            name = row["path"]
            relative = PurePosixPath(name)
            dest = root.joinpath(*relative.parts).resolve()
            if relative.is_absolute() or ".." in relative.parts or not dest.is_relative_to(root):
                raise ValueError(f"Unsafe restore path {name}")
            data = (delta if name in updates else base).read(name)
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Payload checksum differs for {name}")
            if dest.exists():
                value = seed006.sha(dest)
                if value == row["sha256"]:
                    continue
                known = {row.get("prior_sha256"), old.get(name, {}).get("sha256")}
                if relative.parts[0] != "logs" and value not in known:
                    raise ValueError(f"Existing local changes preserved in {name}")
                backup = cache / "before-checkpoint" / value / relative
                if not backup.resolve().is_relative_to(root):
                    raise ValueError("Invalid recovery directory")
                backup.parent.mkdir(parents=True, exist_ok=True)
                if not backup.exists():
                    shutil.copy2(dest, backup)
                if seed006.sha(backup) != value:
                    raise ValueError(f"Original copy differs for {name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
                temp.write(data)
            Path(temp.name).replace(dest)
    return len(new)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "seed/seed_006_work"
    count = restore(folder, seed006.root, seed006.cache)
    print(f"Restored {count} verified files to {seed006.root}")
