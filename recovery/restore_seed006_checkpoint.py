"""Apply the bundled seed-development checkpoint on top of the restored seed_005 workspace."""
from pathlib import Path
import shutil
import seed006

bundle = Path(__file__).resolve().parents[1] / "seed" / "seed_006_work"
source = bundle / "revision_history.zip"
expected = seed006.hashes(bundle / "SHA256SUMS")
if seed006.sha(source) != expected[source.name]:
    raise ValueError("Checkpoint SHA-256 differs")
seed006.cache.mkdir(exist_ok=True, parents=True)
cached = seed006.cache / source.name
if cached.exists() and seed006.sha(cached) != expected[source.name]:
    cached = seed006.cache / "checkpoint" / source.name
    seed006.cache = cached.parent
    seed006.cache.mkdir(exist_ok=True)
if not cached.exists():
    shutil.copyfile(source,cached)
seed006.restore_experiments(expected)
print("Restored verified workspace files to",seed006.root)
