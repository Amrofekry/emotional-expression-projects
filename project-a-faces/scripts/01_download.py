"""Download the CREMA-D videos and tables from the authors' own GitLab mirror (about 2 GB)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fer.lfs import clone, fetch_all, pointer

URL = "https://gitlab.com/cs-cooper-lab/crema-d-mirror.git"

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    repo = clone(URL, a.out / "repo")
    jobs = {a.out / "video" / f.name: pointer(f) for f in sorted((repo / "VideoFlash").glob("*.flv"))}
    failed = fetch_all(URL, {k: v for k, v in jobs.items() if v}, a.workers)
    for name, why in failed:
        print("FAILED", name, why)
    print("CREMA-D is licensed under the Open Database License. Its authors ask users to fill in the "
          "form linked in their README.")
    sys.exit(bool(failed))
