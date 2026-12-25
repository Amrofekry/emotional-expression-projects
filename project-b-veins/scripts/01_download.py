"""Download the two open datasets used in this feasibility study.

1. Dorsal hand vein images (Wilches-Bernal et al., 2020), near-infrared, 138 + 113 people.
2. CASE (Sharma et al., 2019): blood volume pulse of 30 people while they watched films
   chosen to be amusing, boring, relaxing or scary. Each raw text file is about 200 MB, so
   only the needed columns are kept, resampled from 1000 Hz to 100 Hz.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.signal import decimate

from veinemo.lfs import clone, fetch_all, pointer

VEINS = "https://github.com/wilchesf/dorsalhandveins.git"
CASE = "https://gitlab.com/karan-shr/case_dataset.git"


def shrink(path):
    """sub1_DAQ.txt -> sub1.npz with ecg, bvp, rsp and skt at 100 Hz."""
    raw = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2, 4, 5], dtype=np.float64).to_numpy()
    time, signals = raw[:, 0], raw[:, 1:]
    grid = np.arange(time[0], time[-1], 0.001)  # the logger skips a few samples; restore even spacing
    even = np.stack([np.interp(grid, time, s) for s in signals.T])
    slow = decimate(even, 10, ftype="fir", zero_phase=True, axis=1).astype(np.float32)
    np.savez_compressed(path.with_name(path.name.replace("_DAQ.txt", ".npz")), start=grid[0], hz=100.0,
                        **dict(zip(["ecg", "bvp", "rsp", "skt"], slow)))
    path.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    veins = a.out / "veins"
    if not (veins / "DorsalHandVeins_DB2_png").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", VEINS, str(veins)], check=True)
        subprocess.run(["git", "-C", str(veins), "sparse-checkout", "set", "DorsalHandVeins_DB1_png",
                        "DorsalHandVeins_DB2_png"], check=True)
    print("vein images:", len(list(veins.glob("*_png/*.png"))))
    repo = clone(CASE, a.out / "case_repo")
    jobs = {}
    for f in sorted((repo / "data/raw/physiological").glob("sub*_DAQ.txt")):
        if not (a.out / "case" / f.name.replace("_DAQ.txt", ".npz")).exists():
            jobs[a.out / "case" / f.name] = pointer(f)
    failed = fetch_all(CASE, jobs, workers=2, done=shrink)
    for name, why in failed:
        print("FAILED", name, why)
    print("CASE recordings:", len(list((a.out / "case").glob("sub*.npz"))))
    sys.exit(bool(failed))
