"""Crop five aligned faces from every clip and assign actors to train, validation and test."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from numpy.lib.format import open_memmap

from fer.data import read_clips, split_actors
from fer.faces import POSITIONS, SIZE, FaceCropper, sample_frames

cropper = None


def start():
    global cropper
    torch.set_num_threads(1)
    cropper = FaceCropper()


def work(path):
    try:
        return cropper(sample_frames(path))
    except Exception as e:
        print(f"skipped {path}: {e!r}", flush=True)
        return None, 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    df = read_clips(a.raw)
    faces = open_memmap(a.out / "faces.npy", "w+", np.uint8, (len(df), len(POSITIONS), SIZE, SIZE, 3))
    found = np.zeros(len(df), int)
    paths = [a.raw / "video" / f"{c}.flv" for c in df["clip"]]
    with ProcessPoolExecutor(a.workers, initializer=start) as pool:
        for i, (crops, n) in enumerate(pool.map(work, paths, chunksize=8)):
            found[i] = n
            if n:
                faces[i] = crops
            if (i + 1) % 1000 == 0:
                print(f"{i + 1}/{len(df)}", flush=True)
    faces.flush()
    df["frames_with_face"] = found
    df["split"] = split_actors(df)
    df.loc[found == 0, "split"] = "none"
    df.to_csv(a.out / "clips.csv", index_label="row")
    print("frames with a detected face, per clip:", df["frames_with_face"].value_counts().to_dict())
    print(df.groupby("split").agg(clips=("clip", "size"), actors=("actor", "nunique")))
