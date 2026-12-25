"""Train one network. Every run writes runs/NAME/model.pt and runs/NAME/history.json."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch

from fer.training import train

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--model", default="resnet18", choices=["small_cnn", "resnet18", "mobilenet_v3_large", "efficientnet_b0"])
    p.add_argument("--scratch", action="store_true", help="start from random weights instead of ImageNet")
    p.add_argument("--leaky", action="store_true", help="split clips at random, so actors appear on both sides (a wrong design)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    df = pd.read_csv(a.data / "clips.csv", index_col="row")
    faces = np.load(a.data / "faces.npy", mmap_mode="r")
    split = df["split"].to_numpy(str)
    if a.leaky:  # same set sizes, but clips are dealt out at random
        used = np.flatnonzero(split != "none")
        split[used] = np.random.default_rng(a.seed).permutation(split[used])
        (a.runs / a.name).mkdir(parents=True, exist_ok=True)
        np.save(a.runs / a.name / "leaky_split.npy", split)
    best = train(faces, df["label"].to_numpy(), np.flatnonzero(split == "train"), np.flatnonzero(split == "val"),
                 a.runs / a.name, a.model, not a.scratch, a.lr, a.weight_decay, a.epochs, seed=a.seed,
                 log=lambda s: print(s, flush=True))
    print(f"{a.name}: best validation balanced accuracy {best:.3f}")
