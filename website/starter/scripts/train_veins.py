"""Project 2, step 2: classify emotional expressions from hand-vein signals.

    python scripts/train_veins.py MANIFEST --model frame      one still frame
    python scripts/train_veins.py MANIFEST --model temporal   pulse, vein contrast, motion
    python scripts/train_veins.py MANIFEST --model network    1-D network on the raw signals
Add --held-out to frame or temporal to score the same test people as network.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from emobio.classical import center_by_subject, feature_model, hog, image_model, predict_people
from emobio.evaluate import evaluate, report
from emobio.manifest import encode_labels, load_manifest, subject_split
from emobio.veins import load_signals, temporal_features


def run_network(signals, df, y, n_classes, args):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from emobio.networks import SignalNetwork, predict, train

    torch.manual_seed(args.seed)
    # Each clip is scaled by itself, so its absolute brightness (mostly identity) is gone.
    x = signals - signals.mean(axis=1, keepdims=True)
    x = x / (x.std(axis=1, keepdims=True) + 1e-6)
    x = torch.tensor(x, dtype=torch.float32).transpose(1, 2)
    target = torch.tensor(y, dtype=torch.long)
    split = subject_split(df, seed=args.seed)
    make = lambda rows, shuffle: DataLoader(TensorDataset(x[rows], target[rows]), args.batch, shuffle=shuffle,
                                            drop_last=shuffle and len(rows) > args.batch)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = train(SignalNetwork(x.shape[1], n_classes), make(split["train"], True),
                make(split["val"], False), y[split["val"]], args.epochs, args.lr, device)
    return predict(net, make(split["test"], False), device), split["test"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest")
    p.add_argument("--model", choices=["frame", "temporal", "network"], default="temporal")
    p.add_argument("--center-by-subject", action="store_true",
                   help="temporal only: subtract each person's own average (report it if used)")
    p.add_argument("--out", default="results")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--held-out", action="store_true",
                   help="baselines: score only the test people the network uses, for a fair comparison")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    args = p.parse_args()

    df = load_manifest(args.manifest)
    y, classes = encode_labels(df)
    signals, fps, middle = load_signals(args.manifest, df)
    subjects = df["subject_id"].to_numpy()
    if args.model == "frame":
        X = np.stack([hog(f) for f in middle])
        pred, rows = predict_people(image_model, X, y, df, args)
    elif args.model == "temporal":
        X = np.stack([temporal_features(s, fps) for s in signals])
        if args.center_by_subject:
            X = center_by_subject(X, subjects)
        pred, rows = predict_people(feature_model, X, y, df, args)
    else:
        pred, rows = run_network(signals, df, y, len(classes), args)
    result = evaluate(y[rows], pred, subjects[rows], classes, args.seed)
    name = f"veins_{args.model}" + ("_centered" if args.center_by_subject and args.model == "temporal" else "")
    if args.held_out and args.model != "network":
        name += "_heldout"
    report(name, result, classes, args.out)
