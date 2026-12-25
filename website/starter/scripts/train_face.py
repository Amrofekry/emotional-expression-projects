"""Project 1: classify emotional expressions from face images.

    python scripts/train_face.py MANIFEST --model baseline
    python scripts/train_face.py MANIFEST --model resnet
    python scripts/train_face.py MANIFEST --model baseline --held-out   same test people as resnet
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from emobio.classical import hog, image_model, predict_people
from emobio.evaluate import evaluate, report
from emobio.manifest import encode_labels, load_manifest, subject_split


def read_image(path):
    img = cv2.imread(str(path))
    if img is None:
        raise IOError(f"Cannot read image {path}")
    return img


def run_baseline(df, y, args):
    X = np.stack([hog(cv2.cvtColor(read_image(p), cv2.COLOR_BGR2GRAY)) for p in df["path"]])
    return predict_people(image_model, X, y, df, args)


def run_resnet(df, y, n_classes, args):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms as T

    from emobio.networks import face_network, predict, train

    torch.manual_seed(args.seed)
    normalize = [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    size = args.image_size
    augment = T.Compose([T.ToPILImage(), T.RandomResizedCrop(size, (0.8, 1.0), (0.9, 1.1)),
                         T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2), *normalize])
    plain = T.Compose([T.ToPILImage(), T.Resize((size, size)), *normalize])

    class Faces(Dataset):
        def __init__(self, rows, transform):
            self.rows, self.transform = rows, transform

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            r = self.rows[i]
            rgb = cv2.cvtColor(read_image(df["path"][r]), cv2.COLOR_BGR2RGB)
            return self.transform(rgb), int(y[r])

    split = subject_split(df, seed=args.seed)
    make = lambda rows, tf, shuffle: DataLoader(
        Faces(rows, tf), args.batch, shuffle=shuffle, num_workers=args.workers,
        drop_last=shuffle and len(rows) > args.batch)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"ResNet-18 on {device}: " + ", ".join(f"{k} {len(v)}" for k, v in split.items()) + " images")
    net = train(face_network(n_classes, not args.from_scratch), make(split["train"], augment, True),
                make(split["val"], plain, False), y[split["val"]], args.epochs, args.lr, device)
    torch.save(net.state_dict(), Path(args.out) / "face_resnet.pt")
    return predict(net, make(split["test"], plain, False), device), split["test"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest")
    p.add_argument("--model", choices=["baseline", "resnet"], default="baseline")
    p.add_argument("--out", default="results")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--folds", type=int, default=5, help="baseline only")
    p.add_argument("--held-out", action="store_true",
                   help="baselines: score only the test people the network uses, for a fair comparison")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--from-scratch", action="store_true", help="do not download ImageNet weights")
    args = p.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)

    df = load_manifest(args.manifest)
    y, classes = encode_labels(df)
    if args.model == "baseline":
        pred, rows = run_baseline(df, y, args)
    else:
        pred, rows = run_resnet(df, y, len(classes), args)
    result = evaluate(y[rows], pred, df["subject_id"].to_numpy()[rows], classes, args.seed)
    suffix = "_heldout" if args.held_out and args.model == "baseline" else ""
    report(f"face_{args.model}{suffix}", result, classes, args.out)
