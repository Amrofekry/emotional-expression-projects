"""Classify pictures from the command line:  python scripts/predict.py photo1.jpg photo2.jpg"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2

from fer.classifier import MODEL, Classifier

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("photos", nargs="+")
    p.add_argument("--model", type=Path, default=MODEL)
    a = p.parse_args()
    model, failed = Classifier(a.model), 0
    for f in a.photos:
        try:
            prob, _, _ = model(cv2.imread(f))
            print(f, " ".join(f"{k} {v:.2f}" for k, v in sorted(prob.items(), key=lambda kv: -kv[1])))
        except ValueError as e:
            failed += 1
            print(f"{f}: {e}", file=sys.stderr)
    sys.exit(1 if failed else 0)
