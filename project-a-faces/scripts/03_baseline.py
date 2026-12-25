"""Edge histograms (HOG) with a linear classifier: the classical baseline."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fer.evaluate import balanced_accuracy
from fer.hog import hog_table

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    a = p.parse_args()
    out = a.runs / "hog_linear"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.data / "clips.csv", index_col="row")
    faces, y = np.load(a.data / "faces.npy", mmap_mode="r"), df["label"].to_numpy()
    tr, va = (np.flatnonzero(df["split"] == s) for s in ("train", "val"))
    t0 = time.time()
    X = np.concatenate([hog_table(faces[tr, f]) for f in range(5)])
    X_val = hog_table(faces[va, 2])
    print(f"features {X.shape} in {time.time() - t0:.0f}s", flush=True)
    best, tried = -1, {}
    for alpha in (0.001, 0.1, 10.0):  # strength of the penalty on large weights
        model = make_pipeline(StandardScaler(), PCA(200, random_state=0), StandardScaler(),
                              LogisticRegression(alpha=alpha, max_iter=300))
        model.fit(X, np.tile(y[tr], 5))
        tried[str(alpha)] = balanced_accuracy(y[va], model.predict(X_val))
        print(f"alpha {alpha}: validation {tried[str(alpha)]:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if tried[str(alpha)] > best:
            best = tried[str(alpha)]
            joblib.dump(model, out / "model.joblib")
    (out / "history.json").write_text(json.dumps({"config": {"model": "hog_linear", "tried": tried}, "best_val": best}, indent=1))
