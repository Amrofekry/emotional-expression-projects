"""Could recording order alone explain the results?

    python scripts/check_confounds.py MANIFEST

Needs an "order" column: 1 for the first clip recorded for a person, 2 for the
second, and so on. Test 1 predicts emotion from that number and nothing else.
Test 2 (veins only) asks whether the video signals drift with recording order.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import spearmanr
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from emobio.classical import center_by_subject, out_of_fold
from emobio.evaluate import evaluate
from emobio.manifest import encode_labels, load_manifest
from emobio.veins import FEATURES, load_signals, temporal_features


def order_only(df, y, classes, folds=5):
    """Score of a model that sees only the recording position."""
    model = lambda: make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression())
    pred = out_of_fold(model, df[["order"]].to_numpy(), y, df, folds)
    return evaluate(y, pred, df["subject_id"].to_numpy(), classes)


def drift(df, X, n=1000, seed=0):
    """Per feature: correlation with order after removing each person's average.

    The p-value covers all features at once: how often does shuffling order within
    each person give a largest correlation at least this big?
    """
    subjects, order = df["subject_id"].to_numpy(), df["order"].to_numpy(float)
    X = center_by_subject(X, subjects)
    rho = lambda o: np.array([spearmanr(X[:, j], o).statistic for j in range(X.shape[1])])
    observed, rng = np.nan_to_num(rho(order)), np.random.default_rng(seed)
    rows = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    largest = []
    for _ in range(n):
        o = order.copy()
        for idx in rows:
            o[idx] = order[rng.permutation(idx)]
        largest.append(np.abs(np.nan_to_num(rho(o))).max())
    largest = np.array(largest)
    return observed, np.array([(1 + (largest >= abs(r)).sum()) / (n + 1) for r in observed])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest")
    args = p.parse_args()
    df = load_manifest(args.manifest)
    if "order" not in df.columns:
        sys.exit('The manifest has no "order" column, so this confound cannot be ruled out. '
                 "Say so in the report.")
    y, classes = encode_labels(df)
    r = order_only(df, y, classes)
    print(f"1. Emotion predicted from recording order alone: balanced accuracy "
          f"{r['balanced_accuracy']:.3f}, chance {r['chance']:.3f}, p = {r['permutation_p']:.3f}")
    linked = r["permutation_p"] < 0.05 and r["balanced_accuracy"] > r["chance"]
    print("   Order and emotion are linked." if linked else "   No link found between order and emotion.")

    npz = Path(args.manifest).parent / "signals.npz"
    drifting = []
    if npz.exists():
        signals, fps, _ = load_signals(args.manifest, df)
        X = np.stack([temporal_features(s, fps) for s in signals])
        rho, pvals = drift(df, X)
        print("2. Signals that drift with recording order:")
        for name, c, pv in zip(FEATURES, rho, pvals):
            if pv < 0.05:
                drifting.append(name)
                print(f"   {name:<22} correlation {c:+.2f}, p = {pv:.3f}")
        if not drifting:
            print("   none found")
    if linked and drifting:
        print("\nWARNING: a vein classifier can score above chance here without any emotion signal.")
    elif linked:
        print("\nWARNING: anything that changes from clip to clip could pass for emotion here.")
    elif drifting:
        print("\nDrift exists, but it is not linked to emotion, so it adds noise rather than false success.")
