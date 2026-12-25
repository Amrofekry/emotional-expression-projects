"""Scores that every result in the report must use."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def balanced_accuracy(y, pred):
    """Mean recall over the classes present in y."""
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def subject_bootstrap_ci(y, pred, subjects, n=1000, seed=0):
    """95% interval, resampling people (clips of one person are not independent)."""
    rng = np.random.default_rng(seed)
    rows = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    scores = []
    for _ in range(n):
        idx = np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])
        scores.append(balanced_accuracy(y[idx], pred[idx]))
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])]


def permutation_p(y, pred, subjects, n=1000, seed=0):
    """How often do labels shuffled within each person score at least this well?

    A small p says predictions and labels are related. It does NOT say why:
    a recording-order confound gives a small p too. See scripts/check_confounds.py.
    """
    rng = np.random.default_rng(seed)
    rows = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    observed = balanced_accuracy(y, pred)
    hits = 0
    for _ in range(n):
        shuffled = y.copy()
        for idx in rows:
            shuffled[idx] = y[rng.permutation(idx)]
        hits += balanced_accuracy(shuffled, pred) >= observed
    return (hits + 1) / (n + 1)


def evaluate(y, pred, subjects, classes, seed=0):
    y, pred, subjects = np.asarray(y), np.asarray(pred), np.asarray(subjects)
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    counts = cm.sum(axis=1)
    recall = {c: (float(cm[i, i] / counts[i]) if counts[i] else None)
              for i, c in enumerate(classes)}
    return {
        "n_clips": int(len(y)),
        "n_subjects": int(len(np.unique(subjects))),
        "chance": 1 / len(np.unique(y)),
        "balanced_accuracy": balanced_accuracy(y, pred),
        "ci95": subject_bootstrap_ci(y, pred, subjects, seed=seed),
        "permutation_p": permutation_p(y, pred, subjects, seed=seed),
        "macro_f1": float(f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0)),
        "recall_per_emotion": recall,
        "confusion": cm.tolist(),
    }


def report(name, result, classes, out_dir):
    """Print a summary, then save <name>.json and <name>_confusion.png."""
    lo, hi = result["ci95"]
    print(f"\n{name}: {result['n_clips']} clips, {result['n_subjects']} people")
    print(f"  balanced accuracy {result['balanced_accuracy']:.3f} "
          f"(95% CI {lo:.3f}-{hi:.3f}), chance {result['chance']:.3f}, "
          f"permutation p = {result['permutation_p']:.3f}")
    print(f"  macro F1 {result['macro_f1']:.3f}")
    for c, r in result["recall_per_emotion"].items():
        print(f"    {c:<12}" + ("  n/a" if r is None else f"{r:5.2f}"))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(result, indent=2))

    cm = np.array(result["confusion"], float)
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{name}: share of each true emotion")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{share[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if share[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_confusion.png", dpi=150)
    plt.close(fig)
