"""Scores, intervals and tests used by every experiment in this project."""
import numpy as np


def balanced_accuracy(y, pred):
    """Mean recall over the classes present in y."""
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def person_interval(y, pred, person, n=2000, seed=0):
    """95% interval from resampling whole people."""
    rng, rows = np.random.default_rng(seed), [np.flatnonzero(person == p) for p in np.unique(person)]
    s = []
    for _ in range(n):
        i = np.concatenate([rows[k] for k in rng.integers(len(rows), size=len(rows))])
        s.append(balanced_accuracy(y[i], pred[i]))
    return [float(v) for v in np.percentile(s, [2.5, 97.5])]


def shuffle_within(y, person, rng):
    """Permute labels inside each person, which keeps every person's label counts."""
    out = y.copy()
    for p in np.unique(person):
        i = np.flatnonzero(person == p)
        out[i] = y[rng.permutation(i)]
    return out


def summary(y, pred, person, classes, seed=0):
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    y, pred, person = map(np.asarray, (y, pred, person))
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(len(classes)), average=None, zero_division=0)
    return {"cases": int(len(y)), "people": int(len(np.unique(person))), "chance": 1 / len(np.unique(y)),
            "balanced_accuracy": balanced_accuracy(y, pred), "interval": person_interval(y, pred, person, seed=seed),
            "accuracy": float(accuracy_score(y, pred)), "macro_f1": float(np.mean(f)),
            "precision": dict(zip(classes, map(float, p))), "recall": dict(zip(classes, map(float, r))),
            "confusion": cm.tolist()}


def macro_auc(y, prob):
    """Mean area under the ROC curve, one class against the rest."""
    from sklearn.metrics import roc_auc_score
    return float(np.mean([roc_auc_score(y == c, prob[:, c]) for c in np.unique(y)]))
