"""Scores and uncertainty. The unit that is resampled is always the actor, never the image."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

from .data import EMOTIONS


def balanced_accuracy(y, pred):
    """Mean recall over the classes present in y."""
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def actor_draws(actor, n=2000, seed=0):
    """Row numbers for n resamplings of whole actors."""
    rng, rows = np.random.default_rng(seed), [np.flatnonzero(actor == a) for a in np.unique(actor)]
    return [np.concatenate([rows[k] for k in rng.integers(len(rows), size=len(rows))]) for _ in range(n)]


def interval(values):
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def report(y, prob, actor):
    """Every score that the protocol names, for one set of predictions."""
    y, actor, pred = np.asarray(y), np.asarray(actor), prob.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(6), average=None, zero_division=0)
    auc = [roc_auc_score(y == c, prob[:, c]) for c in range(6)]
    return {"clips": len(y), "actors": len(np.unique(actor)), "balanced_accuracy": balanced_accuracy(y, pred),
            "interval": interval([balanced_accuracy(y[i], pred[i]) for i in actor_draws(actor)]),
            "accuracy": float(accuracy_score(y, pred)), "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
            "macro_f1": float(f.mean()), "macro_auc": float(np.mean(auc)),
            "per_class": {e: {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]), "auc": float(auc[k])}
                          for k, e in enumerate(EMOTIONS)},
            "confusion": confusion_matrix(y, pred, labels=range(6)).tolist()}


def paired_difference(y, a, b, actor):
    """Balanced accuracy of predictions a minus b, with an interval from the same resampled actors."""
    d = [balanced_accuracy(y[i], a[i]) - balanced_accuracy(y[i], b[i]) for i in actor_draws(np.asarray(actor))]
    return {"difference": balanced_accuracy(y, a) - balanced_accuracy(y, b), "interval": interval(d)}
