"""Baselines that need no GPU."""
import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .manifest import subject_folds, subject_split


def hog(gray, size=64, cell=8, bins=9):
    """Histogram of oriented gradients: which edge directions occur in each 8x8 cell."""
    img = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    gy, gx = np.gradient(img)
    strength = np.hypot(gx, gy)
    direction = (np.arctan2(gy, gx) % np.pi / np.pi * bins).astype(int) % bins
    n = size // cell
    row, col = np.indices(img.shape) // cell
    cells = np.zeros((n, n, bins), np.float32)
    np.add.at(cells, (row, col, direction), strength)
    # Normalize each 2x2 block of cells, so lighting matters less.
    blocks = np.concatenate([cells[:-1, :-1], cells[:-1, 1:], cells[1:, :-1], cells[1:, 1:]], axis=2)
    return (blocks / np.sqrt((blocks**2).sum(axis=2, keepdims=True) + 1.0)).ravel()


def image_model():
    """For HOG vectors. PCA keeps 95% of the variance of the training fold."""
    return make_pipeline(StandardScaler(), PCA(0.95, random_state=0),
                         LogisticRegression(max_iter=2000))


def feature_model():
    """For the short table of temporal features."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def out_of_fold(make_model, X, y, df, n_splits=5, seed=0):
    """Predict every clip with a model that never saw that person."""
    pred = np.full(len(y), -1)
    for train, test in subject_folds(df, n_splits, seed):
        pred[test] = make_model().fit(X[train], y[train]).predict(X[test])
    return pred


def held_out(make_model, X, y, df, seed=0):
    """Predict only the test people that the neural networks are tested on.

    Returns (predictions, row numbers). Trains on everyone else.
    """
    split = subject_split(df, seed=seed)
    train = np.concatenate([split["train"], split["val"]])
    return make_model().fit(X[train], y[train]).predict(X[split["test"]]), split["test"]


def predict_people(make_model, X, y, df, args):
    """Cross-validation over everyone, or the held-out people with --held-out."""
    if args.held_out:
        return held_out(make_model, X, y, df, args.seed)
    return out_of_fold(make_model, X, y, df, args.folds, args.seed), np.arange(len(y))


def center_by_subject(X, subjects):
    """Subtract each person's own average, leaving only differences between clips.

    Uses no labels, but does need several clips of the test person, so say so
    in the report if you use it.
    """
    X = np.array(X, float)
    for s in np.unique(subjects):
        X[subjects == s] -= X[subjects == s].mean(axis=0)
    return X
