"""The manifest: one CSV row per image or video.

Required columns
    path        file path, relative to the folder holding the CSV
    subject_id  who was recorded (this is what keeps the splits honest)
    emotion     the label
Needed for the confound check
    order       1 for the first recording of that person, 2 for the second, ...
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

REQUIRED = ["path", "subject_id", "emotion"]


def load_manifest(csv_path):
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path, dtype={"subject_id": str})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing column(s): {', '.join(missing)}")
    if df[REQUIRED].isna().any().any():
        raise ValueError(f"{csv_path} has empty cells in {REQUIRED}")
    df["emotion"] = df["emotion"].str.strip().str.lower()
    df["file"] = df["path"]  # as written in the CSV
    df["path"] = [str(csv_path.parent / p) for p in df["path"]]
    absent = [p for p in df["path"] if not Path(p).exists()]
    if absent:
        raise FileNotFoundError(f"{len(absent)} listed file(s) not found, e.g. {absent[0]}")
    return df.reset_index(drop=True)


def encode_labels(df):
    """Return (integer labels, class names)."""
    classes = sorted(df["emotion"].unique())
    return df["emotion"].map({c: i for i, c in enumerate(classes)}).to_numpy(), classes


def subject_folds(df, n_splits=5, seed=0):
    """Yield (train_idx, test_idx). No person is ever on both sides."""
    n_subjects = df["subject_id"].nunique()
    if n_subjects < n_splits:
        raise ValueError(f"{n_splits} folds need at least {n_splits} subjects, found {n_subjects}")
    folds = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yield from folds.split(df, groups=df["subject_id"])


def subject_split(df, val=0.15, test=0.2, seed=0):
    """One train/validation/test split by person, for training neural networks."""
    subjects = np.random.default_rng(seed).permutation(np.sort(df["subject_id"].unique()))
    n_test = max(1, round(test * len(subjects)))
    n_val = max(1, round(val * len(subjects)))
    if n_test + n_val >= len(subjects):
        raise ValueError("Too few subjects for a train/validation/test split")
    groups = {
        "test": subjects[:n_test],
        "val": subjects[n_test:n_test + n_val],
        "train": subjects[n_test + n_val:],
    }
    return {k: np.flatnonzero(df["subject_id"].isin(v)) for k, v in groups.items()}
