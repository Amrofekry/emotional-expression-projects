"""The real experiment: run the whole study on labelled hand-vein videos, for example BADAWI-AGC.

Needs a table (CSV) with one row per video and the columns
    path         video file, relative to the table
    person       identity of the person (any text)
    expression   label (any text)
    order        optional: position of this video in the person's session (1, 2, 3 ...)

It reports the accuracy for people the model never saw, and the two controls that decide whether that
accuracy can be believed: a single still frame, and the recording order.
"""
import argparse
import importlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pandas as pd

from veinemo.evaluate import summary
from veinemo.pulse import FEATURES, features
from veinemo.video import pulse_wave, read_video, tiles

classic = importlib.import_module("scripts.03_pulse_emotion")


def measure(path):
    """Pulse features, signal quality and one still picture (8 x 8 tiles) of a video."""
    cv2.setNumThreads(1)
    try:
        stream = read_video(path)
        hz = next(stream)
        if not 15 <= hz <= 1000:
            raise ValueError(f"unusable frame rate {hz}")
        t, moved = tiles(stream, every=2 if hz >= 50 else 1)
        if len(t) / hz < 20:
            raise ValueError(f"only {len(t) / hz:.0f} seconds long; 20 are needed")
        wave, quality = pulse_wave(t, hz)
        still = t[0] / t[0].mean()
        return features(wave, hz), quality, float(np.percentile(moved, 95)), still.ravel(), None
    except Exception as e:
        return np.full(len(FEATURES), np.nan), np.nan, np.nan, np.full(64, np.nan), f"{type(e).__name__}: {e}"


def centre(x, person):
    """Subtract each person's own average. This uses no labels, but it needs several clips per person."""
    return x - np.array([np.nanmean(x[person == p], axis=0) for p in person])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("table", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/videos"))
    p.add_argument("--shuffles", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    d = pd.read_csv(a.table)
    missing = {"path", "person", "expression"} - set(d.columns)
    if missing:
        sys.exit(f"The table lacks the columns: {', '.join(sorted(missing))}")
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(measure, [a.table.parent / f for f in d["path"]]))
    X, quality, moved, still, problem = (list(c) for c in zip(*rows))
    d["quality"], d["movement"], d["problem"] = quality, moved, problem
    d[FEATURES] = np.array(X)
    d.to_csv(a.out / "features.csv", index=False)
    ok = d["problem"].isna().to_numpy()
    print(f"{ok.sum()} of {len(d)} videos were measured")
    for f, why in d.loc[~ok, ["path", "problem"]].itertuples(index=False):
        print("  skipped", f, "-", why)
    d, X, still = d[ok].reset_index(drop=True), np.array(X)[ok], np.array(still)[ok]
    classes, y = np.unique(d["expression"], return_inverse=True)
    person = np.unique(d["person"], return_inverse=True)[1]
    if len(np.unique(person)) < 5 or len(classes) < 2:
        sys.exit("At least five people and two expressions are needed")

    results = {"skipped": int((~ok).sum())}
    # Leave one person out; with many people, leave out one of 20 groups of people, which is much faster
    group = person if person.max() < 40 else np.random.default_rng(0).permutation(person.max() + 1)[person] % 20

    def test(name, x, target, names):
        r = summary(target, classic.leave_one_out(classic.logistic, x, target, group), person, names)
        r["p"], _ = classic.p_value(x, target, person, r["balanced_accuracy"], a.shuffles, a.workers, group)
        results[name] = r
        print(f"{name:<34} {r['balanced_accuracy']:.3f} ({r['interval'][0]:.3f}-{r['interval'][1]:.3f}) "
              f"chance {r['chance']:.3f} p={r['p']:.4f}", flush=True)

    x = centre(X, person)
    test("expression_from_pulse", x, y, list(classes))
    test("control_single_still_frame", centre(still, person), y, list(classes))
    if "order" in d and d["order"].notna().all():
        place, when = np.unique(d["order"], return_inverse=True)
        test("control_order_from_pulse", x, when, [f"position {k}" for k in place])
        same = pd.crosstab(d["order"], d["expression"], normalize="index").max(axis=1).mean()
        results["share_of_most_common_expression_per_position"] = float(same)
        if same > 0.5:
            print("WARNING: expressions were recorded in nearly the same order for everyone. "
                  "Any accuracy above may be an effect of time, not of expression.")
    else:
        print("WARNING: without the column 'order' the effect of recording time cannot be ruled out.")
    (a.out / "results.json").write_text(json.dumps(results, indent=1))
