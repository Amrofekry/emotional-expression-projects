"""Link 2: does the real pulse separate emotional conditions in people the model never saw?"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from veinemo.case import FEATURES, HZ, TYPES, Recording, build
from veinemo.evaluate import balanced_accuracy, macro_auc, shuffle_within, summary
from veinemo.pulse import features


def logistic():
    return make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), LogisticRegression(max_iter=1000))


def svm():
    return make_pipeline(SimpleImputer(), StandardScaler(), SVC(C=1.0))


def forest():
    return make_pipeline(SimpleImputer(), RandomForestClassifier(500, min_samples_leaf=3, random_state=0, n_jobs=1))


def leave_one_out(make, X, y, person, train_ok=None, test_ok=None):
    """Predict each person with a model trained on everyone else."""
    pred = np.full(len(y), -1)
    train_ok = np.ones(len(y), bool) if train_ok is None else train_ok
    test_ok = np.ones(len(y), bool) if test_ok is None else test_ok
    for p in np.unique(person):
        tr, te = (person != p) & train_ok, (person == p) & test_ok
        if te.any():
            pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
    return pred


def leave_one_out_probabilities(make, X, y, person):
    """The same as leave_one_out, but with one probability per class."""
    prob = np.zeros((len(y), y.max() + 1))
    for p in np.unique(person):
        prob[person == p] = make().fit(X[person != p], y[person != p]).predict_proba(X[person == p])
    return prob


def shuffled_score(seed, X, y, person, group):
    fake = shuffle_within(y, person, np.random.default_rng(seed))
    return balanced_accuracy(fake, leave_one_out(logistic, X, fake, group))


def p_value(X, y, person, observed, n, workers, group=None):
    """Refit everything on labels shuffled within each person; the share that does at least as well.

    `group` says which people are left out together; by default each person alone.
    """
    job = partial(shuffled_score, X=X, y=y, person=person, group=person if group is None else group)
    with ProcessPoolExecutor(workers) as pool:
        null = np.array(list(pool.map(job, range(1, n + 1), chunksize=20)))
    return float((1 + (null >= observed).sum()) / (n + 1)), null


def check_against_ecg(raw):
    """Heart rate from the pulse wave and from the electrocardiogram, minute by minute."""
    from scipy.signal import find_peaks

    from veinemo.pulse import bandpass, intervals
    rows = []
    for person in range(1, 31):
        d, rec = np.load(raw / f"case/sub{person}.npz"), Recording(raw, person)
        hz, ecg = float(d["hz"]), d["ecg"].astype(float)
        for t in range(0, 2400, 60):
            q = bandpass(ecg[int(t * hz):int((t + 60) * hz)], hz, 5, 20) ** 2
            peaks, _ = find_peaks(q, distance=int(0.33 * hz), height=0.25 * np.percentile(q, 99.5))
            ibi, ok = intervals(peaks, hz)
            rows.append((person, t, 60 / ibi[ok].mean() if ok.sum() > 10 else np.nan, features(rec.window(t), HZ)[0]))
    return np.array(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--shuffles", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)

    table, film, rest, warmth = build(a.raw)
    np.savez(a.out / "pulse_features.npz", during=film, before=rest, warmth=warmth, names=FEATURES,
             **{c: table[c].to_numpy() for c in table})
    y, person, film_id = table["label"].to_numpy(), table["person"].to_numpy(), table["film"].to_numpy()
    change = film - rest
    results = {"missing_feature_rows": int(np.isnan(change).any(axis=1).sum())}
    ecg = check_against_ecg(a.raw)
    np.save(a.out / "pulse_vs_ecg.npy", ecg)
    error = np.abs(ecg[:, 2] - ecg[:, 3])
    results["pulse_vs_ecg"] = {"minutes": len(ecg), "unusable": int(np.isnan(error).sum()), "median_error": float(np.nanmedian(error)),
                               "within_2_bpm": float(np.mean(error[~np.isnan(error)] < 2))}
    print("pulse against ECG:", results["pulse_vs_ecg"], flush=True)

    def add(name, X, target, pred, classes, rows=None, test=False):
        rows = np.ones(len(target), bool) if rows is None else rows
        r = summary(target[rows], pred[rows], person[rows], classes)
        if test:
            r["p"], null = p_value(X, target, person, r["balanced_accuracy"], a.shuffles, a.workers)
            r["shuffled_mean"], r["shuffled_95th"] = float(null.mean()), float(np.percentile(null, 95))
            np.save(a.out / f"shuffled_{name}.npy", null)
        results[name] = r
        print(f"{name:<28} {r['balanced_accuracy']:.3f} ({r['interval'][0]:.3f}-{r['interval'][1]:.3f}) "
              f"chance {r['chance']:.3f}" + (f" p={r['p']:.4f}" if "p" in r else ""), flush=True)

    add("main_logistic", change, y, leave_one_out(logistic, change, y, person), TYPES, test=True)
    prob = leave_one_out_probabilities(logistic, change, y, person)
    results["main_logistic"]["macro_auc"] = macro_auc(y, prob)
    np.save(a.out / "probabilities_main_logistic.npy", prob)
    add("svm", change, y, leave_one_out(svm, change, y, person), TYPES)
    add("forest", change, y, leave_one_out(forest, change, y, person), TYPES)
    add("no_resting_baseline", film, y, leave_one_out(logistic, film, y, person), TYPES, test=True)

    # Control A: new people AND a film that was never in training
    first = np.isin(film_id, [1, 3, 5, 7])
    pred = np.where(first, leave_one_out(logistic, change, y, person, ~first, first),
                    leave_one_out(logistic, change, y, person, first, ~first))
    add("unseen_film", change, y, pred, TYPES)
    add("which_film", change, film_id - 1, leave_one_out(logistic, change, film_id - 1, person),
        [f"film {i}" for i in range(1, 9)])

    # Control B: when in the session was it? Positions 1-2, 3-4, 5-6, 7-8 make four "fake emotions"
    when = (table["position"].to_numpy() - 1) // 2
    quarter = ["1st quarter", "2nd quarter", "3rd quarter", "4th quarter"]
    add("order_from_change", change, when, leave_one_out(logistic, change, when, person), quarter, test=True)
    add("order_from_raw", film, when, leave_one_out(logistic, film, when, person), quarter, test=True)
    # Skin temperature relative to the person's own average over the session, as a drifting video signal would be
    drift = np.column_stack([warmth - np.array([warmth[person == q].mean() for q in person])])
    add("order_from_temperature", drift, when, leave_one_out(logistic, drift, when, person), quarter, test=True)
    add("emotion_from_temperature", drift, y, leave_one_out(logistic, drift, y, person), TYPES, test=True)

    # Where any difference sits: average change from rest per film type, with an interval over people
    people = np.unique(person)
    each = np.array([[np.nanmean(change[(person == q) & (y == k)], axis=0) for k in range(4)] for q in people])
    draws = np.random.default_rng(0).integers(len(people), size=(2000, len(people)))
    low, high = np.percentile(np.nanmean(each[draws], axis=1), [2.5, 97.5], axis=0)
    results["change_from_rest"] = {f: {t: [float(np.nanmean(each[:, k, i])), float(low[k, i]), float(high[k, i])]
                                       for k, t in enumerate(TYPES)} for i, f in enumerate(FEATURES)}
    (a.out / "pulse_emotion.json").write_text(json.dumps(results, indent=1))
