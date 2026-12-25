"""Score every finished model on the test actors. Run once, after all choices are fixed (see PROTOCOL.md)."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
import torch

from fer.data import EMOTIONS
from fer.evaluate import actor_draws, balanced_accuracy, interval, paired_difference, report
from fer.hog import hog_table
from fer.models import INPUT, cost
from fer.training import MIDDLE, load, predict

VOTES = [f"votes_{e}" for e in EMOTIONS]


def human_score(votes, y):
    """Share of votes that name the intended expression, averaged over expressions."""
    return float(np.mean([votes[y == c, c].sum() / votes[y == c].sum() for c in np.unique(y)]))


def milliseconds(net, repeats=30):
    """Median time for one face on one processor core."""
    torch.set_num_threads(1)
    x, t = torch.zeros(1, 3, INPUT, INPUT), []
    with torch.no_grad():
        for _ in range(repeats):
            s = time.perf_counter()
            net(x)
            t.append(time.perf_counter() - s)
    torch.set_num_threads(4)
    return 1000 * float(np.median(t))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("final", help="name of the final run in runs/")
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--split", default="test", choices=["test", "val"])
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    df = pd.read_csv(a.data / "clips.csv", index_col="row")
    faces = np.load(a.data / "faces.npy", mmap_mode="r")
    rows = np.flatnonzero(df["split"] == a.split)
    d, y, actor = df.iloc[rows], df["label"].to_numpy()[rows], df["actor"].to_numpy()[rows]
    results, prob = {"split": a.split, "final": a.final, "models": {}}, {}

    for folder in sorted(f for f in a.runs.iterdir() if (f / "history.json").exists()):
        name, history = folder.name, json.loads((folder / "history.json").read_text())
        if name == "hog_linear":
            model = joblib.load(folder / "model.joblib")
            q = np.stack([model.predict_proba(hog_table(faces[rows, f])) for f in range(5)], 1)
            extra = {}
        else:
            net, config = load(folder)
            parameters, operations = cost(net)
            extra = {"config": config, "parameters": parameters, "multiply_adds": operations, "ms_per_face": milliseconds(net)}
            here, truth, who = rows, y, actor
            if (folder / "leaky_split.npy").exists():  # the wrong design is scored on its own test clips
                here = np.flatnonzero(np.load(folder / "leaky_split.npy") == a.split)
                truth, who = df["label"].to_numpy()[here], df["actor"].to_numpy()[here]
                q = predict(net, faces, here, range(5))
                results["models"][name] = {"best_val": history["best_val"], "image": report(truth, q[:, MIDDLE], who), **extra}
                print(f"{name:<28} image {results['models'][name]['image']['balanced_accuracy']:.3f}  (leaky split)", flush=True)
                continue
            q = predict(net, faces, rows, range(5))
        prob[name] = q
        results["models"][name] = {"best_val": history["best_val"], "image": report(y, q[:, MIDDLE], actor),
                                   "clip": report(y, q.mean(1), actor), **extra}
        r = results["models"][name]
        print(f"{name:<28} image {r['image']['balanced_accuracy']:.3f} ({r['image']['interval'][0]:.3f}-{r['image']['interval'][1]:.3f})"
              f"  clip {r['clip']['balanced_accuracy']:.3f}", flush=True)

    best = prob[a.final]
    image, clip = best[:, MIDDLE].argmax(1), best.mean(1).argmax(1)
    results["final_minus_other"] = {n: paired_difference(y, image, q[:, MIDDLE].argmax(1), actor) for n, q in prob.items() if n != a.final}
    results["clip_minus_image"] = paired_difference(y, clip, image, actor)

    votes, draws = d[VOTES].to_numpy(float), actor_draws(actor)
    majority = votes.argmax(1)
    clear = np.sort(votes, 1)[:, -1] > np.sort(votes, 1)[:, -2]
    results["humans"] = {
        "single_rater": human_score(votes, y), "interval": interval([human_score(votes[i], y[i]) for i in draws]),
        "recall": {e: float(votes[y == c, c].sum() / votes[y == c].sum()) for c, e in enumerate(EMOTIONS)},
        "confusion": [[float(v) for v in votes[y == c].sum(0) / votes[y == c].sum()] for c in range(6)],
        "majority_vote": balanced_accuracy(y[clear], majority[clear]), "clips_with_clear_majority": int(clear.sum()),
        "model_clip_minus_single_rater": {"difference": balanced_accuracy(y, clip) - human_score(votes, y),
                                          "interval": interval([balanced_accuracy(y[i], clip[i]) - human_score(votes[i], y[i]) for i in draws])},
        "model_against_majority_label": balanced_accuracy(majority[clear], clip[clear])}

    # Groups of actors and strengths of expression. Small groups have wide intervals.
    age = np.where(d["age"] < 30, "under 30", np.where(d["age"] < 50, "30 to 49", "50 and over"))
    race = d["race"].where(d["race"].isin(["Caucasian", "African American"]), "Asian or unspecified").to_numpy(str)
    groups = {"sex": d["sex"].to_numpy(str), "age": age, "race": race, "intended strength": d["level"].to_numpy(str)}
    results["groups"] = {}
    for g, values in groups.items():
        for v in np.unique(values):
            m = values == v
            boot = interval([balanced_accuracy(y[m][i], image[m][i]) for i in actor_draws(actor[m])])
            results["groups"][f"{g}: {v}"] = {"clips": int(m.sum()), "actors": len(np.unique(actor[m])), "expressions": len(np.unique(y[m])),
                                              "balanced_accuracy": balanced_accuracy(y[m], image[m]), "interval": boot,
                                              "human": human_score(votes[m], y[m])}
    results["each_actor"] = {int(k): balanced_accuracy(y[actor == k], image[actor == k]) for k in np.unique(actor)}

    # Exploratory, not in the protocol: which half of the face does the model need?
    net, _ = load(a.runs / a.final)
    for half, cut in {"eyes and forehead hidden": slice(0, 68), "mouth and nose hidden": slice(68, 128)}.items():
        hidden = np.array(faces[rows])
        hidden[:, :, cut] = 128
        q = predict(net, hidden, np.arange(len(rows)))[:, 0]
        results.setdefault("half_face", {})[half] = report(y, q, actor)
    np.savez_compressed(a.out / f"predictions_{a.split}.npz", rows=rows, y=y, actor=actor, **prob)
    (a.out / f"{a.split}_results.json").write_text(json.dumps(results, indent=1))
    if a.split == "test":  # the delivered model alone, for the report
        (a.out / "final.json").write_text(json.dumps(results["models"][a.final], indent=1))
    print("humans", results["humans"]["single_rater"], results["humans"]["model_clip_minus_single_rater"])
