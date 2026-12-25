"""Links 2 and 3: networks on real pulse waves, and everything again on the simulated videos."""
import argparse
import hashlib
import importlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import torch
from sklearn.model_selection import GroupKFold, KFold

from veinemo.case import HZ, TYPES, Recording, schedule
from veinemo.evaluate import balanced_accuracy, macro_auc, summary
from veinemo.nets import NETWORKS, fit, fit_predict

classic = importlib.import_module("scripts.03_pulse_emotion")


def real_waves(raw, seconds=60):
    """Film and resting pulse of every case at 20 Hz, in units of the resting wave's spread."""
    from scipy.signal import resample_poly

    from veinemo.pulse import bandpass
    X = []
    for person, rows in schedule(raw).groupby("person", sort=False):
        rec = Recording(raw, person)
        wave = resample_poly(bandpass(rec.pulse, HZ, 0.5, 8), 1, 3)
        for r in rows.itertuples():
            film, rest = (wave[int(t * 20):int(t * 20) + seconds * 20] for t in (r.end - seconds, r.start - seconds))
            X.append(np.stack([film, rest]) / rest.std())
    return np.array(X, np.float32)


def as_input(video):
    """Relative brightness change per tile, scaled to spread 1 per clip."""
    x = video / video.mean(1, keepdims=True) - 1
    return (x / x.std((1, 2, 3), keepdims=True)).astype(np.float32)


def crossval(job):
    """People-grouped five-fold prediction with one network and one random seed.

    The result is kept on disk, so a stopped run continues where it was. The file name holds a fingerprint of the
    data and the settings: other data or settings never reuse it.
    """
    name, X, y, person, seed, epochs, folder = job
    torch.set_num_threads(1)
    code = (Path(__file__).resolve().parents[1] / "veinemo/nets.py").read_bytes()
    key = hashlib.sha256(b"".join([X.tobytes(), y.tobytes(), person.tobytes(), code, str((name, seed, epochs)).encode()])).hexdigest()[:16]
    file = folder / f"{name}_{seed}_{key}.npz"
    if file.exists():
        saved = np.load(file)
        return saved["prob"], saved["curve"].tolist()
    prob, curves = np.zeros((len(y), y.max() + 1)), []
    for train, test in GroupKFold(5, shuffle=True, random_state=seed).split(X, groups=person):
        prob[test], curve = fit_predict(NETWORKS[name], X, y, train, test, epochs=epochs, seed=seed)
        curves.append(curve)
    curve = np.mean(curves, 0)
    part = file.with_suffix(".part.npz")
    np.savez(part, prob=prob, curve=curve)
    part.replace(file)
    print(f"  trained {name}, seed {seed}", flush=True)
    return prob, curve.tolist()


def train_on_everyone(job):
    """The network that is saved. Its quality is estimated by the cross-validation, not measured on itself."""
    name, X, y, epochs, folder = job
    torch.set_num_threads(1)
    net, _ = fit(NETWORKS[name], X, y, np.arange(len(y)), epochs=epochs)
    torch.save(net.state_dict(), folder / f"{name}.pt")
    x, t = torch.as_tensor(X[:1]), []
    with torch.no_grad():
        for _ in range(20):
            start = time.perf_counter()
            net(x)
            t.append(time.perf_counter() - start)
    return 1000 * float(np.median(t))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--processed", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--model", type=Path, default=Path("model"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--shuffles", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    results = {}
    sim, control = np.load(a.processed / "simulated.npz"), np.load(a.processed / "control.npz")
    y, person = sim["label"], sim["person"]

    def show(name, r):
        results[name] = r
        print(f"{name:<34} {r['balanced_accuracy']:.3f} ({r['interval'][0]:.3f}-{r['interval'][1]:.3f})"
              + (f" p={r['p']:.4f}" if "p" in r else ""), flush=True)

    # Same method as on the contact sensor, now with features measured in the simulated video
    change = sim["during"] - sim["before"]
    r = summary(y, classic.leave_one_out(classic.logistic, change, y, person), person, TYPES)
    r["p"], _ = classic.p_value(change, y, person, r["balanced_accuracy"], a.shuffles, a.workers)
    show("simulated_video_features", r)

    # Negative control: one still frame per clip. Then the wrong way: other frames of the same clip in training
    frames = sim["video"][:, ::90]  # ten moments per clip
    still = frames / frames.mean((2, 3), keepdims=True)
    show("single_frame_new_people", summary(y, classic.leave_one_out(classic.logistic, still[:, 0].reshape(len(y), -1), y, person), person, TYPES))
    flat, label, who = still.reshape(-1, 64), np.repeat(y, still.shape[1]), np.repeat(person, still.shape[1])

    def nearest(folds):
        pred = np.zeros(len(label), int)
        for tr, te in folds:
            pred[te] = label[tr][((flat[te][:, None] - flat[tr][None]) ** 2).sum(-1).argmin(1)]
        return pred
    show("frames_random_split_WRONG", summary(label, nearest(KFold(5, shuffle=True, random_state=0).split(flat)), who, TYPES))
    show("frames_split_by_person", summary(label, nearest(GroupKFold(5).split(flat, groups=who)), who, TYPES))

    # Networks. The seeds give separate results; their mean and spread are both kept.
    sets = {"real_pulse": (["pulse_cnn", "pulse_cnn_gru"], real_waves(a.raw), y),
            "simulated_video": (["video_cnn_gru", "video_3d_cnn"], as_input(sim["video"]), y),
            "positive_control": (["video_cnn_gru", "video_3d_cnn"], as_input(control["video"]), control["label"])}
    jobs = [(s, n, seed) for s, (names, _, _) in sets.items() for n in names for seed in range(a.seeds)]
    keep = a.processed / "crossval"
    keep.mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        done = list(pool.map(crossval, [(n, sets[s][1], sets[s][2], person, seed, a.epochs, keep) for s, n, seed in jobs]))
    probs = [q for q, _ in done]
    for s, (names, _, target) in sets.items():
        for n in names:
            mine = [q for q, j in zip(probs, jobs) if j[:2] == (s, n)]
            r = summary(target, np.mean(mine, 0).argmax(1), person, TYPES)
            r["each_seed"] = [balanced_accuracy(target, q.argmax(1)) for q in mine]
            r["macro_auc"] = macro_auc(target, np.mean(mine, 0))
            r["curve"] = np.mean([c for (_, c), j in zip(done, jobs) if j[:2] == (s, n)], 0).tolist()  # epoch, training loss, loss on new people
            r["parameters"] = sum(w.numel() for w in NETWORKS[n](4).parameters())
            show(f"{s}__{n}", r)

    # The models to keep, trained on all 30 people
    a.model.mkdir(exist_ok=True)
    final = [(s, n) for s in ("real_pulse", "simulated_video") for n in sets[s][0]]
    with ProcessPoolExecutor(a.workers) as pool:
        speed = list(pool.map(train_on_everyone, [(n, sets[s][1], y, a.epochs, a.model) for s, n in final]))
    for (s, n), ms in zip(final, speed):
        results[f"{s}__{n}"]["ms_per_clip"] = ms
    real = np.load(a.out / "pulse_features.npz")
    joblib.dump(classic.logistic().fit(real["during"] - real["before"], real["label"]), a.model / "pulse_logistic.joblib")
    (a.model / "README.md").write_text(
        "Trained on all 30 people of CASE. The classes are types of film: amusing, boring, relaxing, scary. They are NOT emotions "
        "of a person.\nThe two video networks learned from SIMULATED video. How well each model works for new people is in "
        "results/pulse_emotion.json and results/learning.json.\n")
    (a.out / "learning.json").write_text(json.dumps(results, indent=1))
