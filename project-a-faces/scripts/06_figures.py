"""Draw every figure of the report from the saved results."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve

from fer.data import EMOTIONS
from fer.explain import grad_cam
from fer.faces import FaceCropper, sample_frames
from fer.images import augment, centre, to_tensor
from fer.models import INPUT
from fer.style import AQUA, BLUE, GREY, INK, ORANGE, SOFT, YELLOW, dots, flow, matrix, plt, save
from fer.training import MIDDLE, load

NAMES = {"hog_linear": "HOG + linear", "base_small_cnn": "Small CNN", "base_mobilenet_v3_large": "MobileNetV3-Large",
         "base_resnet18": "ResNet-18", "base_efficientnet_b0": "EfficientNet-B0"}


class Data:
    def __init__(self, a):
        self.a, self.table = a, pd.read_csv(a.data / "clips.csv", index_col="row")
        self.faces = np.load(a.data / "faces.npy", mmap_mode="r")

    def results(self):
        return json.loads((self.a.out / "test_results.json").read_text())

    def predictions(self):
        return np.load(self.a.out / "predictions_test.npz")

    def rgb(self, row, frame=MIDDLE):
        s = (self.faces.shape[2] - INPUT) // 2
        return self.faces[row, frame][s:s + INPUT, s:s + INPUT, ::-1]


def f01_pipeline(d):
    fig, ax = plt.subplots(figsize=(8.8, 3.4))
    c = ("#eef0f2", "#e8f1fc", "#e3f6f1", "#fdeee4", "#fdf4dc")
    b = {"v": (0, 60, 14, 30, "CREMA-D\n7,442 clips\n91 actors", c[0]), "f": (18, 60, 14, 30, "5 frames\nper clip\n10% to 90%", c[1]),
         "m": (36, 60, 14, 30, "MTCNN\nface and\neye positions", c[1]), "a": (54, 60, 14, 30, "Align eyes\nrotate, scale\n128 x 128", c[1]),
         "s": (72, 60, 28, 30, "Split by actor\n59 train, 14 validation, 18 test", c[4]),
         "t": (72, 10, 13, 34, "Train\naugmentation\nAdamW\none-cycle", c[2]), "h": (54, 10, 14, 34, "Validate\nchoose model,\nlearning rate,\nweight decay", c[2]),
         "x": (36, 10, 14, 34, "Test once\n18 unseen\nactors", c[3]), "e": (18, 10, 14, 34, "Compare\nhumans, groups,\nside\nexperiments", c[3]),
         "p": (0, 10, 14, 34, "Demo\nphoto to six\nprobabilities", c[0])}
    flow(ax, b, [("v", "f"), ("f", "m"), ("m", "a"), ("a", "s")], fontsize=8)
    from matplotlib.patches import FancyArrowPatch
    for p, q in (((78.5, 60), (78.5, 44)), ((72, 27), (68, 27)), ((54, 27), (50, 27)), ((36, 27), (32, 27)), ((18, 27), (14, 27))):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.2, color="#5b6670", shrinkA=1, shrinkB=1))
    save(fig, d.a.figures, "01_pipeline")


def f02_samples(d):
    t = d.table[(d.table["split"] == "train") & (d.table["level"] == "HI")]
    actors = [k for k, g in t.groupby("actor") if g["label"].nunique() >= 5]
    pick = [next(x for x in actors if ((d.table["actor"] == x) & (d.table["sex"] == s) & (d.table["race"] == r)).any())
            for s, r in (("Female", "Caucasian"), ("Male", "African American"), ("Female", "Asian"), ("Male", "Caucasian"))
            if any(((d.table["actor"] == x) & (d.table["sex"] == s) & (d.table["race"] == r)).any() for x in actors)]
    fig, ax = plt.subplots(len(pick), 6, figsize=(7.6, 1.32 * len(pick) + 0.2))
    for r, actor in enumerate(pick):
        for c in range(6):
            g = d.table[(d.table["actor"] == actor) & (d.table["label"] == c)]
            g = g.sort_values("level", key=lambda s: s != "HI")
            ax[r, c].imshow(d.rgb(g.index[0]))
            ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(EMOTIONS[c], loc="center")
    save(fig, d.a.figures, "02_samples")


def f03_data(d):
    fig, ax = plt.subplots(1, 3, figsize=(8.8, 2.7), width_ratios=(1.3, 1, 1))
    t, order, colours = d.table, ("train", "val", "test"), (BLUE, AQUA, ORANGE)
    counts, left = pd.crosstab(t["label"], t["split"]), np.zeros(6)
    for s, c, n in zip(order, colours, ("Training", "Validation", "Test")):
        ax[0].barh(range(6), counts[s], left=left, color=c, label=n, height=0.7, edgecolor="white")
        left += counts[s].to_numpy()
    ax[0].set_yticks(range(6), EMOTIONS)
    ax[0].invert_yaxis()
    ax[0].grid(axis="y", visible=False)
    ax[0].set(title="Clips per expression", xlabel="Clips")
    ax[0].legend(ncols=3, loc="upper center", bbox_to_anchor=(0.45, -0.2), fontsize=8, columnspacing=1)
    people = t.drop_duplicates("actor")
    for x, (values, title) in zip(ax[1:], ((people["sex"], "Sex of actors (%)"),
                                           (people["race"].where(people["race"].isin(["Caucasian", "African American"]), "Other"), "Race of actors (%)"))):
        share = 100 * pd.crosstab(people["split"], values, normalize="index").loc[list(order)]
        for i, (col, v) in enumerate(share.items()):
            x.bar(np.arange(len(v)) + 0.26 * (i - (share.shape[1] - 1) / 2), v, 0.24, label=col, color=(GREY, YELLOW, "#6a4ce2")[i])
        x.set_xticks(range(3), ["Train", "Val.", "Test"])
        x.set_title(title)
        x.set_ylim(0, 100)
        x.grid(axis="x", visible=False)
        x.legend(fontsize=7.5, loc="upper right")
    save(fig, d.a.figures, "03_data_split")


def f04_preprocessing(d):
    t = d.table[(d.table["split"] == "train") & (d.table["label"] == 0) & (d.table["level"] == "HI")]
    row = t.index[8]
    frame = sample_frames(d.a.raw / "video" / f"{d.table.loc[row, 'clip']}.flv", [0.5])[0]
    cropper = FaceCropper()
    eyes = cropper.eyes([frame])[0]
    face = cropper.crop(frame, eyes)
    x = to_tensor(face[None])
    fig, ax = plt.subplots(1, 7, figsize=(9, 1.75), width_ratios=(1.35, 1, 1, 1, 1, 1, 1))
    ax[0].imshow(frame[..., ::-1])
    ax[0].plot(eyes[:, 0], eyes[:, 1], "+", color=YELLOW, ms=8, mew=2)
    ax[1].imshow(face[..., ::-1])
    ax[2].imshow(centre(x)[0].permute(1, 2, 0))
    for k in range(3, 7):
        ax[k].imshow(augment(x, torch.Generator().manual_seed(k))[0].permute(1, 2, 0))
    for q, n in zip(ax, ("Frame, eyes found", "Aligned", "Network input", "Training variants", "", "", "")):
        q.axis("off")
        q.set_title(n, fontsize=8.5)
    save(fig, d.a.figures, "04_preprocessing")


def f05_networks(d):
    fig, ax = plt.subplots(figsize=(8.8, 5))
    c = ("#eef0f2", "#e8f1fc", "#e3f6f1", "#fdeee4")
    rows = (("Small CNN\n0.66 M weights", ["Face\n112 x 112 x 3", "4 blocks: 24, 48, 96, 192\n2 x (conv 3x3, norm, ReLU)\nthen max pooling", "Average pooling\nDropout 0.3", "Linear 6\nsoftmax"]),
            ("MobileNetV3-Large\n4.2 M weights", ["Face\n112 x 112 x 3", "15 inverted residual blocks\ndepthwise conv, channel\nattention, hard-swish", "Average pooling\nLinear 1280\nDropout 0.2", "Linear 6\nsoftmax"]),
            ("ResNet-18\n11.2 M weights", ["Face\n112 x 112 x 3", "Conv 7x7, pooling, then\n8 residual blocks\n64, 128, 256, 512", "Average pooling\nDropout 0.3", "Linear 6\nsoftmax"]),
            ("EfficientNet-B0\n4.0 M weights", ["Face\n112 x 112 x 3", "16 inverted residual blocks\ndepthwise conv, channel\nattention, SiLU", "Average pooling\nDropout 0.2", "Linear 6\nsoftmax"]))
    b = {}
    for r, (name, items) in enumerate(rows):
        y = 78 - 25 * r
        ax.text(0, y + 9.5, name, va="center", fontsize=8.5, fontweight="bold")
        for k, (t, x, w) in enumerate(zip(items, (21, 41, 69, 88), (15, 23, 14.5, 12))):
            b[r, k] = (x, y, w, 19, t, c[k])
    flow(ax, b, [((r, k), (r, k + 1)) for r in range(4) for k in range(3)], fontsize=7.8)
    save(fig, d.a.figures, "05_networks")


def history(d, name):
    return json.loads((d.a.runs / name / "history.json").read_text())


def f06_curves(d):
    fig, ax = plt.subplots(2, 4, figsize=(9, 4), sharex="col")
    for k, (run, name) in enumerate(list(NAMES.items())[1:]):
        h = pd.DataFrame(history(d, run)["epochs"])
        ax[0, k].plot(h["epoch"], h["train_loss"], color=GREY, label="Training")
        ax[0, k].plot(h["epoch"], h["val_loss"], color=BLUE, label="Validation")
        ax[1, k].plot(h["epoch"], 100 * h["train_accuracy"], color=GREY)
        ax[1, k].plot(h["epoch"], 100 * h["val_balanced_accuracy"], color=BLUE)
        best = h["val_balanced_accuracy"].idxmax()
        ax[1, k].plot(h.loc[best, "epoch"], 100 * h.loc[best, "val_balanced_accuracy"], "o", color=ORANGE, ms=6)
        ax[0, k].set(title=name, ylim=(0.4, 2))
        ax[1, k].set(xlabel="Epoch", ylim=(10, 100), xticks=(1, 5, 10) if len(h) == 10 else (1, 10, 20))
    ax[0, 0].set_ylabel("Loss")
    ax[1, 0].set_ylabel("Accuracy (%)")
    ax[0, 0].legend(fontsize=8)
    save(fig, d.a.figures, "06_training_curves")


def f07_tuning(d):
    runs = []
    for f in sorted(d.a.runs.glob("tune_*/history.json")):
        h = json.loads(f.read_text())
        runs.append((h["config"]["lr"], h["config"]["weight_decay"], h["best_val"]))
    base = history(d, "base_" + history(d, d.results()["final"])["config"]["model"])
    runs.append((base["config"]["lr"], base["config"]["weight_decay"], base["best_val"]))
    t = pd.DataFrame(runs, columns=["lr", "wd", "score"])
    final = history(d, d.results()["final"])["config"]
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.5), sharey=True)
    for x, key, fixed, value, label in ((ax[0], "lr", "wd", base["config"]["weight_decay"], "Learning rate"), (ax[1], "wd", "lr", final["lr"], "Weight decay")):
        g = t[np.isclose(t[fixed], value)].sort_values(key)
        x.plot(range(len(g)), 100 * g["score"], "o-", color=BLUE, ms=7)
        for i, s in enumerate(g["score"]):
            x.text(i, 100 * s + 0.6, f"{100 * s:.1f}", ha="center", va="bottom", fontsize=8.5)
        x.set_xticks(range(len(g)), [f"{v:g}" for v in g[key]])
        x.set_xlabel(label)
        x.margins(x=0.15)
        x.set_ylim(50, 70)  # a narrower range would make tiny differences look large
    ax[0].set_ylabel("Validation\nbalanced accuracy (%)")
    save(fig, d.a.figures, "07_tuning")


def f08_comparison(d):
    r = d.results()
    m, final = r["models"], r["final"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3), width_ratios=(1.2, 1))
    rows = [(NAMES[n] + (" (delivered)" if n == final else ""), m[n]["image"]["balanced_accuracy"], m[n]["image"]["interval"],
             ORANGE if n == final else GREY if n == "hog_linear" else BLUE) for n in NAMES]
    if final not in NAMES:
        rows.append(("Final model", m[final]["image"]["balanced_accuracy"], m[final]["image"]["interval"], ORANGE))
    dots(ax[0], rows, 1 / 6)
    ax[0].set(title="One image per clip, 18 unseen actors", xlim=(10, 90))
    by_speed = sorted(list(NAMES)[1:], key=lambda n: m[n]["ms_per_face"])
    for k, n in enumerate(by_speed):  # names above and below in turn, so that neighbours do not collide
        ax[1].plot(m[n]["ms_per_face"], 100 * m[n]["image"]["balanced_accuracy"], "o", ms=6 + m[n]["parameters"] / 1e6, color=BLUE, alpha=0.7, mec="white")
        ax[1].annotate(NAMES[n], (m[n]["ms_per_face"], 100 * m[n]["image"]["balanced_accuracy"]), xytext=(0, -20 if k % 2 else 11), textcoords="offset points", ha="center", fontsize=8)
    ax[1].margins(x=0.25, y=0.3)
    ax[1].set(title="Score against speed (circle: weights)", xlabel="Milliseconds per face, one processor core", ylabel="Balanced accuracy (%)")
    save(fig, d.a.figures, "08_model_comparison")


def f09_confusion(d):
    r = d.results()
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 4.2))
    matrix(ax[0], r["models"][r["final"]]["clip"]["confusion"], EMOTIONS, "Final model, five images per clip")
    matrix(ax[1], np.array(r["humans"]["confusion"]) * 100, EMOTIONS, "Human raters, silent clip", counts=False)
    save(fig, d.a.figures, "09_confusion_model_and_humans")


def f10_roc(d):
    r, p = d.results(), d.predictions()
    q = p[r["final"]][:, MIDDLE]
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    for c, colour in enumerate((BLUE, ORANGE, AQUA, YELLOW, "#ee7fac", "#6a4ce2")):
        x, y, _ = roc_curve(p["y"] == c, q[:, c])
        ax.plot(x, y, color=colour, label=f"{EMOTIONS[c]}  {r['models'][r['final']]['image']['per_class'][EMOTIONS[c]]['auc']:.2f}")
    ax.plot([0, 1], [0, 1], color=SOFT, lw=1, ls=(0, (4, 3)))
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="One expression against the rest (AUC)")
    ax.legend(loc="lower right")
    save(fig, d.a.figures, "10_roc")


def f11_experiments(d):
    r = d.results()
    m, f = r["models"], r["models"][r["final"]]

    def line(name, x, colour):
        return name, x["balanced_accuracy"], x["interval"], colour
    rows = [line("Final model, one image", f["image"], ORANGE), line("Final model, five images", f["clip"], BLUE),
            line("Without ImageNet weights", m["side_scratch"]["image"], BLUE),
            line("Leaky split (WRONG design)", m["side_leaky"]["image"], "#ec4647"),
            line("Eyes and forehead hidden", r["half_face"]["eyes and forehead hidden"], GREY),
            line("Mouth and nose hidden", r["half_face"]["mouth and nose hidden"], GREY),
            ("Human rater, silent clip", r["humans"]["single_rater"], r["humans"]["interval"], AQUA)]
    fig, ax = plt.subplots(figsize=(7, 3.1))
    dots(ax, rows, 1 / 6)
    ax.set(xlim=(10, 95), title="Side experiments")
    save(fig, d.a.figures, "11_side_experiments")


def f12_groups(d):
    r = d.results()
    order = {"LO": "low", "MD": "medium", "HI": "high", "XX": "not specified"}
    rows = [(f"{k.split(': ')[0]}: {order.get(k.split(': ')[1], k.split(': ')[1])}  ({g['actors']} actor{'s' if g['actors'] > 1 else ''})", g["balanced_accuracy"], g["interval"] if g["actors"] > 1 else None, GREY if "strength" in k else BLUE)
            for k, g in r["groups"].items()]
    sex = d.table.drop_duplicates("actor").set_index("actor")["sex"]  # women minus men, resampling actors
    score = {s: np.array([v for actor, v in r["each_actor"].items() if sex[int(actor)] == s]) for s in ("Female", "Male")}
    rng = np.random.default_rng(0)
    gap = [np.mean(rng.choice(score["Female"], len(score["Female"]))) - np.mean(rng.choice(score["Male"], len(score["Male"]))) for _ in range(5000)]
    (d.a.out / "women_minus_men.json").write_text(json.dumps({"difference": score["Female"].mean() - score["Male"].mean(), "interval": list(np.percentile(gap, [2.5, 97.5]))}, indent=1))
    fig, ax = plt.subplots(figsize=(7.4, 4))
    dots(ax, rows)
    ax.axvline(100 * r["models"][r["final"]]["image"]["balanced_accuracy"], color=ORANGE, lw=1.2)
    ax.set(xlim=(10, 100), title="Final model by group (orange line: everyone)")
    save(fig, d.a.figures, "12_groups")


def cams(d, rows):
    r = d.results()
    net, config = load(d.a.runs / r["final"])
    x = centre(to_tensor(d.faces[np.asarray(rows), MIDDLE]))
    heat, prob = grad_cam(net, config["model"], x)
    return x.permute(0, 2, 3, 1).numpy(), heat, prob


def f13_gradcam(d):
    p, r = d.predictions(), d.results()
    q, rng, rows = p[r["final"]][:, MIDDLE], np.random.default_rng(0), []
    for c in range(6):  # random among the correct ones, not hand-picked
        rows.append(int(rng.choice(p["rows"][(p["y"] == c) & (q.argmax(1) == c)])))
    x, heat, _ = cams(d, rows)
    fig, ax = plt.subplots(2, 6, figsize=(8, 2.9))
    for k in range(6):
        ax[0, k].imshow(x[k])
        ax[1, k].imshow(x[k])
        ax[1, k].imshow(heat[k], cmap="inferno", alpha=0.5)
        ax[0, k].set_title(EMOTIONS[k], loc="center")
        ax[0, k].axis("off")
        ax[1, k].axis("off")
    save(fig, d.a.figures, "13_grad_cam")


def f14_errors(d):
    p, r = d.predictions(), d.results()
    q = p[r["final"]][:, MIDDLE]
    wrong = np.flatnonzero(q.argmax(1) != p["y"])
    top = wrong[np.argsort(-q[wrong].max(1))]
    seen, pick = set(), []
    for i in top:  # the most confident mistakes, at most one per actor
        if p["actor"][i] not in seen:
            seen.add(p["actor"][i])
            pick.append(i)
        if len(pick) == 12:
            break
    votes = d.table[[f"votes_{e}" for e in EMOTIONS]].to_numpy()
    fig, ax = plt.subplots(2, 6, figsize=(8.6, 3.9))
    for x in ax.flat:
        x.axis("off")
    for x, i in zip(ax.flat, pick):
        row = p["rows"][i]
        x.imshow(d.rgb(row))
        x.set_title(f"asked: {EMOTIONS[p['y'][i]]}\nmodel: {EMOTIONS[q[i].argmax()]}\npeople: {EMOTIONS[votes[row].argmax()]}", fontsize=7.8, fontweight="normal")
    save(fig, d.a.figures, "14_confident_errors")


def f00_cover(d):
    """Picture for the first slide: six expressions of one training actor."""
    t = d.table[(d.table["split"] == "train") & (d.table["level"] == "HI")]
    actor = next(k for k, g in t.groupby("actor") if g["label"].nunique() >= 5 and (g["race"] == "Asian").all() and (g["sex"] == "Female").all())
    rows = [d.table[(d.table["actor"] == actor) & (d.table["label"] == c)].sort_values("level", key=lambda s: s != "HI").index[0] for c in range(6)]
    big = [cv2.resize(d.rgb(r), (420, 420), interpolation=cv2.INTER_CUBIC) for r in rows]
    gap = np.full((420, 16, 3), (58, 31, 69), np.uint8)
    lines = [np.hstack([big[2 * i], gap, big[2 * i + 1]]) for i in range(3)]
    space = np.full((16, lines[0].shape[1], 3), (58, 31, 69), np.uint8)
    cv2.imwrite(str(d.a.figures / "cover.png"), np.vstack([lines[0], space, lines[1], space, lines[2]])[..., ::-1])
    print("figure cover")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--figures", type=Path, default=Path("figures"))
    p.add_argument("--only", nargs="*", help="numbers of the figures to draw, for example 08 09")
    a = p.parse_args()
    torch.set_num_threads(2)
    data = Data(a)
    draw = {k[1:3]: f for k, f in globals().items() if k[0] == "f" and k[1:3].isdigit()}
    for n in a.only or sorted(draw):
        draw[n](data)
