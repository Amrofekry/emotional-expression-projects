"""Draw every figure of the report from the saved results."""
import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pandas as pd

from veinemo.case import FEATURES, HZ, TYPES, Recording, schedule
from veinemo.hand import enhance, hand_mask, region, roi_transform, vein_map
from veinemo.pulse import bandpass, beats, crests
from veinemo.simulate import SITUATIONS, Camera, frames
from veinemo.style import AQUA, BLUE, GREY, INK, ORANGE, SOFT, YELLOW, dots, flow, matrix, plt, save
from veinemo.video import pulse_wave, tiles

COLOURS = dict(zip(TYPES, (BLUE, ORANGE, AQUA, YELLOW)))
NICE = {"heart_rate": "Heart rate (beats/min)", "sdnn": "Beat-interval spread (log)", "rmssd": "Beat-to-beat change (log)",
        "amplitude": "Pulse height (log)", "amplitude_variation": "Height variation", "rise_time": "Rise time (s)",
        "rate_trend": "Heart-rate trend"}


def f01_design(a):
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    c = ("#e8f1fc", "#fdeee4", "#e3f6f1", "#fdf4dc", "#eef0f2")
    b = {"q": (0, 40, 17, 24, "Question\nCan hand-vein video\ntell expressions\napart?", c[4]),
         "l1": (24, 78, 34, 20, "Link 1  Anatomy\n1,782 real NIR images", c[0]), "l2": (24, 53, 34, 20, "Link 2  Physiology\nreal pulse, 30 people, 8 films", c[1]),
         "l3": (24, 28, 34, 20, "Link 3  Camera\nreal images + real pulse, SIMULATED video", c[2]), "l4": (24, 3, 34, 20, "Link 4  Sample size\npower for 200 people", c[3]),
         "r1": (65, 78, 35, 20, "Who is it? Verification error.\nControl: meaningless labels", c[0]),
         "r2": (65, 53, 35, 20, "Film type in unseen people.\nControls: unseen film, order", c[1]),
         "r3": (65, 28, 35, 20, "Heart-rate error; film type again.\nControls: still frame, known rhythm", c[2]),
         "r4": (65, 3, 35, 20, "Smallest accuracy that\ncan be detected", c[3])}
    flow(ax, b, [("l1", "r1"), ("l2", "r2"), ("l3", "r3"), ("l4", "r4")] + [("q", k) for k in ("l1", "l2", "l3", "l4")])
    save(fig, a.figures, "01_study_design")


def f02_pipeline(a):
    fig, ax = plt.subplots(figsize=(8.6, 2.5))
    names = ["NIR video\n60 frames/s", "Hand mask\nOtsu, largest\nregion", "Region of\ninterest\n128 x 128", "Follow the hand\n(ECC image\nalignment)",
             "8 x 8 tile\nbrightness", "Weighted\npulse wave\n0.5-8 Hz", "7 features\nor network", "Prediction\nunseen people"]
    b = {i: (i * 12.7, 30, 10.6, 44, n, "#e8f1fc" if i < 4 else "#e3f6f1" if i < 6 else "#fdeee4") for i, n in enumerate(names)}
    flow(ax, b, [(i, i + 1) for i in range(7)], fontsize=7.6)
    save(fig, a.figures, "02_video_pipeline")


def picture(a, person, side="L", take=1, db=1):
    return cv2.imread(str(a.raw / f"veins/DorsalHandVeins_DB{db}_png/person_{person:03d}_db{db}_{side}{take}.png"), cv2.IMREAD_GRAYSCALE)


def f03_preprocessing(a):
    fig, ax = plt.subplots(3, 4, figsize=(7.2, 5.6))
    for r, person in enumerate((12, 57, 101)):
        g = picture(a, person)
        roi = region(g)
        box = cv2.transform(np.float32([[[0, 0], [128, 0], [128, 128], [0, 128], [0, 0]]]), cv2.invertAffineTransform(roi_transform(hand_mask(g))))[0]
        ax[r, 0].plot(box[:, 0], box[:, 1], color=YELLOW, lw=1.8)
        for k, x in enumerate((g, roi, enhance(roi), np.clip(vein_map(roi), 0, 1))):
            ax[r, k].imshow(x, cmap="gray")
            ax[r, k].axis("off")
    for k, t in enumerate(("Image and region", "Region of interest", "After CLAHE", "Vein map")):
        ax[0, k].set_title(t)
    save(fig, a.figures, "03_vein_preprocessing")


def f04_identity(a, r):
    s = np.load(a.out / "vein_similarity.npz")
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 2.9), width_ratios=(1.25, 1))
    bins = np.linspace(-0.1, 1, 80)
    ax[0].hist(s["DB1_different"], bins, density=True, color=GREY, alpha=0.75, label="Different people")
    ax[0].hist(s["DB1_same"], bins, density=True, color=BLUE, alpha=0.75, label="Same hand")
    ax[0].axvline(r["DB1"]["threshold"], color=INK, lw=1, ls=(0, (4, 3)))
    ax[0].set(title=f"Vein maps identify the hand (error {100 * r['DB1']['eer']:.1f}%)", xlabel="Similarity of two vein maps", ylabel="Density", ylim=(0, 14))
    ax[0].legend()
    m = [r[d]["meaningless_labels"] for d in ("DB1", "DB2")]
    x = np.arange(2)
    for k, (key, label, colour) in enumerate((("random_image_split", "Images split at random", ORANGE), ("split_by_person", "Split by person", BLUE))):
        v = [100 * q[key][0] for q in m]
        ax[1].bar(x + 0.2 * (2 * k - 1), v, 0.36, color=colour, label=label)
        for i, q in enumerate(v):
            ax[1].text(i + 0.2 * (2 * k - 1), q + 2, f"{q:.0f}", ha="center")
    ax[1].axhline(100 / 7, color=SOFT, ls=(0, (4, 3)), lw=1.2)
    ax[1].text(0.5, 100 / 7 + 2, "chance", ha="center", color=SOFT, fontsize=8)
    ax[1].set(title="'Emotion' labels drawn at random", ylabel="Balanced accuracy (%)", ylim=(0, 128), xticks=x, xticklabels=["Database 1", "Database 2"])
    ax[1].grid(axis="x", visible=False)
    ax[1].legend(loc="upper right", ncols=1, fontsize=8)
    save(fig, a.figures, "04_identity_and_leakage")


def f05_schedule(a):
    t = schedule(a.raw)
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    for r in t.itertuples():
        ax.barh(r.person, (r.end - r.start) / 60, left=r.start / 60, color=COLOURS[TYPES[r.label]], height=0.72)
    for n, c in COLOURS.items():
        ax.barh(-5, 0, color=c, label=n)
    ax.set(xlabel="Minutes since the start of the session", ylabel="Person", ylim=(30.7, 0.3), title="Each person saw the eight films in a different order", yticks=(1, 10, 20, 30))
    ax.grid(axis="y", visible=False)
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    save(fig, a.figures, "05_film_order")


def f06_pulse(a, r):
    rec, d = Recording(a.raw, 5), np.load(a.raw / "case/sub5.npz")
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 2.8), width_ratios=(1.7, 1))
    s, n = 900, 10
    wave = bandpass(rec.pulse, HZ, 0.5, 8)[s * HZ:(s + n) * HZ]
    peaks, t = beats(rec.pulse[(s - 20) * HZ:(s + 30) * HZ], HZ) / HZ - 20, np.arange(n * HZ) / HZ
    peaks = peaks[(peaks > 0) & (peaks < n)]
    ecg = d["ecg"][s * 100:(s + n) * 100].astype(float)
    ax[0].plot(t, wave / wave.std(), color=BLUE, label="Pulse wave")
    tips = crests(wave, np.round(peaks * HZ).astype(int), HZ)
    ax[0].plot(t[tips], wave[tips] / wave.std(), "o", ms=5, color=ORANGE, label="Beats found")
    ax[0].plot(np.arange(n * 100) / 100, (ecg - np.median(ecg)) / ecg.std() / 3 - 4, color=GREY, lw=1, label="ECG (reference)")
    ax[0].set(xlabel="Time (s)", title="Beats found in one real recording", yticks=[], xlim=(0, n), ylim=(-5.6, 5.4))
    ax[0].legend(ncols=3, loc="upper center", fontsize=8)
    e = np.load(a.out / "pulse_vs_ecg.npy")
    ax[1].plot([40, 130], [40, 130], color=SOFT, lw=1)
    ax[1].plot(e[:, 2], e[:, 3], ".", ms=4, color=BLUE, alpha=0.5)
    ax[1].set(xlabel="Heart rate from ECG", ylabel="Heart rate from pulse", title=f"{r['pulse_vs_ecg']['minutes']:,} minutes, 30 people")
    save(fig, a.figures, "06_pulse_check")


def row(r, key, name, colour):
    return name, r[key]["balanced_accuracy"], r[key]["interval"], colour


def f07_emotion(a, r, learn):
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.3), width_ratios=(1.25, 1))
    dots(ax[0], [row(r, "main_logistic", "Logistic regression (main)", BLUE), row(r, "svm", "Support vector machine", BLUE), row(r, "forest", "Random forest", BLUE),
                 row(learn, "real_pulse__pulse_cnn", "1-D CNN", BLUE), row(learn, "real_pulse__pulse_cnn_gru", "CNN + GRU", BLUE),
                 row(r, "no_resting_baseline", "Main, without resting minute", GREY), row(r, "unseen_film", "Main, film also unseen", ORANGE)], 0.25)
    ax[0].set(title="Film type from the real pulse", xlim=(10, 60))
    dots(ax[1], [row(r, "order_from_change", "From pulse change", GREY), row(r, "order_from_raw", "From raw pulse", GREY),
                 row(r, "order_from_temperature", "From skin temperature", GREY)], 0.25)
    ax[1].set(title="Control: part of session", xlim=(5, 55))
    save(fig, a.figures, "07_emotion_from_pulse")
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.7))
    matrix(ax[0], r["main_logistic"]["confusion"], TYPES, "Seen films, new people")
    matrix(ax[1], r["unseen_film"]["confusion"], TYPES, "Unseen films, new people")
    save(fig, a.figures, "08_confusion")


def f09_features(a, r):
    fig, ax = plt.subplots(2, 4, figsize=(8.8, 4.2))
    for x, f in zip(ax.flat, FEATURES):
        for k, t in enumerate(TYPES):
            v, lo, hi = r["change_from_rest"][f][t]
            x.plot([k, k], [lo, hi], color=COLOURS[t], lw=2.2)
            x.plot(k, v, "o", ms=6, color=COLOURS[t], mec="white")
        x.axhline(0, color=SOFT, lw=1)
        x.set_title(NICE[f], fontsize=8.5, fontweight="normal")
        x.set_xticks(range(4), [t[:5] + "." if len(t) > 6 else t for t in TYPES], fontsize=7.5)
        x.tick_params(axis="y", labelsize=7.5)
    ax.flat[-1].axis("off")
    ax.flat[-1].text(0.02, 0.55, "Mean change from the\nresting minute before\neach film, with 95%\nintervals over people", va="center", color=SOFT)
    save(fig, a.figures, "09_feature_changes")


def f10_simulation(a):
    sim = importlib.import_module("scripts.04_simulate")
    wave = sim.clean_wave(a.raw, 6)[60000:60000 + 20 * HZ]
    fig, ax = plt.subplots(2, 3, figsize=(8.8, 4), width_ratios=(1, 1.6, 1.6))
    for r, (name, k) in enumerate((("hand held still", 0.005), ("restless hand", 0.001))):
        f = list(frames(picture(a, 6), wave, Camera(strength=k, **SITUATIONS[name]), np.random.default_rng(3)))
        t, _ = tiles(f)
        found, _ = pulse_wave(t, HZ)
        ax[r, 0].imshow(f[0], cmap="gray")
        ax[r, 0].axis("off")
        ax[r, 0].set_title(f"{name.capitalize()},\npulse {100 * k:.1f}% of brightness", fontsize=8.5)
        x = np.arange(len(t)) / HZ
        ax[r, 1].plot(x, 100 * (t.mean((1, 2)) / t.mean() - 1), color=GREY, lw=1)
        ax[r, 1].set(ylabel="Brightness (%)", xlim=(0, 20))
        ax[r, 2].plot(x, wave / wave.std(), color=ORANGE, lw=1.2, label="True pulse")
        ax[r, 2].plot(x, found / found.std(), color=BLUE, lw=1.2, label="Found in video")
        ax[r, 2].set(xlim=(0, 10), yticks=[], ylim=(-3.5, 5))
    ax[0, 1].set_title("Average brightness of the hand")
    ax[0, 2].set_title("Pulse after processing")
    ax[0, 2].legend(ncols=2, loc="upper center", fontsize=8)
    for x in ax[1, 1:]:
        x.set_xlabel("Time (s)")
    save(fig, a.figures, "10_simulated_video")


def f11_sweep(a):
    d = pd.read_csv(a.out / "sweep.csv")
    d["error"] = (d["video_heart_rate"] - d["true_heart_rate"]).abs()
    d["good"] = d["error"] < 5
    luck = d.loc[d["strength"] == 0, "good"].mean()  # videos without any pulse
    shown = {f"{t:.2f}": {"videos_shown": float((d["quality"] >= t).mean()), "right_if_shown": float(d.loc[d["quality"] >= t, "good"].mean())}
             for t in np.arange(0.2, 0.61, 0.05)}
    (a.out / "camera.json").write_text(json.dumps({
        "videos": len(d), "people": int(d["person"].nunique()), "right_by_luck": float(luck),
        "right": {n: {f"{100 * k:g}%": float(v) for k, v in g.groupby("strength")["good"].mean().items()} for n, g in d.groupby("situation", sort=False)},
        "correlation": {n: {f"{100 * k:g}%": float(v) for k, v in g.groupby("strength")["correlation"].median().items()} for n, g in d.groupby("situation", sort=False)},
        "quality_threshold": shown}, indent=1))
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3))
    for (name, g), c in zip(d.groupby("situation", sort=False), (BLUE, AQUA, ORANGE)):
        m = g.groupby("strength").agg(good=("good", "mean"), r=("correlation", "median"))
        x = np.arange(len(m))
        ax[0].plot(x, 100 * m["good"], "o-", color=c, ms=6, label=name)
        ax[1].plot(x, m["r"], "o-", color=c, ms=6, label=name)
    for x in ax:
        x.set_xticks(range(len(m)), [f"{100 * k:g}" for k in m.index])
        x.set_xlabel("Pulse strength (% of brightness)")
    ax[0].axhline(100 * luck, color=SOFT, lw=1.2, ls=(0, (4, 3)))
    ax[0].text(5.1, 100 * luck - 7, "by luck, without any pulse", ha="right", color=SOFT, fontsize=8)
    ax[0].set(ylabel="Videos (%)", ylim=(0, 104), title="Heart rate right within 5 beats/min (simulation)")
    ax[1].set(ylabel="Median correlation", ylim=(-0.1, 1.04), title="Recovered against true wave (simulation)")
    ax[1].legend(loc="upper left")
    save(fig, a.figures, "11_camera_limits")


def f12_learning(a, r):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), width_ratios=(1, 1))
    dots(ax[0], [row(r, "simulated_video_features", "Pulse features", BLUE), row(r, "simulated_video__video_cnn_gru", "Video CNN + GRU", BLUE),
                 row(r, "simulated_video__video_3d_cnn", "3-D CNN", BLUE)], 0.25)
    ax[0].set(title="Film type from SIMULATED video", xlim=(10, 60))
    dots(ax[1], [row(r, "positive_control__video_cnn_gru", "Known rhythm, CNN + GRU", AQUA), row(r, "positive_control__video_3d_cnn", "Known rhythm, 3-D CNN", AQUA),
                 row(r, "single_frame_new_people", "Still frame, new people", GREY), row(r, "frames_split_by_person", "Frames split by person", GREY),
                 row(r, "frames_random_split_WRONG", "Frames split at random", ORANGE)], 0.25)
    ax[1].set(title="Controls (simulated video)", xlim=(0, 112))
    save(fig, a.figures, "12_video_learning")


def f13_networks(a):
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    c = ("#eef0f2", "#e8f1fc", "#e3f6f1", "#fdeee4")
    b = {}
    for r, (y, items) in enumerate((
            (78, ["Pulse wave\n2 x 1200", "Conv1d x4\n16-32-32-48\nstride 2", "Mean and max\nover time", "Dropout 0.4\nLinear 4"]),
            (53, ["Pulse wave\n2 x 1200", "Conv1d x3\n16-32-32\nstride 2", "Bidirectional\nGRU 2 x 32", "Mean over time\nDropout, Linear 4"]),
            (28, ["Tile video\n900 x 8 x 8", "Conv2d on each\nframe: 8, 16", "Conv1d x3, then\nGRU 2 x 32", "Mean over time\nDropout, Linear 4"]),
            (3, ["Tile video\n900 x 8 x 8", "Conv3d x4\n8-16-32-48\n9 frames deep", "Mean and max\nover time", "Dropout 0.4\nLinear 4"]))):
        for k, t in enumerate(items):
            b[r, k] = (19 + 20.8 * k, y, 17, 20, t, c[k])
        ax.text(0, y + 10, ("1-D CNN\n28,580 weights", "CNN + GRU\n27,204 weights", "Video CNN + GRU\n31,364 weights", "3-D CNN\n99,164 weights")[r], va="center", fontsize=8.5, fontweight="bold")
    flow(ax, b, [((r, k), (r, k + 1)) for r in range(4) for k in range(3)], fontsize=8)
    save(fig, a.figures, "13_networks")


def f14_power(a):
    p = json.loads((a.out / "power.json").read_text())
    fig, ax = plt.subplots(figsize=(6, 3))
    for (n, curve), c in zip(p["curves"].items(), ("#9dc8f7", "#519ced", "#1b64be", "#0e3d7e")):
        ax.plot(100 * np.array(p["accuracies"]), 100 * np.array(curve), color=c, label=f"{n} people")
    ax.axhline(80, color=SOFT, ls=(0, (4, 3)), lw=1)
    ax.axvline(100 / 7, color=SOFT, lw=1)
    ax.text(100 / 7 + 0.15, 96, "chance", color=SOFT, fontsize=8)
    ax.set(xlabel="True accuracy with seven expressions (%)", ylabel="Chance to detect it (%)", title="How many people are needed?", xlim=(14, 28), ylim=(0, 102))
    ax.legend(loc="lower right")
    save(fig, a.figures, "14_power")


def f16_curves(a, r):
    fig, ax = plt.subplots(1, 4, figsize=(9.2, 2.5), sharey=True)
    names = {"real_pulse__pulse_cnn": "1-D CNN\nreal pulse", "real_pulse__pulse_cnn_gru": "CNN + GRU\nreal pulse",
             "simulated_video__video_cnn_gru": "Video CNN + GRU\nsimulated video", "simulated_video__video_3d_cnn": "3-D CNN\nsimulated video"}
    for x, (key, title) in zip(ax, names.items()):
        c = np.array(r[key]["curve"])
        x.plot(c[:, 0], c[:, 1], color=GREY, label="Training people")
        x.plot(c[:, 0], c[:, 2], color=BLUE, label="New people")
        x.axhline(np.log(4), color=SOFT, lw=1, ls=(0, (4, 3)))
        x.set_title(title, fontsize=8.5)
        x.set_xlabel("Epoch")
    ax[0].set_ylabel("Loss (dashed: guessing)")
    ax[0].legend(fontsize=7.5)
    save(fig, a.figures, "16_learning_curves")


def cover(a):
    """Picture for the first slide: one vein map in the colours of the slides."""
    m = np.clip(cv2.resize(vein_map(region(picture(a, 101))), (1024, 1024), interpolation=cv2.INTER_CUBIC), 0, 1)[..., None]
    dark, bright = np.float32([60, 59, 15]), np.float32([48, 160, 224])  # blue, green, red
    image = np.ones((1024, 1024, 3), np.float32) * dark * (1 - m) + bright * m
    cv2.imwrite(str(a.figures / "cover.png"), image[:, 100:924].astype(np.uint8))
    print("figure cover")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--figures", type=Path, default=Path("figures"))
    p.add_argument("--only", nargs="*", help="numbers of the figures to draw, for example 04 11")
    a = p.parse_args()

    def results(name):
        return json.loads((a.out / f"{name}.json").read_text())
    jobs = {"01": lambda: f01_design(a), "02": lambda: f02_pipeline(a), "03": lambda: f03_preprocessing(a),
            "04": lambda: f04_identity(a, results("vein_identity")), "05": lambda: f05_schedule(a), "06": lambda: f06_pulse(a, results("pulse_emotion")),
            "07": lambda: f07_emotion(a, results("pulse_emotion"), results("learning")), "09": lambda: f09_features(a, results("pulse_emotion")),
            "10": lambda: f10_simulation(a), "11": lambda: f11_sweep(a), "12": lambda: f12_learning(a, results("learning")),
            "13": lambda: f13_networks(a), "14": lambda: f14_power(a), "16": lambda: f16_curves(a, results("learning")), "cover": lambda: cover(a)}
    for n in a.only or jobs:
        jobs[n]()
