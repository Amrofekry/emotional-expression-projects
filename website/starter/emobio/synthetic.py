"""Made-up data for testing the pipeline. It says nothing about real emotions.

The vein videos can be made in three ways, so you can see how each one shows up
in the results:
    none       emotion leaves no trace; every method should score at chance
    pulse      emotion changes the pulse rate, visible only over time
    order      emotion leaves no trace, but every person was recorded in the same
               emotion order while the hand slowly warmed up (a confound)
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

EMOTIONS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]

# mouth curve (+ is a smile), mouth opening, brow height, brow tilt (+ is inner end down)
_FACE = {
    "anger": (-0.4, 0.1, -0.5, 1.0), "disgust": (-0.6, 0.3, -0.3, 0.4),
    "fear": (-0.3, 0.6, 0.7, -0.7), "happiness": (1.0, 0.3, 0.1, 0.0),
    "neutral": (0.0, 0.0, 0.0, 0.0), "sadness": (-1.0, 0.0, 0.2, -0.9),
    "surprise": (0.0, 1.0, 1.0, 0.0),
}


def _face(person, emotion, rng, size=128):
    curve, opening, brow, tilt = np.array(_FACE[emotion]) + rng.normal(0, 0.15, 4)
    img = np.full((size, size, 3), 60, np.uint8)
    c = size // 2 + rng.integers(-3, 4)
    skin = tuple(int(v) for v in person["skin"])
    cv2.ellipse(img, (c, size // 2), (person["w"], person["h"]), 0, 0, 360, skin, -1, cv2.LINE_AA)
    for side in (-1, 1):
        x = c + side * person["eyes"]
        cv2.circle(img, (x, 54), 5, (30, 30, 30), -1, cv2.LINE_AA)
        y = 42 - 5 * brow
        cv2.line(img, (x - side * 9, int(y + 4 * tilt)), (x + side * 9, int(y - 4 * tilt)),
                 (30, 30, 30), 3, cv2.LINE_AA)
    t = np.linspace(-1, 1, 25)
    top = np.stack([c + 20 * t, 90 + 9 * curve * (1 - t**2) - 4 * curve], 1)
    bottom = top + np.stack([0 * t, 1 + 12 * max(opening, 0) * (1 - t**2)], 1)
    cv2.fillPoly(img, [np.concatenate([top, bottom[::-1]]).astype(np.int32)], (40, 40, 110), cv2.LINE_AA)
    cv2.polylines(img, [top.astype(np.int32)], False, (40, 40, 110), 3, cv2.LINE_AA)
    noisy = img + rng.normal(0, 8, img.shape)
    return noisy.clip(0, 255).astype(np.uint8)


def make_faces(out_dir, n_subjects=20, per_emotion=2, seed=0):
    out_dir, rng, rows = Path(out_dir), np.random.default_rng(seed), []
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    for s in range(n_subjects):
        tone = rng.uniform(0.5, 1.0)
        person = {"skin": np.array([150, 180, 225]) * tone, "w": int(rng.integers(36, 46)),
                  "h": int(rng.integers(48, 58)), "eyes": int(rng.integers(14, 20))}
        for e in EMOTIONS:
            for k in range(per_emotion):
                rel = f"images/s{s:03d}_{e}_{k}.png"
                cv2.imwrite(str(out_dir / rel), _face(person, e, rng))
                rows.append((rel, f"s{s:03d}", e))
    path = out_dir / "manifest.csv"
    pd.DataFrame(rows, columns=["path", "subject_id", "emotion"]).to_csv(path, index=False)
    return path


def _hand(rng, size):
    """A bright hand shape and a darkness map of its veins."""
    hand = np.zeros((size, size), np.float32)
    c = size // 2
    cv2.ellipse(hand, (c, c), (int(size * 0.34), int(size * 0.42)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    veins = np.zeros_like(hand)
    for x0 in np.linspace(0.3, 0.7, int(rng.integers(3, 6))) * size:
        y = np.linspace(0.12, 0.88, 12) * size
        x = x0 + np.cumsum(rng.normal(0, size * 0.018, 12))
        cv2.polylines(veins, [np.stack([x, y], 1).astype(np.int32)], False, 1.0,
                      int(rng.integers(1, 4)), cv2.LINE_AA)
    return cv2.GaussianBlur(hand, (0, 0), 2), cv2.GaussianBlur(veins, (0, 0), 1) * (hand > 0.5)


def make_veins(out_dir, signal="pulse", n_subjects=20, seconds=8, fps=30, size=96, seed=0):
    if signal not in ("none", "pulse", "order"):
        raise ValueError(f"Unknown signal: {signal}")
    out_dir, rng, rows = Path(out_dir), np.random.default_rng(seed), []
    (out_dir / "videos").mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * fps)) / fps
    for s in range(n_subjects):
        hand, veins = _hand(rng, size)
        rest, brightness, depth = rng.normal(1.1, 0.04), rng.uniform(130, 180), rng.uniform(25, 45)
        order = np.arange(7) if signal == "order" else rng.permutation(7)
        for position, k in enumerate(order, start=1):
            rate = rest + (0.16 * (k - 3) if signal == "pulse" else 0) + rng.normal(0, 0.02)
            pulse = 0.012 * np.sin(2 * np.pi * rate * t + rng.uniform(0, 6.28))
            # Veins widen and darken as the hand warms, recording after recording.
            warm = 1 + 0.10 * (position - 1) + rng.normal(0, 0.02)
            rel = f"videos/s{s:03d}_{EMOTIONS[k]}.avi"
            writer = cv2.VideoWriter(str(out_dir / rel), cv2.VideoWriter_fourcc(*"MJPG"), fps, (size, size))
            if not writer.isOpened():
                raise IOError("OpenCV cannot write MJPG video on this machine")
            shift = np.cumsum(rng.normal(0, 0.03, (len(t), 2)), axis=0)
            for i in range(len(t)):
                f = 15 + hand * brightness * (1 + pulse[i]) - veins * depth * warm
                f = cv2.warpAffine(f, np.float32([[1, 0, shift[i, 0]], [0, 1, shift[i, 1]]]), (size, size),
                                   borderMode=cv2.BORDER_REPLICATE)
                f = (f + rng.normal(0, 3, f.shape)).clip(0, 255).astype(np.uint8)
                writer.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
            writer.release()
            rows.append((rel, f"s{s:03d}", EMOTIONS[k], position))
    path = out_dir / "manifest.csv"
    pd.DataFrame(rows, columns=["path", "subject_id", "emotion", "order"]).to_csv(path, index=False)
    return path
