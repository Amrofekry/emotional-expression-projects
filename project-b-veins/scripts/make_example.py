"""Write simulated example videos and a table, to try app.py and 07_analyse_videos.py without real recordings.

The expression labels in the table are drawn at random: a correct analysis must find nothing in them.
"""
import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pandas as pd

from veinemo.case import HZ
from veinemo.simulate import SITUATIONS, Camera, frames

simulate = importlib.import_module("scripts.04_simulate")


def write(path, stream):
    """Lossless video: ordinary compression can remove the pulse."""
    out = None
    for f in stream:
        if out is None:
            out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), HZ, f.shape[::-1], isColor=False)
            if not out.isOpened():
                raise IOError("This OpenCV build cannot write FFV1 video")
        out.write(f)
    out.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/example"))
    p.add_argument("--people", type=int, default=6)
    p.add_argument("--clips", type=int, default=3)
    p.add_argument("--seconds", type=int, default=30)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng, rows = np.random.default_rng(0), []
    for person in range(1, a.people + 1):
        wave = simulate.clean_wave(a.raw, person)
        for clip, label in enumerate(rng.permutation(["anger", "joy", "sadness"] * a.clips)[: a.clips]):
            start = 600 + 200 * clip
            name = f"simulated_{person:02d}_{clip + 1}.avi"
            write(a.out / name, frames(simulate.hand_picture(a.raw, person, clip % 4 + 1),
                                       wave[start * HZ:(start + a.seconds) * HZ], Camera(**SITUATIONS["small movements"]), rng))
            rows.append((name, f"P{person:02d}", label, clip + 1))
    pd.DataFrame(rows, columns=["path", "person", "expression", "order"]).to_csv(a.out / "videos.csv", index=False)
    print(f"wrote {len(rows)} videos to {a.out}")
