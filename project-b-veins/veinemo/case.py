"""The CASE recordings: which film each person watched when, and the pulse while watching."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import medfilt

from .pulse import FEATURES, features

TYPES = ["amusing", "boring", "relaxing", "scary"]
FILM_TYPE = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2, 7: 3, 8: 3}  # film number -> type (metadata/videos.xlsx)
HZ = 60  # the frame rate of the BADAWI-AGC videos


def schedule(raw):
    """One row per person and film: start and end in seconds, and position in the session."""
    meta = Path(raw) / "case_repo/metadata"
    order = pd.read_excel(meta / "seqs_order_num.xlsx")
    length = pd.read_excel(meta / "videos_duration_num.xlsx").iloc[:, :2].to_numpy(float)
    length = {int(k): v / 1000 for k, v in length}
    rows = []
    for name in order.columns:
        t, position = 0.0, 0
        for video in order[name].dropna().astype(int):
            end = t + length[video]
            if video in FILM_TYPE:
                position += 1
                rows.append((int(name.split("_")[1]), video, FILM_TYPE[video], position, t, end))
            t = end
    return pd.DataFrame(rows, columns=["person", "film", "label", "position", "start", "end"])


class Recording:
    """One person's signals at HZ samples per second."""

    def __init__(self, raw, person):
        from scipy.signal import resample_poly
        d = np.load(Path(raw) / f"case/sub{person}.npz")
        hz = float(d["hz"])
        pulse = medfilt(d["bvp"].astype(float), 5)  # removes one-sample electrical spikes
        self.pulse = resample_poly(pulse - pulse.mean(), HZ, int(hz))
        self.temperature = resample_poly(d["skt"].astype(float), HZ, int(hz), padtype="line")

    def window(self, start, seconds=60, signal="pulse"):
        i = int(round(start * HZ))
        return getattr(self, signal)[i:i + seconds * HZ]


def build(raw, seconds=60):
    """Features of the film's last minute and of the resting minute before it."""
    table, film, rest, warmth = schedule(raw), [], [], []
    for person, rows in table.groupby("person", sort=False):
        rec = Recording(raw, person)
        for r in rows.itertuples():
            film.append(features(rec.window(r.end - seconds, seconds), HZ))
            rest.append(features(rec.window(r.start - seconds, seconds), HZ))
            warmth.append(rec.window(r.end - seconds, seconds, "temperature").mean())
    return table, np.array(film), np.array(rest), np.array(warmth)


__all__ = ["FEATURES", "HZ", "TYPES", "Recording", "build", "schedule"]
