"""Link 3: animate real vein pictures with real pulse waves and send them through the full video pipeline.

Writes results/sweep.csv and, for the learning experiments, data/processed/simulated.npz and control.npz.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pandas as pd

from veinemo.case import FEATURES, HZ, Recording, schedule
from veinemo.pulse import bandpass, beats, features
from veinemo.simulate import SITUATIONS, Camera, frames
from veinemo.video import pulse_wave, tiles

SECONDS = 60
STRENGTHS = (0.0, 0.0002, 0.0005, 0.001, 0.002, 0.005)
CONTROL_RATES = (55, 70, 85, 100)  # beats per minute that encode the label in the positive control


def clean_wave(raw, person):
    """The person's whole pulse recording, filtered, with a typical beat height of 1."""
    rec = Recording(raw, person)
    peaks, wave = beats(rec.pulse, HZ), bandpass(rec.pulse, HZ, 0.5, 8)
    return wave / np.median([wave[j] - wave[i:j].min() for i, j in zip(peaks[:-1], peaks[1:])])


def hand_picture(raw, person, take):
    return cv2.imread(str(raw / f"veins/DorsalHandVeins_DB1_png/person_{person:03d}_db1_L{take}.png"), cv2.IMREAD_GRAYSCALE)


def record(picture, wave, camera, rng):
    """Simulate one clip and analyse it exactly as a real video would be."""
    t, _ = tiles(frames(picture, wave, camera, rng))
    found, quality = pulse_wave(t, HZ)
    small = t[: len(t) // 4 * 4].reshape(-1, 4, 8, 8).mean(1).astype(np.float32)  # 15 frames per second
    return features(found, HZ), quality, small, found


def one_person(job):
    raw, person, what = job
    cv2.setNumThreads(1)
    wave, films, out = clean_wave(raw, person), schedule(raw).query("person == @person"), []

    def part(start):
        return wave[int(start * HZ):int(start * HZ) + SECONDS * HZ]
    if what == "sweep":
        r = films.iloc[person % 8]  # one film per person, spread over the session
        truth = part(r.end - SECONDS)
        real = features(truth, HZ)
        for s, (name, kind) in enumerate(SITUATIONS.items()):
            for k, strength in enumerate(STRENGTHS):
                rng = np.random.default_rng([person, s, k])
                f, quality, _, found = record(hand_picture(raw, person, 1), truth, Camera(strength=strength, **kind), rng)
                out.append({"person": person, "situation": name, "strength": strength, "quality": quality,
                            "correlation": np.corrcoef(found, truth)[0, 1],
                            **{f"true_{n}": v for n, v in zip(FEATURES, real)}, **{f"video_{n}": v for n, v in zip(FEATURES, f)}})
        return out
    camera = Camera(strength=0.005, **SITUATIONS["small movements"])
    for i, r in enumerate(films.itertuples()):
        rng = np.random.default_rng([person, i, 99])
        picture = hand_picture(raw, person, int(rng.integers(1, 5)))
        if what == "control":  # the same real wave, played faster or slower so that its rate tells the label
            piece = part(r.end - SECONDS)
            target = CONTROL_RATES[r.label] + rng.normal(0, 3)
            speed = target / features(piece, HZ)[0]
            long = wave[max(0, int(r.end * HZ) - int(SECONDS * HZ * max(speed, 1)) - 1):int(r.end * HZ)]
            where = np.arange(SECONDS * HZ) * speed
            f, _, small, _ = record(picture, np.interp(where, np.arange(len(long)), long), camera, rng)
            out.append((r.label, person, r.film, r.position, f, f * np.nan, small, small[:0]))
        else:
            during, _, small, _ = record(picture, part(r.end - SECONDS), camera, rng)
            before, _, rest, _ = record(picture, part(r.start - SECONDS), camera, rng)
            out.append((r.label, person, r.film, r.position, during, before, small, rest))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["sweep", "emotion", "control"])
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--processed", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--people", type=int, default=30)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.processed.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        rows = []
        for i, r in enumerate(pool.map(one_person, [(a.raw, q, a.what) for q in range(1, a.people + 1)])):
            rows += r
            print(f"person {i + 1}/{a.people}", flush=True)
    if a.what == "sweep":
        pd.DataFrame(rows).to_csv(a.out / "sweep.csv", index=False)
    else:
        label, person, film, position, during, before, video, rest = zip(*rows)
        name = "simulated" if a.what == "emotion" else "control"
        np.savez(a.processed / f"{name}.npz", label=label, person=person, film_number=film, position=position,
                 during=np.array(during), before=np.array(before), video=np.array(video), rest=np.array(rest))
