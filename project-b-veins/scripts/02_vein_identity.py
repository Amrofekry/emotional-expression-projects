"""Link 1: what does a still vein picture carry, and how can a wrong split turn that into a false emotion result?"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from sklearn.model_selection import GroupKFold, KFold

from veinemo.evaluate import balanced_accuracy
from veinemo.hand import region, vein_map

EXPRESSIONS = 7


def read(folder):
    """Vein maps of all pictures, shrunk to 64 x 64, with person and hand numbers."""
    maps, person, hand, failed = [], [], [], []
    for f in sorted(Path(folder).glob("person_*.png")):
        _, p, _, tag = f.stem.split("_")
        try:
            grey = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            m = cv2.resize(np.clip(vein_map(region(grey)), 0, 1), (64, 64), interpolation=cv2.INTER_AREA)
        except Exception as e:
            failed.append(f"{f.name}: {e}")
            continue
        maps.append(m), person.append(int(p)), hand.append(2 * int(p) + (tag[0] == "R"))
    return np.array(maps), np.array(person), np.array(hand), failed


def similarity(maps, shift=8):
    """Highest correlation between every two maps over small displacements."""
    n, s = len(maps), maps.shape[-1]
    x = maps - maps.mean((1, 2), keepdims=True)
    x /= np.sqrt((x ** 2).sum((1, 2), keepdims=True))
    f = np.fft.rfft2(x, (2 * s, 2 * s)).astype(np.complex64)
    near = np.r_[0:shift + 1, -shift:0]
    out = np.zeros((n, n), np.float32)
    for i in range(n):
        for j0 in range(i, n, 256):
            c = np.fft.irfft2(f[i] * np.conj(f[j0:j0 + 256]), (2 * s, 2 * s))
            out[i, j0:j0 + 256] = c[:, near][:, :, near].max((1, 2))
    return np.maximum(out, out.T)


def equal_error_rate(same, different):
    """The error rate at the threshold where false matches and false rejections are equal."""
    t = np.unique(np.concatenate([same, np.quantile(different, np.linspace(0, 1, 5001))]))
    reject = np.searchsorted(np.sort(same), t, side="left") / len(same)
    accept = 1 - np.searchsorted(np.sort(different), t, side="left") / len(different)
    i = int(np.argmin(np.abs(reject - accept)))
    return float((reject[i] + accept[i]) / 2), float(t[i])


def eer_interval(sim, hand, person, n=200, seed=0):
    """Resample people; pairs of one person with a copy of itself are not counted as different."""
    rng, ids, s = np.random.default_rng(seed), np.unique(person), []
    rows = {p: np.flatnonzero(person == p) for p in ids}
    for _ in range(n):
        pick = np.concatenate([rows[p] for p in rng.choice(ids, len(ids))])
        a, b = np.triu_indices(len(pick), 1)
        a, b = pick[a], pick[b]
        keep = a != b
        same = keep & (hand[a] == hand[b])
        diff = keep & (person[a] != person[b])
        s.append(equal_error_rate(sim[a, b][same], sim[a, b][diff])[0])
    return [float(v) for v in np.percentile(s, [2.5, 97.5])]


def nearest(sim, label, folds):
    """Copy the label of the most similar training picture."""
    pred = np.zeros(len(label), int)
    for train, test in folds:
        pred[test] = label[train][sim[np.ix_(test, train)].argmax(1)]
    return pred


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("data/raw/veins"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--draws", type=int, default=50, help="how many times meaningless labels are drawn")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    results, scores = {}, {}
    for db in ("DB1", "DB2"):
        maps, person, hand, failed = read(a.raw / f"DorsalHandVeins_{db}_png")
        sim = similarity(maps)
        i, j = np.triu_indices(len(maps), 1)
        same, diff = sim[i, j][hand[i] == hand[j]], sim[i, j][person[i] != person[j]]
        eer, threshold = equal_error_rate(same, diff)
        first = [np.flatnonzero(hand == h)[0] for h in np.unique(hand)]
        probe = np.setdiff1d(np.arange(len(hand)), first)
        rank1 = float(np.mean(hand[first][sim[np.ix_(probe, first)].argmax(1)] == hand[probe]))

        # Every hand gets a meaningless label; two ways of splitting the same pictures
        image_split = list(KFold(5, shuffle=True, random_state=0).split(maps))
        person_split = list(GroupKFold(5).split(maps, groups=person))
        rng, wrong, right = np.random.default_rng(0), [], []
        for _ in range(a.draws):
            fake = np.arange(hand.max() + 1) % EXPRESSIONS
            fake = rng.permutation(fake)[hand]
            wrong.append(balanced_accuracy(fake, nearest(sim, fake, image_split)))
            right.append(balanced_accuracy(fake, nearest(sim, fake, person_split)))
        results[db] = {"pictures": len(maps), "people": len(np.unique(person)), "hands": len(np.unique(hand)), "failed": failed,
                       "same_hand_pairs": len(same), "different_people_pairs": len(diff), "eer": eer, "threshold": threshold,
                       "eer_interval": eer_interval(sim, hand, person), "rank1": rank1,
                       "meaningless_labels": {"chance": 1 / EXPRESSIONS, "random_image_split": [float(np.mean(wrong)), float(np.std(wrong))],
                                              "split_by_person": [float(np.mean(right)), float(np.std(right))]}}
        scores[f"{db}_same"], scores[f"{db}_different"] = same, diff[:: max(1, len(diff) // 20000)]
        print(db, json.dumps(results[db]), flush=True)
    np.savez_compressed(a.out / "vein_similarity.npz", **scores)
    (a.out / "vein_identity.json").write_text(json.dumps(results, indent=1))
