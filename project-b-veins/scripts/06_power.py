"""Link 4: how large must a true effect be before 200 people and seven expressions can show it?"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom


def power(accuracy, people, classes=7, spread=0.05, draws=4000, seed=0):
    """Chance of a significant result (one-sided 5%) when people differ in how readable they are."""
    rng, chance, n = np.random.default_rng(seed), 1 / classes, people * classes
    limit = binom.ppf(0.95, n, chance) + 1  # fewest correct clips that count as better than chance
    k = accuracy * (1 - accuracy) / spread ** 2 - 1
    each = beta.rvs(accuracy * k, (1 - accuracy) * k, size=(draws, people), random_state=rng)
    return float(np.mean(rng.binomial(classes, each).sum(1) >= limit))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    levels = np.round(np.arange(0.143, 0.301, 0.0025), 4)
    out = {"chance": 1 / 7, "accuracies": levels.tolist(), "curves": {}, "smallest_accuracy_with_80_percent_power": {}}
    for people in (20, 40, 100, 200):
        curve = [power(float(x), people) for x in levels]
        out["curves"][people] = curve
        out["smallest_accuracy_with_80_percent_power"][people] = float(levels[next(i for i, v in enumerate(curve) if v >= 0.8)])
    out["false_alarm_rate_at_chance"] = {n: power(1 / 7, n) for n in (20, 40, 100, 200)}
    (a.out / "power.json").write_text(json.dumps(out, indent=1))
    print(out["smallest_accuracy_with_80_percent_power"], out["false_alarm_rate_at_chance"])
