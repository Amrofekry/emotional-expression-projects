"""Run every training of the protocol in the right order, then stop before the test.

Finished runs are kept, so the script can be stopped and started again. All choices use validation actors only and
are written to results/choices.json.
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRETRAINED = ("mobilenet_v3_large", "resnet18", "efficientnet_b0")


def history(a, name):
    f = a.runs / name / "history.json"
    return json.loads(f.read_text()) if f.exists() else None


def finished(a, name):
    h = history(a, name)
    return h is not None and ("epochs" not in h or len(h["epochs"]) == h["config"]["epochs"])


def run(a, jobs):
    """Run {name: options}, several at the same time, and stop at the first failure."""
    todo = {n: o for n, o in jobs.items() if not finished(a, n)}
    a.logs.mkdir(exist_ok=True)

    def one(item):
        name, options = item
        command = [sys.executable, str(HERE / "04_train.py"), name, "--data", str(a.data), "--runs", str(a.runs),
                   "--threads", str(max(1, a.cores // max(1, min(len(todo), a.cores)))), *map(str, options)]
        with open(a.logs / f"{name}.log", "w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"{name}: validation {history(a, name)['best_val']:.3f}", flush=True)
    with ThreadPoolExecutor(a.cores) as pool:
        list(pool.map(one, todo.items()))


def best(a, names):
    return max(names, key=lambda n: history(a, n)["best_val"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--logs", type=Path, default=Path("logs"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--cores", type=int, default=4, help="trainings to run at the same time")
    a = p.parse_args()

    if not finished(a, "hog_linear"):
        subprocess.run([sys.executable, str(HERE / "03_baseline.py"), "--data", str(a.data), "--runs", str(a.runs)], check=True)
    base = {f"base_{m}": ["--model", m, "--epochs", 10] for m in PRETRAINED}
    run(a, base)
    first = best(a, base)
    model = history(a, first)["config"]["model"]
    print("best pretrained network:", model, flush=True)

    rates = {f"tune_lr_{lr:g}": ["--model", model, "--epochs", 10, "--lr", lr] for lr in (1e-4, 1e-3)}
    run(a, rates)
    lr = history(a, best(a, [first, *rates]))["config"]["lr"]
    print("best learning rate:", lr, flush=True)

    decays = {f"tune_wd_{w:g}": ["--model", model, "--epochs", 10, "--lr", lr, "--weight-decay", w] for w in (0.005, 0.2)}
    run(a, decays)
    final = best(a, [first, *rates, *decays])
    weight_decay = history(a, final)["config"]["weight_decay"]
    print("best weight decay:", weight_decay, "final run:", final, flush=True)
    a.out.mkdir(exist_ok=True)
    tried = {n: history(a, n)["best_val"] for n in ("hog_linear", *base, *rates, *decays)}
    (a.out / "choices.json").write_text(json.dumps({"final": final, "model": model, "lr": lr, "weight_decay": weight_decay,
                                                    "validation": tried}, indent=1))

    recipe = ["--model", model, "--lr", lr, "--weight-decay", weight_decay]
    run(a, {"final_seed1": [*recipe, "--epochs", 10, "--seed", 1], "final_seed2": [*recipe, "--epochs", 10, "--seed", 2],
            "side_leaky": [*recipe, "--epochs", 10, "--leaky"], "side_scratch": [*recipe, "--epochs", 20, "--scratch"],
            "base_small_cnn": ["--model", "small_cnn", "--scratch", "--epochs", 20]})
    print("all trainings finished; next: python scripts/05_test.py", final)
