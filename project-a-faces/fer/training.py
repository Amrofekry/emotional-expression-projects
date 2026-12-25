"""Train one network and keep the epoch that does best on the validation actors."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .evaluate import balanced_accuracy
from .images import augment, centre, normalise, to_tensor
from .models import build

MIDDLE = 2  # index of the middle one of the five stored frames


@torch.no_grad()
def predict(net, faces, rows, frames=(MIDDLE,), batch=128):
    """Probabilities (len(rows), len(frames), 6)."""
    net.eval()
    out = []
    for f in frames:
        out.append(torch.cat([net(normalise(centre(to_tensor(faces[rows[i:i + batch], f])))).softmax(1)
                              for i in range(0, len(rows), batch)]))
    return torch.stack(out, 1).numpy()


def train(faces, labels, tr, va, out, model="resnet18", pretrained=True, lr=3e-4, weight_decay=0.05,
          epochs=12, batch=32, smoothing=0.1, seed=0, log=print):
    """Each epoch shows one randomly chosen frame of every training clip."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    g, rng = torch.Generator().manual_seed(seed), np.random.default_rng(seed)
    net = build(model, pretrained).to(memory_format=torch.channels_last)  # faster on processors
    weight = torch.tensor(len(tr) / (6 * np.bincount(labels[tr], minlength=6)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=smoothing)
    decay = [p for p in net.parameters() if p.ndim > 1]
    plain = [p for p in net.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay}, {"params": plain, "weight_decay": 0.0}], lr=lr)
    steps = len(tr) // batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.15)
    config = dict(model=model, pretrained=pretrained, lr=lr, weight_decay=weight_decay, epochs=epochs, batch=batch,
                  smoothing=smoothing, seed=seed, train_clips=len(tr), val_clips=len(va))
    history, best, unfinished = [], -1.0, out / "unfinished.pt"
    if unfinished.exists():  # an earlier run was interrupted: go on after its last complete epoch
        saved = torch.load(unfinished, map_location="cpu", weights_only=True)
        if saved["config"] == config:
            net.load_state_dict(saved["net"])
            opt.load_state_dict(saved["opt"])
            schedule.load_state_dict(saved["schedule"])
            g.set_state(saved["augment"])
            torch.set_rng_state(saved["dropout"])
            rng.bit_generator.state = json.loads(saved["order"])
            history, best = saved["history"], saved["best"]
            log(f"{out.name}: going on after epoch {len(history)}")
    for epoch in range(len(history) + 1, epochs + 1):
        t0, order, total, right = time.time(), rng.permutation(tr), 0.0, 0
        net.train()
        for i in range(steps):
            rows = order[i * batch:(i + 1) * batch]
            x = normalise(augment(to_tensor(faces[rows, rng.integers(0, 5, len(rows))]), g))
            y = torch.as_tensor(labels[rows])
            scores = net(x)
            loss = loss_fn(scores, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            schedule.step()
            total += loss.item()
            right += int((scores.argmax(1) == y).sum())
        p = predict(net, faces, va)[:, 0]
        val_loss = float(nn.functional.nll_loss(torch.log(torch.as_tensor(p).clamp_min(1e-9)), torch.as_tensor(labels[va])))
        row = {"epoch": epoch, "train_loss": total / steps, "train_accuracy": right / (steps * batch), "val_loss": val_loss,
               "val_balanced_accuracy": balanced_accuracy(labels[va], p.argmax(1)), "seconds": time.time() - t0}
        history.append(row)
        log(f"{out.name} epoch {epoch}: train {row['train_accuracy']:.3f} val {row['val_balanced_accuracy']:.3f} "
            f"loss {row['train_loss']:.3f}/{val_loss:.3f} {row['seconds']:.0f}s")
        if row["val_balanced_accuracy"] > best:
            best = row["val_balanced_accuracy"]
            torch.save(net.state_dict(), out / "model.pt")
        (out / "history.json").write_text(json.dumps({"config": config, "best_val": best, "epochs": history}, indent=1))
        torch.save({"config": config, "net": net.state_dict(), "opt": opt.state_dict(), "schedule": schedule.state_dict(),
                    "augment": g.get_state(), "dropout": torch.get_rng_state(), "order": json.dumps(rng.bit_generator.state),
                    "history": history, "best": best}, unfinished)
    unfinished.unlink(missing_ok=True)
    return best


def load(folder):
    """A trained network and its configuration."""
    folder = Path(folder)
    config = json.loads((folder / "history.json").read_text())["config"]
    net = build(config["model"], pretrained=False)
    net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    return net.eval(), config
