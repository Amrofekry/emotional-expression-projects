---
title: "Reproducibility Instructions"
subtitle: "Emotional Expression Classification Using Dorsal Hand Veins in NIR Videos"
---

# Run everything again

```
python scripts/01_download.py             # vein images and CASE recordings
python scripts/02_vein_identity.py        # Link 1
python scripts/03_pulse_emotion.py        # Link 2, with 1,000 shuffles per test
python scripts/04_simulate.py sweep       # Link 3: strength and movement
python scripts/04_simulate.py emotion     # Link 3: 240 simulated clips
python scripts/04_simulate.py control     # Link 3: positive control
python scripts/05_learn.py                # networks and controls
python scripts/06_power.py                # Link 4
python scripts/08_figures.py              # every figure of the report
python docs/build.py                      # Word and PDF documents, with numbers read from results/
```

| Step | Time on 4 processor cores | Writes |
|---|---|---|
| 01 | Depends on the connection | `data/raw/` |
| 02 | A few minutes | `results/vein_identity.json` |
| 03 | About 10 to 20 minutes | `results/pulse_emotion.json` |
| 04 | About 1 to 2 hours in total | `results/sweep.csv`, `data/processed/` |
| 05 | About 1 hour | `results/learning.json` |
| 06 | About 1 minute | `results/power.json` |

: Times are approximate and were noted on a shared machine.

# What makes the result repeatable

- **Fixed seeds** in every script; simulated clips have a seed made of person, film and condition.
- **Pinned versions** in `requirements.txt`.
- **Written protocol** (`PROTOCOL.md`), fixed before any result was computed.
- **No typed numbers.** The report reads every measured value from the files in `results/`.

A different processor, thread count or PyTorch version can change the last digits of the network results.

# Tests

`python -m pytest -q` checks known answers: the region is found on a drawn hand that is turned and moved, the vein map marks a drawn line, a clean wave gives the right heart rate and features, hand movement is followed, a hidden pulse is recovered from a video, people never cross folds, each network learns a simple rhythm, and the study program finds nothing in data without an effect.
